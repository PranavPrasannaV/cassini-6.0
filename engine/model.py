
"""Cassini v2 multi-head model.

A Mamba-3 backbone, a fusion of the last hidden state with the global average, then policy, WDL,
uncertainty, strategy, action-value and distributional value heads. get_embedding() exposes the
fused vector for geometric operations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba import Mamba, MambaConfig
from encoding import ACTION_SPACE

# number of strategic themes in strategy.py
NUM_STRATEGIC_THEMES = 24


class ChessMamba(nn.Module):
    def __init__(self, config: MambaConfig, action_space: int = ACTION_SPACE):
        super().__init__()
        self.config = config
        self.action_space = action_space
        d = config.d_model

        self.backbone = Mamba(config)

        # Fuse the last hidden state (the recurrent summary) with the global average pool,
        # which keeps features the recurrence may have forgotten.
        self.fusion = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.LayerNorm(d),
        )

        # policy logits over the action space
        self.policy_head = nn.Sequential(
            nn.Linear(d, d * 4),
            nn.GELU(),
            nn.LayerNorm(d * 4),
            nn.Linear(d * 4, d * 2),
            nn.GELU(),
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, action_space),
        )

        # win/draw/loss logits
        self.wdl_head = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, 3),
        )

        # confidence, 0 = certain and 1 = uncertain; used to choose search depth
        self.uncertainty_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
            nn.Sigmoid(),
        )

        # multi-label strategic themes
        self.strategy_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, NUM_STRATEGIC_THEMES),
        )

        # Per-move Q in [-1, 1] after tanh, as in KataGo. MCTS uses it to seed child Q-values
        # before they are visited.
        self.action_value_head = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, action_space),
        )

        # HL-Gauss value classification over K bins on [-1, 1] (Farebrother et al. 2024,
        # "Stop Regressing"). An auxiliary loss; the scalar value is the expectation over bin centers.
        self.value_bins = 64
        self.value_dist_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, self.value_bins),
        )
        k = self.value_bins
        self.register_buffer("value_bin_centers",
                             torch.linspace(-1.0 + 1.0 / k, 1.0 - 1.0 / k, k))

        # Initialise the heads only. The backbone initialises itself; applying this to it would
        # overwrite its init, including the dt_proj.bias timescales.
        for head in (self.fusion, self.policy_head, self.wdl_head,
                     self.uncertainty_head, self.strategy_head,
                     self.action_value_head, self.value_dist_head):
            head.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def get_embedding(self, input_ids):
        """(B, d_model) fused embedding of (B, L) token ids.

        Used for advantage-vector projection, contrastive learning and conditioning the Search Mamba.
        """
        hidden_states = self.backbone(input_ids)  # (B, L, D)

        last_state = hidden_states[:, -1, :]       # (B, D) - recurrent summary
        global_pool = hidden_states.mean(dim=1)    # (B, D) - global average

        fused = self.fusion(torch.cat([last_state, global_pool], dim=-1))  # (B, D)
        return fused

    def forward(self, input_ids, return_dict=False):
        """Return policy logits and WDL probabilities, or a dict of every head if return_dict."""
        fused = self.get_embedding(input_ids)

        if return_dict:
            wdl_raw = self.wdl_head(fused)
            return {
                "embedding": fused,
                "policy": self.policy_head(fused),
                "wdl_raw": wdl_raw,
                "wdl": F.softmax(wdl_raw, dim=-1),
                "uncertainty": self.uncertainty_head(fused),
                "strategy": torch.sigmoid(self.strategy_head(fused)),
                "action_value": torch.tanh(self.action_value_head(fused)),
                "value_logits": self.value_dist_head(fused),
            }

        policy_logits = self.policy_head(fused)
        wdl_logits = self.wdl_head(fused)
        wdl = F.softmax(wdl_logits, dim=-1)

        return policy_logits, wdl

    def forward_full(self, input_ids):
        """Every head's output plus the embedding, as a dict:

            embedding:    (B, D) fused embedding
            policy:       (B, action_space) raw policy logits
            wdl:          (B, 3) [P(win), P(draw), P(loss)]
            uncertainty:  (B, 1) 0 = certain, 1 = uncertain
            strategy:     (B, 24) strategic theme probabilities
            action_value: (B, action_space) per-move Q in [-1, 1]
            value_logits: (B, 64) value-bin logits
        """
        fused = self.get_embedding(input_ids)

        return {
            "embedding": fused,
            "policy": self.policy_head(fused),
            "wdl": F.softmax(self.wdl_head(fused), dim=-1),
            "uncertainty": self.uncertainty_head(fused),
            "strategy": torch.sigmoid(self.strategy_head(fused)),
            "action_value": torch.tanh(self.action_value_head(fused)),
            "value_logits": self.value_dist_head(fused),
        }

    def forward_with_strategy(self, input_ids):
        """Policy logits, WDL and strategy probabilities, for older callers."""
        fused = self.get_embedding(input_ids)

        policy_logits = self.policy_head(fused)
        wdl = F.softmax(self.wdl_head(fused), dim=-1)
        strategy_probs = torch.sigmoid(self.strategy_head(fused))

        return policy_logits, wdl, strategy_probs

    def get_value(self, wdl, contempt=0.0):
        """Convert WDL probabilities to a scalar value in [-1, 1]."""
        base_value = wdl[:, 0] - wdl[:, 2]
        draw_penalty = contempt * wdl[:, 1]
        adjusted_value = base_value + draw_penalty
        return adjusted_value.clamp(-1, 1)

    # Keys newer than older checkpoints. An old checkpoint may leave exactly these at init, which
    # is harmless (no engine path reads value_dist_head for old models); anything else missing or
    # unexpected raises.
    _COMPAT_NEW_KEYS = ("value_dist_head.", "value_bin_centers")

    def load_state_dict_compat(self, state_dict):
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [k for k in missing
                       if not k.startswith(self._COMPAT_NEW_KEYS)]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"checkpoint mismatch: missing={bad_missing} unexpected={unexpected}")
        if missing:
            print(f"  [compat] old checkpoint: {len(missing)} new-head keys "
                  f"left at init (value_dist_head)")
        return missing

    def save_pretrained(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def from_pretrained(cls, path, config, action_space: int = ACTION_SPACE,
                        map_location="cpu"):
        model = cls(config, action_space=action_space)
        model.load_state_dict_compat(torch.load(path, weights_only=True, map_location=map_location))
        return model

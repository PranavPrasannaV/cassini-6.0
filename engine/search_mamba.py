
"""
Search Mamba: scores candidate move sequences.

Given a position and a candidate line of 3-8 moves, the model predicts how good
that continuation is. Many lines are scored in one batched forward pass, and the
recurrent state can be extended one move at a time with step(), which MARS uses
as its in-tree rollout model.

Architecture: a smaller Mamba-3 (d=384, 12 layers by default).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba import Mamba, MambaConfig, RMSNorm


class SearchMambaConfig(MambaConfig):
    """Config for the Search Mamba, smaller and faster than the Eval Mamba.

    Defaults are d=384/12 so the Eval + Search pair fits one 8 GB GPU. Override
    with the trainer's --search-d-model / --search-n-layer.
    """
    d_model: int = 384
    n_layer: int = 12
    d_state: int = 32
    expand: int = 2
    use_complex: bool = True
    mimo_p: int = 2         # fewer MIMO channels, for speed
    use_bcnorm: bool = True


class SearchMamba(nn.Module):
    """
    Evaluates move sequences to find the best continuation.
    
    Input: board encoding + candidate move sequence
    Output: quality score for that line
    
    Usage:
        search = SearchMamba(config)
        
        # Evaluate 50 candidate 6-move lines simultaneously
        board_enc = encoder.encode_board(board)        # (1, L_board)
        lines = generate_continuations(board, top_50)  # (50, 6)
        
        scores = search.evaluate_lines(board_enc, lines)  # (50,)
        best_idx = scores.argmax()
    """
    
    def __init__(self, config: SearchMambaConfig = None, vocab_size: int = 8192,
                 eval_dim: int = 512, value_bins: int = 64, mat_scale: float = 0.0,
                 cont_hidden: int = 0):
        super().__init__()
        if config is None:
            config = SearchMambaConfig(vocab_size=vocab_size)
        # in-tree rollout model: must be causal
        config.bidirectional = False
        self.config = config
        self.eval_dim = eval_dim
        # NNUE-style material decomposition: with mat_scale > 0 the value head
        # predicts only the positional residual; the full value is
        # tanh(material_pawns / mat_scale) + residual, with the exact material term
        # computed outside the net from the real board the caller already holds.
        # The recurrent latent then never carries material magnitude, which it
        # damps. 0 = the head predicts the full value. Saved in the config json so
        # callers (MARS, the fidelity study) know to add material back.
        self.mat_scale = float(mat_scale)
        self.backbone = Mamba(config)
        d = config.d_model

        # line quality head (legacy whole-line score)
        self.line_value_head = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d),
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1),
        )

        # Per-step value head (value-equivalent dynamics).
        # value_bins > 1: distributional, K-bin classification over [-1, 1] with
        # HL-Gauss soft targets (searchless-chess / Farebrother et al. 2024).
        # Cross-entropy over bins does not collapse to the conditional mean under
        # label noise the way an MSE head does. MARS reads the expectation over
        # bins (value_from_hidden).
        # value_bins == 1: legacy tanh scalar head (old checkpoints).
        self.value_bins = int(value_bins)
        self.value_head = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d),
            nn.Linear(d, self.value_bins),
        )
        if self.value_bins > 1:
            k = self.value_bins
            self.register_buffer(
                "value_bin_centers",
                torch.linspace(-1.0 + 1.0 / k, 1.0 - 1.0 / k, k))

        # Continuation / policy head (learned move ordering). cont_hidden > 0
        # sets a wider hidden layer; 0 = the 2*d width older checkpoints use.
        # Saved in the config json.
        self.cont_hidden = int(cont_hidden)
        ch = self.cont_hidden if self.cont_hidden > 0 else d * 2
        self.continuation_head = nn.Sequential(
            nn.Linear(d, ch), nn.GELU(), nn.LayerNorm(ch),
            nn.Linear(ch, config.vocab_size),
        )

        # Consistency projection (EfficientZero-style temporal consistency): maps
        # the recurrent hidden state into the Eval Mamba's embedding space so a
        # consistency loss can pull it toward the true next position's embedding,
        # which keeps deep rollouts accurate.
        self.consistency_proj = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, eval_dim),
        )

        # init the heads only; self.apply would overwrite the backbone's own init
        # (including the dt_proj.bias timescales)
        for head in (self.line_value_head, self.value_head,
                     self.continuation_head, self.consistency_proj):
            head.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def value_from_hidden(self, h):
        """Scalar side-to-move value from hidden state(s), as read by MARS, the
        trainer's monitor and the fidelity study. Distributional head: expectation
        over bin centers, in (-1, 1). Legacy scalar head: tanh."""
        out = self.value_head(h)
        if self.value_bins > 1:
            p = torch.softmax(out.float(), dim=-1)
            return (p * self.value_bin_centers).sum(-1)
        return torch.tanh(out).squeeze(-1)

    def forward(self, board_encoding, move_sequences):
        """
        Batched forward pass for training.
        Args:
            board_encoding: (B, L_board)
            move_sequences: (B, L_moves)
        Returns:
            scores: (B,)
        """
        full_sequences = torch.cat([board_encoding, move_sequences], dim=-1)
        hidden = self.backbone(full_sequences)
        final_states = hidden[:, -1, :]
        scores = self.line_value_head(final_states).squeeze(-1)
        return scores

    def evaluate_lines(self, board_encoding, move_sequences):
        """
        Evaluate multiple candidate continuations for a single board.
        
        Args:
            board_encoding: (L_board,) or (1, L_board) - current position tokens
            move_sequences: (K, L_moves) - K candidate lines, each L_moves tokens
        
        Returns:
            (K,) quality scores for each line (higher = better)
        """
        if board_encoding.dim() == 1:
            board_encoding = board_encoding.unsqueeze(0)
        
        K = move_sequences.shape[0]
        board_repeated = board_encoding.expand(K, -1)  # (K, L_board)
        
        return self.forward(board_repeated, move_sequences)
    
    def evaluate_with_continuation(self, board_encoding, move_sequences):
        """
        Evaluate lines and predict the next best move for each.
        
        Returns:
            scores: (K,) quality scores
            next_move_logits: (K, vocab_size) predicted next moves
        """
        if board_encoding.dim() == 1:
            board_encoding = board_encoding.unsqueeze(0)
        
        K = move_sequences.shape[0]
        board_repeated = board_encoding.expand(K, -1)
        full_sequences = torch.cat([board_repeated, move_sequences], dim=-1)
        
        hidden = self.backbone(full_sequences)
        final_states = hidden[:, -1, :]
        
        scores = self.line_value_head(final_states).squeeze(-1)
        next_move_logits = self.continuation_head(final_states)
        
        return scores, next_move_logits
    
    def prime_board(self, board_encoding):
        """
        Encode a board once and return (final_hidden, cache) so candidate lines
        can be extended with O(1) step() instead of reprocessing the board.

        Accepts a list / array / tensor of token ids, shape (L,) or (1, L).
        """
        if not torch.is_tensor(board_encoding):
            board_encoding = torch.as_tensor(
                board_encoding, dtype=torch.long,
                device=next(self.parameters()).device)
        if board_encoding.dim() == 1:
            board_encoding = board_encoding.unsqueeze(0)
        return self.backbone.prime_cache(board_encoding)

    @staticmethod
    def _expand_cache(cache, k):
        """Broadcast a B=1 SSM cache to B=k (cheap: expand, no copy)."""
        expanded = []
        for state in cache:
            h, dbu = state
            expanded.append((
                h.expand(k, *h.shape[1:]).contiguous(),
                dbu.expand(k, *dbu.shape[1:]).contiguous(),
            ))
        return expanded

    @torch.no_grad()
    def evaluate_lines_fast(self, board_encoding, move_sequences, lengths=None):
        """
        Evaluate K candidate lines from a single board using cached board state.

        Starts from the board's primed SSM cache and steps through each line's
        move tokens: O(K * L_moves) instead of O(K * (L_board + L_moves)), about
        10x less work at board_len ~76, move_len ~8.

        Args:
            board_encoding: (L_board,) current position tokens
            move_sequences: (K, L_moves) candidate lines (0 = PAD)
            lengths:        optional (K,) true line lengths; if given, the score
                            is read at each line's last real move (pad-safe).
        Returns:
            (K,) quality scores
        """
        device = next(self.parameters()).device
        _, cache = self.prime_board(board_encoding.to(device))
        K, L = move_sequences.shape
        move_sequences = move_sequences.to(device)

        cache = self._expand_cache(cache, K)
        hiddens = []
        for t in range(L):
            hidden, cache = self.backbone.step(
                token_id=move_sequences[:, t], cache=cache
            )
            hiddens.append(hidden)
        hiddens = torch.stack(hiddens, dim=1)          # (K, L, d)

        if lengths is not None:
            idx = (lengths.to(device).clamp(min=1) - 1).view(K, 1, 1).expand(-1, 1, hiddens.shape[-1])
            final_states = hiddens.gather(1, idx).squeeze(1)
        else:
            final_states = hiddens[:, -1, :]
        return self.line_value_head(final_states).squeeze(-1)

    @torch.no_grad()
    def score_branch(self, board_cache, move_sequence):
        """
        Score one MCTS branch and predict its best continuation, reusing a
        pre-primed board cache.

        Args:
            board_cache: cache from prime_board() (B=1)
            move_sequence: (L_moves,) move token ids from root to this node
        Returns:
            (quality_score: float, next_move_logits: (vocab,))
        """
        device = next(self.parameters()).device
        cache = self._expand_cache(board_cache, 1)
        hidden = None
        for tok in move_sequence:
            hidden, cache = self.backbone.step(
                token_id=torch.tensor([int(tok)], device=device), cache=cache
            )
        quality = self.line_value_head(hidden).squeeze(-1)
        next_logits = self.continuation_head(hidden).squeeze(0)
        return quality.item(), next_logits

    def dynamics_rollout(self, board_encoding, move_tokens, return_root_cont=False):
        """
        Differentiable rollout for training the value-equivalent model.

        Returns, for the position after each move:
            values (B, T, K)          value-head logits ((B, T, 1) pre-tanh for the legacy head)
            cont   (B, T, vocab)      continuation-policy logits
            feats  (B, T, eval_dim)   consistency features (-> Eval embedding)

        One parallel forward over [board | moves] instead of prime_cache plus a
        step() loop. The backbone is causal, so the hidden state at each move
        position equals what chained step() calls produce; this path can use the
        fused Triton scan and skips the return_state prime and T sequential
        launches. MARS inference still uses prime + step via eval_step.

        Args:
            board_encoding: (B, L_board) long
            move_tokens:    (B, T) long
        """
        Lb = board_encoding.shape[1]
        T = move_tokens.shape[1]
        full = torch.cat([board_encoding, move_tokens], dim=1)   # (B, Lb+T)
        hidden = self.backbone(full)                             # (B, Lb+T, d), causal
        hm = hidden[:, Lb:Lb + T, :]                             # (B, T, d): state after each move
        # Raw value-head output: (B, T, K) bin logits (distributional) or
        # (B, T, 1) pre-tanh scalar (legacy). The trainer applies the matching
        # loss; use value_from_hidden(hm) for the scalar expectation.
        vs = self.value_head(hm)
        cs = self.continuation_head(hm)                          # (B, T, vocab)
        fs = self.consistency_proj(hm)                           # (B, T, eval_dim)
        if return_root_cont:
            # Continuation logits of the primed root state (last board position),
            # the state MARS picks from at every anchor. Free (same forward);
            # without supervision here the anchor policy stays untrained.
            root_cont = self.continuation_head(hidden[:, Lb - 1, :])   # (B, vocab)
            return vs, cs, fs, root_cont
        return vs, cs, fs

    @torch.no_grad()
    def eval_step(self, cache, move_token):
        """
        One O(1) node evaluation for MARS.

        Args:
            cache: per-layer SSM cache (from prime_board or a previous eval_step)
            move_token: int move id just played
        Returns:
            (value: float, cont_logits: (vocab,), new_cache)
        """
        device = next(self.parameters()).device
        tok = torch.tensor([int(move_token)], device=device)
        h, cache = self.backbone.step(token_id=tok, cache=cache)
        value = float(self.value_from_hidden(h).squeeze())
        cont = self.continuation_head(h).squeeze(0)
        return value, cont, cache

    def iterative_deepening(self, board_encoding, initial_moves, depth=8,
                            top_k_extend=3, encoder=None):
        """
        Iterative deepening via the continuation head.
        
        Start with single moves, extend the best lines deeper using
        the continuation head's predictions.
        
        Args:
            board_encoding: (L_board,) - current position
            initial_moves: (K, 1) - K candidate first moves
            depth: how many moves deep to extend
            top_k_extend: how many top lines to extend at each step
            encoder: ChessEncoder instance for decoding
        
        Returns:
            best_scores: (K,) final scores for each initial move
        """
        device = board_encoding.device
        current_lines = initial_moves  # (K, 1)
        
        for d in range(depth - 1):
            scores, next_logits = self.evaluate_with_continuation(
                board_encoding, current_lines
            )
            
            # For top-K lines, extend with predicted best continuation
            top_indices = scores.topk(min(top_k_extend, len(scores))).indices
            
            for idx in top_indices:
                next_move = next_logits[idx].argmax().unsqueeze(0).unsqueeze(0)  # (1, 1)
                
                extended = torch.cat([
                    current_lines[idx:idx+1],
                    next_move
                ], dim=-1)  # (1, d+2)
                
                current_lines = torch.cat([
                    current_lines[:idx],
                    extended,
                    current_lines[idx+1:]
                ], dim=0)
        
        # pad shorter lines to max length
        max_len = max(line.shape[-1] for line in [current_lines])
        padded = F.pad(current_lines, (0, max_len - current_lines.shape[-1]))
        
        final_scores = self.evaluate_lines(board_encoding, padded)
        return final_scores
    
    def save_pretrained(self, path):
        """Save model weights and config safely (no pickle for config)."""
        import json
        from dataclasses import asdict
        # tensors only, so weights_only=True can load it
        torch.save(self.state_dict(), path)
        # config as JSON alongside, no pickle
        config_path = path.replace('.pt', '_config.json').replace('.pth', '_config.json')
        if config_path == path:
            config_path = path + '.config.json'
        cfg_dict = asdict(self.config)
        cfg_dict["eval_dim"] = self.eval_dim          # persist for consistency_proj
        cfg_dict["value_bins"] = self.value_bins      # persist head shape
        cfg_dict["mat_scale"] = self.mat_scale        # persist material-decomp scale
        cfg_dict["cont_hidden"] = self.cont_hidden    # persist policy-head width
        with open(config_path, 'w') as f:
            json.dump(cfg_dict, f, indent=2)

    @classmethod
    def from_pretrained(cls, path, device='cpu', config=None):
        """Load model safely -- weights_only=True, config from JSON."""
        import json
        from dataclasses import fields as dc_fields
        eval_dim = 512
        value_bins = 1        # legacy checkpoints (no key) used the scalar head
        mat_scale = 0.0       # legacy checkpoints (no key) predict the full value
        cont_hidden = 0       # legacy checkpoints (no key) use the 2*d head
        if config is None:
            config_path = path.replace('.pt', '_config.json').replace('.pth', '_config.json')
            if config_path == path:
                config_path = path + '.config.json'
            with open(config_path) as f:
                config_dict = json.load(f)
            eval_dim = int(config_dict.get("eval_dim", 512))
            value_bins = int(config_dict.get("value_bins", 1))
            mat_scale = float(config_dict.get("mat_scale", 0.0))
            cont_hidden = int(config_dict.get("cont_hidden", 0))
            valid_fields = {f.name for f in dc_fields(SearchMambaConfig)}
            config = SearchMambaConfig(**{
                k: v for k, v in config_dict.items()
                if k in valid_fields
            })
        model = cls(config, eval_dim=eval_dim, value_bins=value_bins,
                    mat_scale=mat_scale, cont_hidden=cont_hidden)
        state_dict = torch.load(path, map_location=device, weights_only=True)  # nosec
        model.load_state_dict(state_dict)
        # map_location only places the loaded tensors; the module itself was
        # built on CPU and has to be moved
        return model.to(device)


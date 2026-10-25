
"""
Cassini v3 supervised training pipeline.

Phases:
    eval     Train the Evaluation Mamba (policy KL + WDL CE + eval-bucket
             contrastive + strategy BCE + action-value MSE + uncertainty aux)
    vectors  Compute phase x context geometric advantage vectors from embeddings
    search   Train the Search Mamba on PV lines (value MSE + ranking)
    all      eval -> vectors -> search

On a single 8 GB GPU:
    - AMP (fp16 autocast) and gradient checkpointing are on by default.
    - Default model d=512/L=16 (~55 M) trains comfortably; scale to d=768/L=24
      with --d-model 768 --n-layer 24 (uses more VRAM - drop --batch-size).
    - Use --grad-accum to grow the effective batch without more VRAM.

Usage:
    python train.py --phase eval --data data/training --epochs 12 --batch-size 48
    python train.py --phase all  --data data/training
"""

import os
# must be set before the CUDA allocator initialises; less fragmentation lets the
# big (B,L,d_inner,d_state) scan tensors fit on an 8 GB card
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import time
import json
import math
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from dataclasses import asdict
import numpy as np

from mamba import MambaConfig
from model import ChessMamba
from search_mamba import SearchMamba, SearchMambaConfig
from encoding import encoder, ACTION_SPACE
from data.dataset import build_dense_policy
from torch_compile_wrapper import maybe_compile

# optional progress bar; without tqdm the plain iterable is used
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _progress(iterable, **kw):
    # disable=None: no bar on non-TTY streams (service logs, nohup), where the \r
    # redraws would garble the periodic progress lines; tqdm.write() prints either way
    kw.setdefault("disable", None)
    return tqdm(iterable, **kw) if tqdm is not None else iterable


def _make_adamw(params, lr, weight_decay=0.01, betas=(0.9, 0.98), device="cuda"):
    """AdamW, fused on CUDA when available (same update in one kernel), unfused otherwise."""
    if str(device).startswith("cuda"):
        try:
            return optim.AdamW(params, lr=lr, weight_decay=weight_decay,
                               betas=betas, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)

# TF32 matmuls on Ampere and later
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # autotune the depthwise conv1d: pad-trimmed batches have only a few distinct
    # lengths, each tuned once and cached
    torch.backends.cudnn.benchmark = True


# Multi-GPU (DDP): torchrun --nproc_per_node=8 train.py --phase eval ...
# nproc_per_node sets WORLD_SIZE and batch, steps and sampler derive from it; a
# single process runs with world size 1.

def ddp_world():
    return int(os.environ.get("WORLD_SIZE", "1"))


def ddp_rank():
    return int(os.environ.get("RANK", "0"))


def ddp_local_rank():
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main():
    return ddp_rank() == 0


def ddp_wrap(module, device):
    """DDP-wrap for training. broadcast_buffers=False: the buffers are constants
    (bin centers), and without the per-forward broadcast a rank-0-only no_grad
    validation forward performs no collectives (no deadlock).
    find_unused_parameters=True: some heads are conditionally excluded from the
    loss (strategy guard; line_value_head unused by the dynamics loss)."""
    from torch.nn.parallel import DistributedDataParallel as DDP
    if str(device).startswith("cuda"):
        return DDP(module, device_ids=[ddp_local_rank()],
                   broadcast_buffers=False, find_unused_parameters=True)
    return DDP(module, broadcast_buffers=False, find_unused_parameters=True)


def ddp_all_skip(skip_local, device):
    """Synchronized NaN skip: if any rank saw a non-finite loss, all ranks skip
    the batch. A lone `continue` on one rank while the others run backward()
    deadlocks DDP's gradient all-reduce."""
    if ddp_world() == 1:
        return skip_local
    import torch.distributed as dist
    flag = torch.tensor([1.0 if skip_local else 0.0], device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0)


def make_warmup_cosine(optimizer, total_steps, base_lr, warmup_steps=500,
                       eta_min=1e-6):
    """Linear warmup then cosine decay, as one LambdaLR stepped per optimizer step.
    A resume with a different horizon recomputes from last_epoch."""
    floor = eta_min / base_lr
    warmup = max(1, min(warmup_steps, max(1, total_steps // 20)))

    def factor(step):
        if step < warmup:
            return max(step / warmup, 1e-3)
        t = (step - warmup) / max(1, total_steps - warmup)
        t = min(t, 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def hl_gauss_targets(v, num_bins, sigma_ratio=0.75, vmin=-1.0, vmax=1.0):
    """HL-Gauss soft targets (Farebrother et al. 2024; searchless-chess bins):
    place a Gaussian of width sigma = sigma_ratio * bin_width at each scalar
    target and integrate its mass per bin. Cross-entropy against these targets
    replaces scalar MSE, which under label noise collapses toward the conditional
    mean.

    v: (...,) scalar targets in [vmin, vmax] -> (..., num_bins) distribution.
    """
    edges = torch.linspace(vmin, vmax, num_bins + 1, device=v.device, dtype=torch.float32)
    sigma = sigma_ratio * (vmax - vmin) / num_bins
    z = (edges - v.float().clamp(vmin, vmax).unsqueeze(-1)) / (sigma * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf(z))                     # (..., K+1)
    p = cdf[..., 1:] - cdf[..., :-1]
    return p / p.sum(-1, keepdim=True).clamp(min=1e-8)


def nstep_bootstrap_targets(base, vmask, dev_idx, n):
    """Reanalyze-style n-step value return (MuZero-style, gamma=1, sparse reward),
    per node in its own side-to-move frame. The frozen teacher's value before a
    tactic resolves caps the student at the teacher's static horizon;
    bootstrapping to a node n plies deeper reads the value after it resolves:

        target[i] = (-1)^(j-i) * base[j],   j = min(i+n, boundary_i)

    base    (B,T)  the current 1-step target = tmask*tval + (1-tmask)*v_lab
    vmask   (B,T)  1 where a real move exists
    dev_idx (B,)   first off-PV (random) step, or -1 for a pure-PV line
    n       int    bootstrap horizon (>=1). n=1 already sharpens off-PV nodes.

    The boundary never crosses the on-PV / off-PV split: an on-PV node (i < dev)
    caps at dev-1, the last on-PV node, so it cannot inherit a later random
    blunder; off-PV nodes cap at the line's last real step. On-PV nodes barely
    change (value is roughly conserved in the sign-negated frame); the off-PV
    tactical nodes get the sharper targets.
    """
    B, T = base.shape
    dev = base.device
    ar = torch.arange(T, device=dev)                                  # (T,)
    last = (vmask.sum(1).long() - 1).clamp(min=0)                     # (B,)
    d = dev_idx.to(dev).long()                                       # (B,) -1 = none
    prefix = (d.unsqueeze(1) >= 0) & (ar.unsqueeze(0) < d.unsqueeze(1))   # (B,T)
    ub = torch.where(prefix, (d - 1).clamp(min=0).unsqueeze(1),
                     last.unsqueeze(1)).expand(B, T)                  # (B,T)
    j = torch.minimum(ar.unsqueeze(0) + n, ub).clamp(min=0)           # (B,T)
    sign = torch.where(((j - ar.unsqueeze(0)) % 2) == 0, 1.0, -1.0)   # (-1)^(j-i)
    return sign * torch.gather(base, 1, j)

# torch.compile mode, set by main() from --compile; None or "off" = no compile.
# "max-autotune" and "reduce-overhead" use CUDA graphs, whose pinned memory pool
# runs out of memory on an 8 GB card, so compile is off by default and "default"
# (Inductor fusion, no CUDA graphs) is the mode to use. The model's math is unchanged.
COMPILE_MODE = None


def _unwrap(model):
    """The raw nn.Module behind a torch.compile wrapper (no-op otherwise).
    Save and load checkpoints through this: the wrapper's state_dict prefixes
    every key with '_orig_mod.', which breaks resuming when the compile flag
    differs between runs, and every reader outside training."""
    return getattr(model, "_orig_mod", model)


def _strip_compile_prefix(sd):
    """Normalize a state_dict that was saved through a torch.compile wrapper."""
    if any(k.startswith("_orig_mod.") for k in sd):
        return {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                for k, v in sd.items()}
    return sd


def _compile(model):
    if COMPILE_MODE in (None, "off"):
        return model
    return maybe_compile(model, mode=COMPILE_MODE)


def eval_config_for(args, vocab_size):
    # bidirectional encoder with negative-eigenvalue tracking channels
    return MambaConfig(
        d_model=args.d_model, n_layer=args.n_layer, d_state=args.d_state,
        n_track_state=args.n_track_state, bidirectional=not args.no_bidirectional,
        mimo_p=args.mimo_p, use_complex=True, use_bcnorm=True,
        vocab_size=vocab_size,
        # both checkpointing levels are on by default and complement each other:
        #   layer ckpt: frees activations across the layer stack (without it every
        #               layer's activations stay alive and the forward runs out of memory)
        #   scan ckpt:  bounds the peak within one scan during recompute (backward memory)
        scan_checkpoint=not args.no_checkpoint,
        grad_checkpoint=not (args.no_checkpoint or args.no_layer_ckpt),
        use_triton_scan=args.triton,
    )


class EvalMambaTrainer:
    def __init__(self, data_dir, config: MambaConfig, batch_size=48, lr=3e-4,
                 device=None, grad_accum=1, num_workers=4, bf16=False):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.num_workers = num_workers
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.config = config
        self.model = ChessMamba(config, action_space=ACTION_SPACE).to(self.device)
        self.model = _compile(self.model)
        # DDP: gradient-sync wrapper for training forwards; self.model stays the
        # raw module (checkpoints, validation, optimizer all use raw params).
        self._fwd = ddp_wrap(self.model, self.device) if ddp_world() > 1 else self.model
        self.optimizer = _make_adamw(self.model.parameters(), lr, device=self.device)
        self.base_lr = lr
        self.use_amp = str(self.device).startswith("cuda")
        # bf16 has fp32's exponent range: no fp16 overflow (> 65504 -> inf) and no
        # loss scaling (the disabled GradScaler is a pass-through)
        self.amp_dtype = torch.bfloat16 if bf16 else torch.float16
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)

        # Loss weights
        self.w_policy, self.w_wdl = 1.0, 1.0
        self.w_contrastive, self.w_strategy = 0.5, 0.3
        self.w_action_value, self.w_uncertainty = 0.5, 0.1
        self.w_value_dist = 0.5
        self.temperature = 0.1
        # eval-bucket boundaries (side-to-move value in [-1,1])
        self.value_buckets = torch.tensor([-0.6, -0.2, 0.2, 0.6])

        self.best_val_loss = float("inf")
        self.nan_skips = 0
        self.model_path = "chess_mamba.pt"
        self.config_path = "chess_mamba_config.json"
        self.progress_file = "training_progress.json"
        amp_desc = ("bf16" if self.amp_dtype == torch.bfloat16 else "fp16") \
            if self.use_amp else "off"
        print(f"Eval Mamba: {sum(p.numel() for p in self.model.parameters()):,} params "
              f"| device={self.device} | amp={amp_desc} | "
              f"ckpt(scan={getattr(config, 'scan_checkpoint', True)},"
              f"layer={config.grad_checkpoint})")

    def create_dataloaders(self):
        from data.dataset import create_dataloaders
        return create_dataloaders(self.data_dir, batch_size=self.batch_size,
                                  num_workers=self.num_workers, val_split=0.02,
                                  distributed=ddp_world() > 1)

    @staticmethod
    def _trim_pad(inputs):
        """Drop trailing all-PAD (0) columns: boards are padded to 160 tokens but
        hold about 107, so this cuts scan memory."""
        nonpad = (inputs != 0).any(dim=0)
        if bool(nonpad.any()):
            L = int(nonpad.nonzero().max().item()) + 1
            return inputs[:, :L]
        return inputs

    def _compute_loss(self, batch):
        inputs = self._trim_pad(batch["input_ids"].to(self.device, non_blocking=True))
        wdl_t = batch["wdl"].to(self.device, non_blocking=True)
        value_t = batch["value"].to(self.device, non_blocking=True)
        pmoves = batch["policy_moves"].to(self.device, non_blocking=True)
        pprobs = batch["policy_probs"].to(self.device, non_blocking=True)
        best = batch["best_move"].to(self.device, non_blocking=True)
        phase = batch["phase"].to(self.device, non_blocking=True)
        strat_t = batch.get("strategy")
        if strat_t is not None:
            strat_t = strat_t.to(self.device, non_blocking=True)

        out = self._fwd(inputs, return_dict=True)

        # 1. Policy KL vs soft target
        target = build_dense_policy(pmoves, pprobs, ACTION_SPACE).clamp(min=1e-9)
        logp = F.log_softmax(out["policy"], dim=-1)
        policy_loss = F.kl_div(logp, target, reduction="batchmean")

        # 2. WDL cross-entropy (soft)
        wdl_loss = -(wdl_t * F.log_softmax(out["wdl_raw"], dim=-1)).sum(-1).mean()

        # 3. Eval-bucket + phase contrastive, on fixed 256-sample pools whatever
        # the per-GPU batch size. It is the only term coupled to batch size, so
        # batch 512 x accum 2 (or 1024 x 1) optimizes the same objective as
        # batch 256 x accum 4.
        _AVP = 256
        _B = inputs.shape[0]
        if _B <= _AVP:
            con_loss = self._supervised_contrastive(out["embedding"], value_t, phase)
        else:
            con_loss = torch.stack(
                [self._supervised_contrastive(out["embedding"][s:s + _AVP],
                                              value_t[s:s + _AVP],
                                              phase[s:s + _AVP])
                 for s in range(0, _B, _AVP)]).mean()

        # 4. Strategy BCE (auxiliary). A torch.logit(clamp(p)) round-trip gives
        # inf/NaN and a 1/(p(1-p)) gradient into the shared backbone when the
        # sigmoid saturates, so use plain fp32 BCE, and if the head output is
        # non-finite drop only this term rather than the whole batch.
        if strat_t is not None and torch.isfinite(out["strategy"]).all():
            # manual BCE: F.binary_cross_entropy raises inside autocast; fp32
            # and the clamp keep every log finite
            strat_p = out["strategy"].float().clamp(1e-5, 1 - 1e-5)
            st = strat_t.float()
            strategy_loss = -(st * strat_p.log()
                              + (1 - st) * (1 - strat_p).log()).mean()
        else:
            strategy_loss = torch.zeros((), device=self.device)

        # 5. Action-value MSE on the best move (only labelled move)
        av = out["action_value"]
        av_best = av.gather(1, best.unsqueeze(1)).squeeze(1)
        action_value_loss = F.mse_loss(av_best, value_t.clamp(-1, 1))

        # 6. Uncertainty aux: predict 1 - top1 soft-policy mass (many good moves -> uncertain)
        with torch.no_grad():
            top1 = target.max(dim=-1).values
            unc_target = (1.0 - top1).clamp(0, 1)
        unc_loss = F.mse_loss(out["uncertainty"].squeeze(-1), unc_target)

        # 7. Distributional value (K-bin CE with HL-Gauss soft targets), an
        # auxiliary head that pushes the representation toward calibrated values.
        if "value_logits" in out:
            vd_tgt = hl_gauss_targets(value_t, out["value_logits"].shape[-1])
            vd_logp = F.log_softmax(out["value_logits"].float(), dim=-1)
            value_dist_loss = -(vd_tgt * vd_logp).sum(-1).mean()
        else:
            value_dist_loss = torch.zeros((), device=self.device)

        total = (self.w_policy * policy_loss + self.w_wdl * wdl_loss
                 + self.w_contrastive * con_loss + self.w_strategy * strategy_loss
                 + self.w_action_value * action_value_loss
                 + self.w_uncertainty * unc_loss
                 + self.w_value_dist * value_dist_loss)
        parts = {"policy": policy_loss.item(), "wdl": wdl_loss.item(),
                 "con": con_loss.item(), "strat": strategy_loss.item(),
                 "av": action_value_loss.item(), "unc": unc_loss.item(),
                 "vd": value_dist_loss.item()}
        # running train top-1 (metric only; the logits are already computed)
        with torch.no_grad():
            parts["t1"] = (out["policy"].argmax(-1) == best).float().mean().item()
        return total, parts

    def _supervised_contrastive(self, emb, value, phase):
        B = emb.shape[0]
        if B < 4:
            return torch.zeros((), device=emb.device)
        emb = F.normalize(emb, dim=-1)
        sim = (emb @ emb.t()) / self.temperature
        bucket = torch.bucketize(value, self.value_buckets.to(value.device))
        same_bucket = bucket.unsqueeze(0) == bucket.unsqueeze(1)
        same_phase = phase.unsqueeze(0) == phase.unsqueeze(1)
        pos = (same_bucket & same_phase).float()
        eye = torch.eye(B, device=emb.device)
        pos = pos * (1 - eye)
        npos = pos.sum(-1)
        has = npos > 0
        if not has.any():
            return torch.zeros((), device=emb.device)
        sim_max = sim.max(dim=-1, keepdim=True).values
        exp_sim = torch.exp(sim - sim_max) * (1 - eye)
        log_den = torch.log(exp_sim.sum(-1, keepdim=True) + 1e-8) + sim_max
        log_prob = sim - log_den
        loss = -(pos * log_prob).sum(-1)[has] / npos[has]
        return loss.mean()

    def train_epoch(self, loader, epoch):
        self.model.train()
        agg = {"loss": 0, "policy": 0, "wdl": 0, "con": 0, "strat": 0, "av": 0,
               "unc": 0, "t1": 0}
        nb = 0
        self.optimizer.zero_grad(set_to_none=True)
        pbar = (_progress(loader, total=len(loader), desc=f"E{epoch}",
                          unit="batch", dynamic_ncols=True)
                if is_main() else loader)
        for i, batch in enumerate(pbar):
            # data cursor within the epoch permutation: counts every consumed
            # batch, NaN-skipped ones too, so a resume continues from here
            self._batch_in_epoch = getattr(self, "_batch_off", 0) + i + 1
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                loss, parts = self._compute_loss(batch)
                loss = loss / self.grad_accum
            cur = loss.item() * self.grad_accum
            # skip a non-finite batch so it cannot poison the epoch stats or,
            # through a partial accumulation, the next step; report which part blew up
            if ddp_all_skip(not math.isfinite(cur), self.device):
                self.nan_skips += 1
                if self.nan_skips <= 10 and is_main():
                    msg = (f"  [warn] non-finite loss at batch {i+1} "
                           f"(parts: {parts}) — batch skipped "
                           f"[{self.nan_skips} total]")
                    (tqdm.write(msg) if tqdm is not None else print(msg))
                # free this batch's autograd graph (backward normally does) or it
                # stays alive through the next forward and runs out of memory
                del loss
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.scaler.scale(loss).backward()
            if (i + 1) % self.grad_accum == 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if getattr(self, "_sched", None) is not None:
                    self._sched.step()           # per-step anneal, kept across resumes
                    self._gstep += 1
                    if self._gstep >= self._total_steps:
                        break
            agg["loss"] += cur
            for k in parts:
                agg[k] = agg.get(k, 0.0) + parts[k]   # tolerate new keys (e.g. 'vd')
            nb += 1
            if hasattr(pbar, "set_postfix") and (i + 1) % 10 == 0:
                pbar.set_postfix(loss=f"{agg['loss']/nb:.4f}",
                                 cur=f"{cur:.3f}", refresh=False)
            # mid-epoch checkpoint: overwrites the latest chess_mamba.pt and the
            # full train state so --resume continues the schedule exactly; the
            # best checkpoint is untouched
            if (is_main() and getattr(self, "_save_every", 0)
                    and (i + 1) % self._save_every == 0):
                self.save_checkpoint()
                if getattr(self, "_sched", None) is not None:
                    self._save_train_state()
                msg = (f"  [ckpt] saved {self.model_path} + train state at "
                       f"E{epoch} batch {i+1} (GLOBAL step "
                       f"{self._gstep}/{self._total_steps} — the resume odometer)")
                (tqdm.write(msg) if tqdm is not None else print(msg))
            # per-component breakdown every 200 batches, without breaking the bar
            if is_main() and (i + 1) % 200 == 0:
                msg = (f"  E{epoch} {i+1}/{len(loader)} | loss {agg['loss']/nb:.4f} "
                       f"(P {agg['policy']/nb:.3f} W {agg['wdl']/nb:.3f} "
                       f"C {agg['con']/nb:.3f} S {agg['strat']/nb:.3f} "
                       f"AV {agg['av']/nb:.3f} U {agg['unc']/nb:.3f} "
                       f"VD {agg.get('vd', 0)/nb:.3f}) "
                       f"| top1 {agg['t1']/nb:.1%} | lr {self._sched.get_last_lr()[0]:.2e}")
                (tqdm.write(msg) if tqdm is not None else print(msg))
        return agg["loss"] / max(nb, 1)

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        tot, nb, c1, c5, npos = 0, 0, 0, 0, 0
        for batch in _progress(loader, total=len(loader), desc="  val",
                               unit="batch", dynamic_ncols=True, leave=False):
            with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_dtype):
                loss, _ = self._compute_loss(batch)
            # skip non-finite val batches: one would poison the val loss and
            # with it best-checkpoint tracking
            lv = loss.item()
            if math.isfinite(lv):
                tot += lv; nb += 1
            inputs = self._trim_pad(batch["input_ids"].to(self.device))
            best = batch["best_move"].to(self.device)
            logits = self.model(inputs)[0]
            top5 = logits.topk(5, dim=-1).indices
            c1 += (logits.argmax(-1) == best).sum().item()
            c5 += (top5 == best.unsqueeze(-1)).any(-1).sum().item()
            npos += inputs.shape[0]
        return tot / max(nb, 1), c1 / max(npos, 1), c5 / max(npos, 1)

    def save_checkpoint(self, suffix=""):
        path = self.model_path if not suffix else self.model_path.replace(".pt", f"_{suffix}.pt")
        torch.save(_unwrap(self.model).state_dict(), path)
        with open(path.replace(".pt", "_config.json"), "w") as f:
            json.dump(asdict(self.config), f, indent=2)
        # canonical config for inference loaders
        with open(self.config_path, "w") as f:
            json.dump(asdict(self.config), f, indent=2)

    def load_checkpoint(self, path=None):
        path = path or self.model_path
        if os.path.exists(path):
            sd = _strip_compile_prefix(
                torch.load(path, map_location=self.device, weights_only=True))
            self.model.load_state_dict_compat(sd)
            print(f"  resumed from {path}")
            # zero any non-finite weights in the checkpoint (e.g. an overflowed
            # strategy head) so that head can retrain
            nbad = 0
            with torch.no_grad():
                for p in self.model.parameters():
                    bad = ~torch.isfinite(p)
                    if bad.any():
                        nbad += int(bad.sum().item())
                        p[bad] = 0.0
            if nbad:
                print(f"  sanitized {nbad} non-finite weights from checkpoint")
            return True
        return False

    def _save_train_state(self):
        """Full training state (weights, optimizer moments, LR-schedule position,
        step counter, data cursor), so a resume continues exactly instead of
        restarting the schedule."""
        torch.save({"model": _unwrap(self.model).state_dict(),
                    "opt": self.optimizer.state_dict(),
                    "sched": self._sched.state_dict(),
                    "gstep": self._gstep, "best": self.best_val_loss,
                    # data cursor: the epoch permutation and how many of its
                    # batches are consumed, so a resume continues the epoch
                    # instead of reshuffling
                    "epoch_idx": getattr(self, "_epoch_idx", 0),
                    "batch_in_epoch": getattr(self, "_batch_in_epoch", 0)},
                   self.state_path)

    def train(self, num_epochs=12, resume=False, save_every=0):
        print("\n" + "=" * 60 + f"\nPhase 1: Eval Mamba ({num_epochs} epochs)\n" + "=" * 60)
        # mid-epoch checkpoints: on a preemptible machine an eviction would
        # otherwise lose the whole epoch
        self._save_every = save_every
        self.state_path = "chess_mamba_train_state.pt"
        train_loader, val_loader = self.create_dataloaders()
        # cosine anneal per optimizer step, not per epoch, since an epoch may not
        # finish between preemptions: one global step budget, resumed through the
        # train state. It comes from the full per-rank epoch length, not
        # len(train_loader): a cursor-resumed loader is shorter.
        full_batches = (len(train_loader.dataset) // max(1, ddp_world())
                        ) // self.batch_size
        steps_per_epoch = max(1, full_batches // self.grad_accum)
        self._total_steps = num_epochs * steps_per_epoch
        self._sched = make_warmup_cosine(self.optimizer, self._total_steps,
                                         base_lr=self.base_lr)
        self._gstep = 0
        self._epoch_idx = 0        # current epoch permutation
        self._batch_off = 0        # batches of it consumed before this process
        if resume and os.path.exists(self.state_path):
            st = torch.load(self.state_path, map_location=self.device, weights_only=True)
            _unwrap(self.model).load_state_dict(_strip_compile_prefix(st["model"]))
            self.optimizer.load_state_dict(st["opt"])
            self._sched.load_state_dict(st["sched"])
            self._gstep = int(st["gstep"])
            self.best_val_loss = float(st.get("best", float("inf")))
            self._epoch_idx = int(st.get("epoch_idx", 0))
            self._batch_off = int(st.get("batch_in_epoch", 0))
            print(f"  resumed FULL train state from {self.state_path} "
                  f"(step {self._gstep}/{self._total_steps}, "
                  f"lr {self._sched.get_last_lr()[0]:.2e}, "
                  f"epoch {self._epoch_idx + 1} @ batch {self._batch_off:,})")
        elif resume:
            self.load_checkpoint()   # weights only (fresh schedule at --lr)
        while self._epoch_idx < num_epochs and self._gstep < self._total_steps:
            epoch = self._epoch_idx + 1
            self._batch_in_epoch = self._batch_off
            sampler = getattr(train_loader, "sampler", None)
            if hasattr(sampler, "set_state"):
                # same permutation as before, skipping what was already consumed
                sampler.set_state(self._epoch_idx,
                                  self._batch_off * self.batch_size)
            elif hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)      # e.g. a plain DistributedSampler
            t0 = time.time()
            tr = self.train_epoch(train_loader, epoch)
            if self._batch_in_epoch >= full_batches:      # epoch pass complete
                self._epoch_idx += 1
                self._batch_off = 0
                self._batch_in_epoch = 0
            else:                                          # budget end mid-pass
                self._batch_off = self._batch_in_epoch
            if not is_main():
                continue                       # val/ckpt/logs are rank-0 work
            vl, a1, a5 = self.validate(val_loader)
            print(f"\nEpoch {epoch}/{num_epochs} | step {self._gstep}/{self._total_steps} | "
                  f"train {tr:.4f} | val {vl:.4f} | "
                  f"top1 {a1:.1%} | top5 {a5:.1%} | {time.time()-t0:.0f}s")
            if math.isfinite(vl) and vl < self.best_val_loss:
                self.best_val_loss = vl
                self.save_checkpoint("best")
                print(f"  * new best (val {vl:.4f})")
            self.save_checkpoint()
            self._save_train_state()
            json.dump({"phase": "eval", "epoch": epoch, "total_epochs": num_epochs,
                       "step": self._gstep, "total_steps": self._total_steps,
                       "train_loss": tr, "val_loss": vl, "top1": a1, "top5": a5,
                       "best_val_loss": self.best_val_loss},
                      open(self.progress_file, "w"), indent=2)
        print(f"\n[OK] Phase 1 done. best val {self.best_val_loss:.4f}")
        return self.model


def compute_and_save_advantage_vectors(model, data_dir, device="cpu"):
    from geometric import compute_advantage_vectors, save_advantage_vectors
    print("\n" + "=" * 60 + "\nPhase 2: Advantage vectors\n" + "=" * 60)
    inputs = np.load(os.path.join(data_dir, "inputs.npy"), mmap_mode="r")
    wdl = np.load(os.path.join(data_dir, "wdl.npy"), mmap_mode="r")
    phases = np.load(os.path.join(data_dir, "phases.npy"), mmap_mode="r")
    sp = os.path.join(data_dir, "strategy_labels.npy")
    strat = np.load(sp, mmap_mode="r") if os.path.exists(sp) else None
    vectors = compute_advantage_vectors(model, inputs, wdl, phases, strat, device=device)
    save_advantage_vectors(vectors, "advantage_vectors.pt")
    print("[OK] Phase 2 done.")
    return vectors


class SearchMambaTrainer:
    def __init__(self, data_dir, config: SearchMambaConfig, batch_size=64,
                 lr=1e-4, device=None, num_workers=4):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.model = SearchMamba(config, vocab_size=config.vocab_size).to(self.device)
        self.model = _compile(self.model)
        self.optimizer = _make_adamw(self.model.parameters(), lr,
                                     betas=(0.9, 0.999), device=self.device)
        self.use_amp = self.device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.model_path = "search_mamba.pt"
        print(f"Search Mamba: {sum(p.numel() for p in self.model.parameters()):,} params")

    def create_dataloader(self):
        from data.dataset import PVLineDataset
        from torch.utils.data import DataLoader, random_split
        ds = PVLineDataset(self.data_dir, max_pv_length=8)
        val = max(1, int(len(ds) * 0.02))
        tr, va = random_split(ds, [len(ds) - val, val])
        mk = lambda s, sh: DataLoader(s, batch_size=self.batch_size, shuffle=sh,
                                      num_workers=self.num_workers, pin_memory=True)
        return mk(tr, True), mk(va, False)

    def _loss(self, board_enc, move_seq, quality):
        board_enc = board_enc.to(self.device); move_seq = move_seq.to(self.device)
        quality = quality.to(self.device)
        pred = torch.sigmoid(self.model(board_enc, move_seq))
        value_loss = F.mse_loss(pred, quality)
        # Ranking: real PV should outscore a shuffled (mismatched) line.
        neg = self.model(board_enc, move_seq.roll(1, dims=0))
        rank_loss = F.relu(0.1 - (self.model(board_enc, move_seq) - neg)).mean()
        return value_loss + 0.5 * rank_loss

    def train(self, num_epochs=8):
        print("\n" + "=" * 60 + "\nPhase 3: Search Mamba\n" + "=" * 60)
        tr_loader, va_loader = self.create_dataloader()
        sched = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=num_epochs, eta_min=1e-6)
        best = float("inf")
        for epoch in range(1, num_epochs + 1):
            self.model.train(); t0 = time.time(); tot = 0; nb = 0
            for i, (b, m, q) in enumerate(tr_loader):
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    loss = self._loss(b, m, q)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer); self.scaler.update()
                tot += loss.item(); nb += 1
                if (i + 1) % 200 == 0:
                    print(f"  E{epoch} {i+1}/{len(tr_loader)} | loss {tot/nb:.4f}")
            self.model.eval(); vt = 0; vb = 0
            with torch.no_grad():
                for b, m, q in va_loader:
                    with torch.amp.autocast("cuda", enabled=self.use_amp):
                        vt += self._loss(b, m, q).item(); vb += 1
            vl = vt / max(vb, 1)
            print(f"Epoch {epoch}/{num_epochs} | train {tot/max(nb,1):.4f} | "
                  f"val {vl:.4f} | {time.time()-t0:.0f}s")
            if vl < best:
                best = vl
                self.model.save_pretrained(self.model_path)
                print(f"  * saved (val {vl:.4f})")
        print(f"\n[OK] Phase 3 done. best val {best:.4f}")
        return self.model


class _DynamicsShim(nn.Module):
    """Routes dynamics_rollout through nn.Module.forward so DDP's gradient
    hooks fire (DDP does not sync gradients for bare method calls)."""

    def __init__(self, search):
        super().__init__()
        self.search = search

    def forward(self, board, moves):
        return self.search.dynamics_rollout(board, moves, return_root_cont=True)


class DynamicsTrainer:
    """Train the Search Mamba as a value-equivalent recurrent dynamics model for MARS:
        L = MSE(value) + CE(continuation) + lambda_c * (1 - cos) consistency.
    The consistency term (EfficientZero) pulls each rollout hidden state toward the
    frozen Eval Mamba's embedding of the true next position, which keeps deep
    recurrent rollouts accurate.
    """

    def __init__(self, data_dir, eval_ckpt, eval_cfg_path, search_config,
                 batch_size=64, lr=1e-4, device=None, num_workers=4,
                 lambda_c=0.5, max_pv=8, seq_len=160, bf16=False, triton=False,
                 value_labels="eval", deviate_p=0.5, value_bins=64,
                 dev_vweight=4.0, value_nstep=1, value_mix_beta=1.0,
                 lambda_vfeat=0.0, w_value=1.0, mat_scale=0.0, refute_p=0.0,
                 selfplay_dir=None, selfplay_ratio=0.06,
                 outcome_weight=0.0, w_search_pol=0.0, cont_hidden=0,
                 lpft_steps=0, head_lr_mult=1.0, mat_beta_fixed=False):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_pv = max_pv
        self.seq_len = seq_len
        self.lambda_c = lambda_c
        # value_labels="eval": label each rollout step with the frozen evaluator's
        # value of the actual intermediate position (exact where the line ended the
        # game). "pv" labels with (-1)^i * root_value, which is the sign-alternating
        # null predictor; kept for comparison only.
        self.value_labels = value_labels
        self.deviate_p = deviate_p
        self.dev_vweight = dev_vweight
        # Value targets:
        # value_nstep: n-step bootstrap horizon (1 = plain 1-step distillation);
        #   n=2 sharpens off-PV tactical targets.
        # value_mix_beta: bias/variance mix vtgt = (1-b)*base + b*boot (1.0 = pure
        #   n-step). The trainer ramps b up from 0 over gstep; this is the ceiling.
        # lambda_vfeat: weight of the MSE of the value read through the frozen
        #   teacher's head, which makes the consistency features keep the value
        #   magnitude that the scale-free cosine discards. 0 = off.
        # w_value: value CE weight (above 1 so the sharper target is not drowned
        #   out by the continuation CE).
        self.value_nstep = int(value_nstep)
        self.value_mix_beta = float(value_mix_beta)
        self.lambda_vfeat = float(lambda_vfeat)
        self.w_value = float(w_value)
        # mat_scale: >0 makes the value head learn only the positional residual
        # (target -= tanh(mat_pawns/mat_scale)); the exact material term is added
        # back at inference from the real board, so the latent never has to carry
        # material magnitude. 0 = off.
        self.mat_scale = float(mat_scale)
        # refute_p: probability that a deviation which hangs a piece is followed
        # by the winning capture (with a policy target) instead of a second random
        # move. See DynamicsDataset.
        self.refute_p = float(refute_p)
        # Self-play (DAgger) mix: selfplay_dir holds the same three files as the
        # base dir (start_fens.json / pv_lines.json / centipawns.npy) with lines
        # from MARS's own games (gen_selfplay_dyn.py), mixed in at selfplay_ratio
        # of each batch by index oversampling (safe under resume and DDP). The
        # frozen teacher relabels every node (value_labels="eval"), so this is
        # DAgger with a fixed expert: on-policy states, stationary labels.
        self.selfplay_dir = selfplay_dir
        self.selfplay_ratio = float(selfplay_ratio)
        # outcome_weight: on self-play rows (has_z), blend the game result into
        #   the value target: (1-w)*teacher + w*z. Outcomes carry information the
        #   frozen evaluator lacks, the only label source that can push value
        #   past the teacher.
        # w_search_pol: soft CE of the continuation head toward the recorded
        #   search visit distribution (policy improvement from search).
        # cont_hidden: rebuild the policy head wider. The new head is random, so
        #   use lpft_steps with it.
        # lpft_steps: linear probe then fine-tune: freeze everything except the
        #   continuation head for the first N steps, so a random head's early
        #   gradients cannot wreck a trained backbone.
        # head_lr_mult: the continuation head trains at lr*mult, everything else
        #   at lr (a new head wants a higher LR than a trained backbone).
        # mat_beta_fixed: skip the _mat_beta ramp; needed when fine-tuning a model
        #   that already predicts the residual, which the ramp's early full-value
        #   targets would pull back toward undecomposed values.
        self.outcome_weight = float(outcome_weight)
        self.w_search_pol = float(w_search_pol)
        self.cont_hidden = int(cont_hidden)
        self.lpft_steps = int(lpft_steps)
        self.head_lr_mult = float(head_lr_mult)
        self.mat_beta_fixed = bool(mat_beta_fixed)
        self._lpft_frozen = False
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Frozen, trained Eval Mamba -> consistency target embeddings. It is most
        # of the cost of dynamics training (B x T board encodings per batch), so
        # it gets the fused kernel too; Triton comes from the flag, not from the
        # saved config json.
        cd = json.load(open(eval_cfg_path))
        ecfg = MambaConfig(**{k: v for k, v in cd.items()
                              if k in MambaConfig.__dataclass_fields__})
        ecfg.use_triton_scan = triton
        self.eval_model = ChessMamba(ecfg, action_space=ACTION_SPACE).to(self.device)
        self.eval_model.load_state_dict_compat(
            torch.load(eval_ckpt, map_location=self.device, weights_only=True))
        self.eval_model.eval()
        self.eval_model = _compile(self.eval_model)
        for p in self.eval_model.parameters():
            p.requires_grad_(False)

        self.search = SearchMamba(search_config, vocab_size=search_config.vocab_size,
                                  eval_dim=ecfg.d_model,
                                  value_bins=value_bins,
                                  mat_scale=self.mat_scale,
                                  cont_hidden=self.cont_hidden).to(self.device)
        self.search = _compile(self.search)
        self._dyn_fwd = (ddp_wrap(_DynamicsShim(self.search), self.device)
                         if ddp_world() > 1 else None)
        if self.head_lr_mult != 1.0:
            # per-group LR: LambdaLR scales every group by the same factor, so the
            # head:rest ratio holds through warmup and anneal
            raw = _unwrap(self.search)
            head_ids = {id(p) for p in raw.continuation_head.parameters()}
            rest = [p for p in raw.parameters() if id(p) not in head_ids]
            head = list(raw.continuation_head.parameters())
            self.optimizer = _make_adamw(
                [{"params": rest, "lr": lr},
                 {"params": head, "lr": lr * self.head_lr_mult}],
                lr, betas=(0.9, 0.999), device=self.device)
            print(f"  [omega] discriminative LR: head x{self.head_lr_mult:g} "
                  f"({sum(p.numel() for p in head):,} head params)")
        else:
            self.optimizer = _make_adamw(self.search.parameters(), lr,
                                         betas=(0.9, 0.999), device=self.device)
        self.base_lr = lr
        self.use_amp = str(self.device).startswith("cuda")
        # same precision policy as the eval trainer: bf16 has no fp16 overflow
        # and the GradScaler is disabled under it
        self.amp_dtype = torch.bfloat16 if bf16 else torch.float16
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)
        self.model_path = "search_mamba.pt"
        # DDP: _loss goes through self._dyn_fwd when world > 1; validation runs on
        # rank 0 only, which is safe because with broadcast_buffers=False a DDP
        # forward performs no collectives.
        self.nan_skips = 0
        amp_desc = ("bf16" if self.amp_dtype == torch.bfloat16 else "fp16") \
            if self.use_amp else "off"
        print(f"Dynamics (Search Mamba): {sum(p.numel() for p in self.search.parameters()):,} params "
              f"| eval_dim={ecfg.d_model} | amp={amp_desc} | triton={triton}")

    def create_dataloader(self):
        from data.dataset import DynamicsDataset
        from torch.utils.data import DataLoader, random_split
        ds = DynamicsDataset(self.data_dir, max_pv=self.max_pv, seq_len=self.seq_len,
                             deviate_p=self.deviate_p, dev_vweight=self.dev_vweight,
                             refute_p=self.refute_p)
        if self.selfplay_dir:
            from torch.utils.data import ConcatDataset
            sp = DynamicsDataset(self.selfplay_dir, max_pv=self.max_pv,
                                 seq_len=self.seq_len,
                                 deviate_p=0.0,            # lines are already off-book
                                 dev_vweight=self.dev_vweight,
                                 refute_p=0.0,
                                 policy_from_data=False,   # value-only supervision
                                 full_line_vweight=True)   # weight the whole line
            r = min(max(self.selfplay_ratio, 0.0), 0.5)
            reps = max(1, round(r / (1.0 - r) * len(ds) / max(1, len(sp))))
            ds = ConcatDataset([ds] + [sp] * reps)
            eff = reps * len(sp) / len(ds)
            print(f"  [selfplay mix] {len(sp):,} lines x{reps} reps "
                  f"-> {eff:.1%} of each batch (target {r:.0%})")
        val = max(1, int(len(ds) * 0.02))
        # seeded split: the val set is stable across resumes and identical on
        # every DDP rank, so the sampler shards one train set
        tr, va = random_split(ds, [len(ds) - val, val],
                              generator=torch.Generator().manual_seed(1234))
        pin = str(self.device).startswith("cuda")
        # resumable deterministic shuffle: a resume continues the same epoch
        # permutation at the saved cursor instead of reshuffling
        from data.dataset import ResumableShuffleSampler
        sampler = ResumableShuffleSampler(len(tr), base_seed=8765,
                                          world=ddp_world(), rank=ddp_rank())
        tr_loader = DataLoader(tr, batch_size=self.batch_size, sampler=sampler,
                               num_workers=self.num_workers, pin_memory=pin,
                               drop_last=True)
        va_loader = DataLoader(va, batch_size=self.batch_size, shuffle=False,
                               num_workers=self.num_workers, pin_memory=pin)
        return tr_loader, va_loader

    def _boot_beta(self):
        """Ramp the n-step mix from 0 to value_mix_beta over 5%..40% of training,
        so a fine-tune starts on the old target and moves to the bootstrapped one
        gradually. The ceiling itself if step tracking is not available."""
        g = getattr(self, "_gstep", None)
        tot = getattr(self, "_total_steps", None)
        if not g or not tot:
            return self.value_mix_beta
        frac = (g / tot - 0.05) / 0.35
        return self.value_mix_beta * min(1.0, max(0.0, frac))

    def _mat_beta(self):
        """Ramp the fraction of exact material subtracted from the target from 0
        to 1 over 5%..40% of training: a pretrained head outputs the full value,
        and moving it to the residual gradually avoids a jolt on capture nodes.
        Full subtraction if step tracking is not available."""
        if self.mat_scale <= 0:
            return 0.0
        if self.mat_beta_fixed:
            return 1.0        # base model already predicts the residual: no ramp
        g = getattr(self, "_gstep", None)
        tot = getattr(self, "_total_steps", None)
        if not g or not tot:
            return 1.0
        frac = (g / tot - 0.05) / 0.35
        return min(1.0, max(0.0, frac))

    def _loss(self, batch):
        dev = self.device
        board = batch["board_enc"].to(dev)
        moves = batch["move_tokens"].to(dev)
        vtgt = batch["value_tgt"].to(dev)
        nmove = batch["next_move"].to(dev)
        inter = batch["inter_enc"].to(dev)
        vmask = batch["vmask"].to(dev)
        cmask = batch["cmask"].to(dev)
        # terminal steps take the exact game result; batches without the keys
        # default to zeros (pure PV)
        tmask = batch.get("term_mask")
        tmask = tmask.to(dev) if tmask is not None else torch.zeros_like(vmask)
        tval = batch.get("term_val")
        tval = tval.to(dev) if tval is not None else torch.zeros_like(vmask)
        B, T = moves.shape
        # deviation index for the n-step value bootstrap; batches without it
        # derive it from vweight (first upweighted step) or use pure PV (-1)
        dev_idx = batch.get("dev_idx")
        if dev_idx is not None:
            dev_idx = dev_idx.to(dev).long()
        else:
            vwb = batch.get("vweight")
            if vwb is not None:
                vwb = vwb.to(dev)
                has = vwb > 1.0
                dev_idx = torch.where(has.any(1), has.float().argmax(1),
                                      torch.full((B,), -1, device=dev)).long()
            else:
                dev_idx = torch.full((B,), -1, device=dev, dtype=torch.long)

        if self._dyn_fwd is not None:
            v_raw, cont, feats, root_cont = self._dyn_fwd(board, moves)
        else:
            v_raw, cont, feats, root_cont = self.search.dynamics_rollout(
                board, moves, return_root_cont=True)

        # Value labels. "eval": the frozen evaluator's value of the true
        # intermediate position, which supervises value tracking (off-PV
        # deviations included), unlike the pv labels ((-1)^i * v0, the null
        # predictor). Terminal steps use the exact game result. The evaluator
        # forward below is shared with the consistency loss.
        with torch.no_grad():
            # The teacher forward is most of the step cost, so:
            # (a) run only rows with vmask > 0 and tmask == 0, the only ones read
            #     (v_lab through (1-tmask), emb through kmask); skipping the rest
            #     is exact.
            # (b) trim padding to the batch maximum (CM_TEACHER_TRIM=0 disables):
            #     real encodings are ~76-107 of 160 tokens, and the evaluator was
            #     trained on trimmed batches (_trim_pad).
            flat = inter.reshape(B * T, -1)
            need = ((vmask * (1.0 - tmask)) > 0).reshape(-1)
            idx = need.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                emb_flat = torch.zeros(B * T, feats.shape[-1], device=dev)
                v_flat = torch.zeros(B * T, device=dev)
            else:
                sub = flat.index_select(0, idx)
                if os.environ.get("CM_TEACHER_TRIM", "1") != "0":
                    nonpad = (sub != 0).any(dim=0)
                    if bool(nonpad.any()):
                        sub = sub[:, :int(nonpad.nonzero().max().item()) + 1]
                emb_sub = self.eval_model.get_embedding(sub)
                emb_flat = torch.zeros(B * T, emb_sub.shape[-1],
                                       device=dev, dtype=emb_sub.dtype)
                emb_flat.index_copy_(0, idx, emb_sub)
                wdl = torch.softmax(self.eval_model.wdl_head(emb_sub).float(), -1)
                v_flat = torch.zeros(B * T, device=dev)
                v_flat.index_copy_(0, idx, (wdl[:, 0] - wdl[:, 2]).to(v_flat.dtype))
            if self.value_labels == "eval":
                v_lab = v_flat.reshape(B, T)
                # where a precomputed, tactically resolved label exists
                # (self-play rows), it replaces the teacher's static read, so
                # the label sees a tactic at the mistake rather than after it
                qm = batch.get("q_mask")
                if qm is not None and self.selfplay_dir:
                    qm = qm.to(dev)
                    qv = batch["q_val"].to(dev)
                    v_lab = qm * qv + (1.0 - qm) * v_lab
                # on self-play rows, mix the game result into the non-terminal target
                hz = batch.get("has_z")
                if hz is not None and self.outcome_weight > 0:
                    wz = self.outcome_weight * hz.to(dev).reshape(B, 1)
                    v_lab = (1.0 - wz) * v_lab + wz * batch["z_step"].to(dev)
                base = tmask * tval + (1.0 - tmask) * v_lab
                if self.value_nstep > 1:
                    # sharpen the targets with an n-step return, ramped in by _boot_beta
                    boot = nstep_bootstrap_targets(base, vmask, dev_idx,
                                                   self.value_nstep)
                    beta = self._boot_beta()
                    vtgt = ((1.0 - beta) * base + beta * boot).clamp(-1.0, 1.0)
                else:
                    vtgt = base
                # subtract exact squashed material from non-terminal targets so the
                # value head learns only the positional residual (material is added
                # back at inference from the real board). Terminal steps keep the
                # exact game result (mate = +-1 whatever the material). _mat_beta
                # ramps the subtraction in.
                if self.mat_scale > 0:
                    mp = batch.get("mat_pawns")
                    if mp is not None:
                        m_field = torch.tanh(mp.to(dev) / self.mat_scale)
                        vtgt = (vtgt - (1.0 - tmask) * self._mat_beta() * m_field
                                ).clamp(-1.0, 1.0)
            emb = emb_flat.reshape(B, T, -1)

        # Value loss. Distributional head (K bins): CE against HL-Gauss soft
        # targets, which does not collapse to the conditional mean under label
        # noise as MSE does. `vmse` reports the expectation's plain MSE.
        # Post-deviation steps carry the value-dynamics signal (on-PV steps are
        # nearly satisfied by echoing the root), so they are weighted up.
        vw = batch.get("vweight")
        vw = vmask * (vw.to(dev) if vw is not None else 1.0)
        if v_raw.shape[-1] > 1:
            vd_tgt = hl_gauss_targets(vtgt, v_raw.shape[-1])
            logp = F.log_softmax(v_raw.float(), dim=-1)
            ce = -(vd_tgt * logp).sum(-1)                          # (B, T)
            value_loss = (vw * ce).sum() / vw.sum().clamp(min=1)
            with torch.no_grad():
                centers = self.search.value_bin_centers.float()
                v_exp = (logp.exp() * centers).sum(-1)
                vmse = float((vmask * (v_exp - vtgt) ** 2).sum()
                             / vmask.sum().clamp(min=1))   # unweighted
        else:   # scalar head (tanh + MSE)
            v_hat = torch.tanh(v_raw.squeeze(-1))
            value_loss = (vw * (v_hat - vtgt) ** 2).sum() / vw.sum().clamp(min=1)
            vmse = float((vmask * (v_hat - vtgt) ** 2).sum()
                         / vmask.sum().clamp(min=1))

        ce = F.cross_entropy(cont.reshape(B * T, -1), nmove.reshape(B * T),
                             reduction="none").reshape(B, T)
        cont_loss = (cmask * ce).sum() / cmask.sum().clamp(min=1)

        # policy from search: soft CE toward the recorded search visit
        # distribution (self-play rows), so the head learns what the search
        # concluded, not only the PV move
        pol_loss = torch.zeros((), device=dev)
        pm = batch.get("pol_moves")
        if pm is not None and self.w_search_pol > 0:
            pm = pm.to(dev)                                   # (B,T,K)
            pp = batch["pol_probs"].to(dev).float()           # (B,T,K)
            validk = (pm >= 0).float() * (pp > 0).float()
            step_ok = (validk.sum(-1) > 0).float() * vmask    # (B,T)
            if float(step_ok.sum()) > 0:
                logp = F.log_softmax(cont.float(), dim=-1)
                g = torch.gather(logp, -1, pm.clamp(min=0))   # (B,T,K)
                # renormalize kept mass so targets stay a distribution
                pnorm = pp * validk
                pnorm = pnorm / pnorm.sum(-1, keepdim=True).clamp(min=1e-9)
                step_ce = -(pnorm * g * validk).sum(-1)       # (B,T)
                pol_loss = (step_ce * step_ok).sum() / step_ok.sum().clamp(min=1)

        # root continuation: the primed state predicts the first PV move, which
        # the per-step loss never supervises
        rmv, rmk = batch.get("root_move"), batch.get("root_cmask")
        if rmv is not None and root_cont is not None:
            ce_r = F.cross_entropy(root_cont.float(), rmv.to(dev),
                                   reduction="none")
            rmk = rmk.to(dev).float()
            root_loss = (rmk * ce_r).sum() / rmk.sum().clamp(min=1)
        else:
            root_loss = torch.zeros((), device=dev)
        cont_pv = cont_loss                      # log per-step CE separately from RC
        cont_loss = cont_loss + root_loss

        # consistency: skip terminal steps (the evaluator never saw finished
        # games, so its embedding there is no meaningful target)
        kmask = vmask * (1.0 - tmask)
        cos = F.cosine_similarity(feats, emb, dim=-1)
        consist_loss = (kmask * (1.0 - cos)).sum() / kmask.sum().clamp(min=1)

        # value through the frozen teacher head: decode the consistency features
        # with the frozen evaluator's wdl_head and regress to vtgt (MSE, so the
        # magnitude counts, which the scale-free cosine ignores). The gradient
        # flows through the frozen head into feats, consistency_proj and the
        # backbone, so the aligned representation keeps value magnitude.
        if self.lambda_vfeat > 0:
            wf = torch.softmax(
                self.eval_model.wdl_head(feats.reshape(B * T, -1)).float(), -1)
            v_feat = (wf[:, 0] - wf[:, 2]).reshape(B, T)
            vfeat_loss = (kmask * (v_feat - vtgt) ** 2).sum() / kmask.sum().clamp(min=1)
        else:
            vfeat_loss = torch.zeros((), device=dev)

        total = (self.w_value * value_loss + cont_loss
                 + self.lambda_c * consist_loss + self.lambda_vfeat * vfeat_loss
                 + self.w_search_pol * pol_loss)
        return total, {"value": value_loss.item(), "vmse": vmse,
                       "cont": cont_pv.item(), "rc": root_loss.item(),
                       "consist": consist_loss.item(), "vfeat": vfeat_loss.item(),
                       "spol": pol_loss.item()}

    def train(self, num_epochs=8, max_steps=0, save_every=2000, resume=False,
              finetune=None):
        """
        max_steps:  stop after this many optimizer steps (0 = run all epochs).
        save_every: also checkpoint every N steps mid-epoch (the epoch-end save
                    remains).
        resume:     reload the full state (weights, optimizer, schedule, step)
                    from the train-state file and continue the same run.
        finetune:   path to a checkpoint to load weights only, then start a fresh
                    schedule (gstep 0, new cosine over max_steps), rather than
                    inheriting a finished run's fully annealed LR. Ignores the
                    train-state file. Mutually exclusive with resume.
        """
        print("\n" + "=" * 60 + "\nPhase 3: Search Mamba (value-equivalent dynamics)\n" + "=" * 60)
        print(f"  value_labels={self.value_labels} | deviate_p={self.deviate_p}")
        if max_steps:
            print(f"  (quick mode: stopping after {max_steps} steps; "
                  f"checkpoint every {save_every})")
        tr_loader, va_loader = self.create_dataloader()

        # cosine anneal per optimizer step with the full train state saved, so
        # preemptions never stall the schedule: one global step budget, resumed
        # exactly. It uses the full per-rank epoch length: len(tr_loader) may be
        # cursor-shortened after a resume.
        full_batches = (len(tr_loader.dataset) // max(1, ddp_world())
                        ) // self.batch_size
        total_steps = max_steps if max_steps else num_epochs * full_batches
        sched = make_warmup_cosine(self.optimizer, total_steps,
                                   base_lr=self.base_lr)
        state_path = self.model_path.replace(".pt", "_train_state.pt")
        best = float("inf")
        gstep = 0
        epoch_idx = 0          # current epoch permutation
        batch_off = 0          # batches of it consumed before this process
        batch_in_epoch = 0
        if finetune:
            # weights only and a fresh schedule: state_path is not read, so the
            # finished run's annealed LR and step are not inherited
            if not os.path.exists(finetune):
                raise FileNotFoundError(f"--finetune-from checkpoint not found: {finetune}")
            sd = _strip_compile_prefix(
                torch.load(finetune, map_location=self.device, weights_only=True))
            sd = sd.get("model", sd)          # accept raw state_dict or {'model':...}
            if self.cont_hidden > 0:
                # wider head: the checkpoint's continuation head has the old
                # shape, and strict=False does not tolerate shape mismatches on
                # same-named keys, so drop the old head keys and load the rest;
                # the new head keeps its init
                n_head = sum(1 for k in sd if k.startswith("continuation_head."))
                sd = {k: v for k, v in sd.items()
                      if not k.startswith("continuation_head.")}
                miss, unexp = _unwrap(self.search).load_state_dict(sd, strict=False)
                bad = ([k for k in miss if not k.startswith("continuation_head.")]
                       + list(unexp))
                if bad:
                    raise RuntimeError(f"surgery load mismatch beyond the head: {bad}")
                print(f"  [omega] head surgery: {n_head} legacy head tensors "
                      f"dropped, fresh width-{self.cont_hidden} head kept; "
                      f"backbone/value/consist loaded ({len(miss)} fresh keys)")
                if self.lpft_steps > 0:
                    head_ids = {id(p) for p in
                                _unwrap(self.search).continuation_head.parameters()}
                    for p in _unwrap(self.search).parameters():
                        if id(p) not in head_ids:
                            p.requires_grad_(False)
                    self._lpft_frozen = True
                    print(f"  [omega] LP-FT: backbone frozen for the first "
                          f"{self.lpft_steps} steps (head-only probe phase)")
            else:
                _unwrap(self.search).load_state_dict(sd)
            print(f"  FINE-TUNE: weights-only from {finetune}; FRESH schedule "
                  f"(gstep 0, peak lr {self.base_lr:.1e}, {total_steps} steps)")
        elif resume and os.path.exists(state_path):
            st = torch.load(state_path, map_location=self.device, weights_only=True)
            _unwrap(self.search).load_state_dict(_strip_compile_prefix(st["model"]))
            self.optimizer.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            gstep = int(st["gstep"])
            best = float(st.get("best", float("inf")))
            epoch_idx = int(st.get("epoch_idx", 0))
            batch_off = int(st.get("batch_in_epoch", 0))
            print(f"  resumed FULL train state from {state_path} "
                  f"(step {gstep}/{total_steps}, lr {sched.get_last_lr()[0]:.2e}, "
                  f"epoch {epoch_idx + 1} @ batch {batch_off:,})")
        elif resume and os.path.exists(self.model_path):
            sd = _strip_compile_prefix(
                torch.load(self.model_path, map_location=self.device, weights_only=True))
            _unwrap(self.search).load_state_dict(sd)
            # zero non-finite weights, as the eval loader does, so a corrupted
            # head can retrain
            nbad = 0
            with torch.no_grad():
                for p in self.search.parameters():
                    bad = ~torch.isfinite(p)
                    if bad.any():
                        nbad += int(bad.sum().item()); p[bad] = 0.0
            print(f"  resumed WEIGHTS ONLY from {self.model_path}"
                  + (f" (sanitized {nbad} non-finite weights)" if nbad else ""))
        elif resume:
            print(f"  --resume set but no checkpoint found; starting fresh")

        def _save_state():
            torch.save({"model": _unwrap(self.search).state_dict(),
                        "opt": self.optimizer.state_dict(),
                        "sched": sched.state_dict(),
                        "gstep": gstep, "best": best,
                        # data cursor -> resume continues the epoch permutation
                        "epoch_idx": epoch_idx,
                        "batch_in_epoch": batch_in_epoch}, state_path)

        while epoch_idx < num_epochs and gstep < total_steps:
            epoch = epoch_idx + 1
            batch_in_epoch = batch_off
            sampler = getattr(tr_loader, "sampler", None)
            if hasattr(sampler, "set_state"):
                sampler.set_state(epoch_idx, batch_off * self.batch_size)
            elif hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            self.search.train(); t0 = time.time(); tot = 0; nb = 0
            pbar = (_progress(tr_loader, total=len(tr_loader), desc=f"E{epoch}",
                              unit="batch", dynamic_ncols=True)
                    if is_main() else tr_loader)
            for i, batch in enumerate(pbar):
                batch_in_epoch = batch_off + i + 1     # cursor (incl. NaN skips)
                # the global step for the _boot_beta / _mat_beta ramps in _loss
                # (recomputed from the resumed gstep, never checkpointed)
                self._gstep, self._total_steps = gstep, total_steps
                if self._lpft_frozen and gstep >= self.lpft_steps:
                    for p in _unwrap(self.search).parameters():
                        p.requires_grad_(True)
                    self._lpft_frozen = False
                    print(f"  [omega] LP-FT probe done at step {gstep}: "
                          f"backbone unfrozen (discriminative LR active)")
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp,
                                        dtype=self.amp_dtype):
                    loss, parts = self._loss(batch)
                cur = loss.item()
                if ddp_all_skip(not math.isfinite(cur), self.device):
                    self.nan_skips += 1
                    if self.nan_skips <= 10 and is_main():
                        msg = (f"  [warn] non-finite dynamics loss at step {gstep+1} "
                               f"(parts: {parts}) — batch skipped [{self.nan_skips} total]")
                        (tqdm.write(msg) if tqdm is not None else print(msg))
                    del loss
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.search.parameters(), 1.0)
                self.scaler.step(self.optimizer); self.scaler.update()
                sched.step()                     # per-step anneal, kept across resumes
                tot += cur; nb += 1; gstep += 1
                if hasattr(pbar, "set_postfix") and (i + 1) % 10 == 0:
                    pbar.set_postfix(loss=f"{tot/nb:.4f}", cur=f"{cur:.3f}",
                                     refresh=False)
                if is_main() and (i + 1) % 200 == 0:
                    msg = (f"  E{epoch} step {gstep}/{total_steps} | loss {tot/nb:.4f} "
                           f"(V {parts['value']:.3f} Vm {parts.get('vmse', 0):.3f} "
                           f"C {parts['cont']:.3f} RC {parts.get('rc', 0):.3f} "
                           f"K {parts['consist']:.3f}"
                           + (f" SP {parts['spol']:.3f}"
                              if parts.get('spol') else "") + ") "
                           f"| lr {sched.get_last_lr()[0]:.2e}")
                    (tqdm.write(msg) if tqdm is not None else print(msg))
                if is_main() and save_every and gstep % save_every == 0:
                    self.search.save_pretrained(self.model_path)
                    _save_state()
                    msg = f"  [ckpt] saved {self.model_path} + train state at step {gstep}"
                    (tqdm.write(msg) if tqdm is not None else print(msg))
                if gstep >= total_steps:
                    break
            if batch_in_epoch >= full_batches:       # epoch pass complete
                epoch_idx += 1
                batch_off = 0
                batch_in_epoch = 0
            else:                                     # stopped mid-pass (budget)
                batch_off = batch_in_epoch
            if max_steps and gstep >= max_steps:
                if is_main():
                    self.search.save_pretrained(self.model_path)
                    _save_state()
                    print(f"\n[OK] Phase 3 quick mode: {gstep} steps done, "
                          f"avg loss {tot/max(nb,1):.4f}, saved {self.model_path}")
                return self.search
            if not is_main():
                continue
            self.search.eval(); vt = 0; vb = 0
            with torch.no_grad():
                for batch in va_loader:
                    with torch.amp.autocast("cuda", enabled=self.use_amp,
                                            dtype=self.amp_dtype):
                        lv = self._loss(batch)[0].item()
                    if math.isfinite(lv):
                        vt += lv; vb += 1
            vl = vt / max(vb, 1)
            _save_state()
            print(f"Epoch {epoch}/{num_epochs} | step {gstep}/{total_steps} | "
                  f"train {tot/max(nb,1):.4f} | val {vl:.4f} | {time.time()-t0:.0f}s")
            if math.isfinite(vl) and vl < best:
                best = vl
                self.search.save_pretrained(self.model_path)
                print(f"  * saved (val {vl:.4f})")
        print(f"\nPhase 3 done. best val {best:.4f}")
        return self.search


def main():
    p = argparse.ArgumentParser(description="Cassini v3 training")
    p.add_argument("--phase", choices=["eval", "vectors", "search", "all"], default="all")
    p.add_argument("--data", default="data/training")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16,
                   help="per-step batch size (the bidirectional Eval fits about 8-12 on an "
                        "8 GB GPU); use --grad-accum to raise the effective batch")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=16)
    p.add_argument("--d-state", type=int, default=64)
    p.add_argument("--mimo-p", type=int, default=4)
    p.add_argument("--no-checkpoint", action="store_true",
                   help="disable all gradient checkpointing (fastest, most VRAM; for large GPUs)")
    p.add_argument("--no-layer-ckpt", action="store_true",
                   help="keep scan checkpointing but drop per-layer checkpointing (faster, more VRAM)")
    p.add_argument("--triton", action="store_true",
                   help="use the fused Triton scan kernel (verifies correctness on this GPU "
                        "before training starts; aborts on any mismatch)")
    p.add_argument("--bf16", action="store_true",
                   help="autocast in bfloat16 instead of float16: same speed on Ampere+, "
                        "fp32 exponent range, so fp16-overflow NaNs cannot occur")
    p.add_argument("--max-steps", type=int, default=0,
                   help="(phase search) stop dynamics training after N optimizer steps, for "
                        "a quick Search Mamba to test MARS with (0 = run all epochs)")
    p.add_argument("--save-every", type=int, default=2000,
                   help="(phase search) also checkpoint every N steps mid-epoch")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default=None)
    # backbone
    p.add_argument("--n-track-state", type=int, default=16,
                   help="negative-eigenvalue state-tracking channels (Eval+Search)")
    p.add_argument("--no-bidirectional", action="store_true",
                   help="disable the Eval Mamba's bidirectional board scan")
    p.add_argument("--value-bins", type=int, default=64,
                   help="distributional value head bins for the Search Mamba "
                        "(1 = tanh scalar head trained with MSE)")
    p.add_argument("--value-labels", choices=["eval", "pv"], default="eval",
                   help="dynamics value targets: 'eval' = the frozen Eval's value of "
                        "each actual intermediate position; 'pv' = (-1)^i * root_value, "
                        "a sign-alternating null predictor kept for comparison")
    p.add_argument("--deviate-p", type=float, default=0.25,
                   help="fraction of dynamics samples whose PV tail is replaced "
                        "with random legal moves (off-PV value supervision)")
    p.add_argument("--dev-vweight", type=float, default=4.0,
                   help="value-loss weight on post-deviation steps (on-PV steps "
                        "conserve value, so they teach root-echoing; the value-"
                        "dynamics signal lives in the deviation steps)")
    p.add_argument("--lambda-consist", type=float, default=0.5,
                   help="weight of the EfficientZero consistency loss (dynamics)")
    # value targets
    p.add_argument("--value-nstep", type=int, default=1,
                   help="n-step value bootstrap horizon (1 = plain 1-step "
                        "distillation; 2 sharpens off-PV targets)")
    p.add_argument("--value-mix-beta", type=float, default=1.0,
                   help="ceiling b of the target blend (1-b)*base + b*n_step, which ramps "
                        "up from 0 during training (1.0 = pure n-step after the ramp)")
    p.add_argument("--lambda-vfeat", type=float, default=0.0,
                   help="weight of the MSE on the value read through the frozen teacher's "
                        "head, which keeps value magnitude in the consistency features "
                        "(0 = off; try 0.5-1.0)")
    p.add_argument("--w-value", type=float, default=1.0,
                   help="value CE weight (above 1 keeps the sharper bootstrapped target "
                        "from being drowned out by the continuation CE; try 1.5)")
    p.add_argument("--mat-scale", type=float, default=0.0,
                   help="NNUE-style material decomposition: pawn scale S of the "
                        "tanh(material/S) term subtracted from the value target, so "
                        "the head learns the positional residual and material is added "
                        "back at inference from the real board (0 = off; try about 5.0)")
    p.add_argument("--refute-p", type=float, default=0.0,
                   help="forced-capture augmentation: probability that a deviation "
                        "which hangs a piece is followed by the winning capture (with "
                        "a policy target) instead of a random move (0 = off; "
                        "1.0 = always when a piece hangs)")
    p.add_argument("--selfplay-dir", default=None,
                   help="directory of self-play dynamics lines "
                        "(gen_selfplay_dyn.py output), mixed into training at "
                        "--selfplay-ratio with value-only supervision (DAgger)")
    p.add_argument("--selfplay-ratio", type=float, default=0.06,
                   help="fraction of each batch drawn from self-play lines "
                        "(keep it at most 0.10 so the base dataset stays dominant)")
    # self-play outcomes, search policy, head fine-tuning
    p.add_argument("--outcome-weight", type=float, default=0.0,
                   help="blend the game result z into self-play value targets "
                        "as (1-w)*teacher + w*z, so value can learn past the "
                        "teacher (0 = off; try 0.25)")
    p.add_argument("--w-search-pol", type=float, default=0.0,
                   help="weight of the continuation head's soft CE toward recorded "
                        "search visit distributions (0 = off; try 0.5)")
    p.add_argument("--cont-hidden", type=int, default=0,
                   help="rebuild the continuation head with this hidden width "
                        "(0 = keep the default 2*d_model; try 1536). The new head "
                        "starts random, so use it with --lpft-steps.")
    p.add_argument("--lpft-steps", type=int, default=0,
                   help="linear probe, then fine-tune: freeze all but the continuation "
                        "head for the first N steps of a fine-tune (try 500)")
    p.add_argument("--head-lr-mult", type=float, default=1.0,
                   help="discriminative LR: the continuation head trains at lr*mult, the "
                        "rest at lr (e.g. --lr 2e-5 with mult 5 gives the head 1e-4)")
    p.add_argument("--mat-beta-fixed", action="store_true",
                   help="skip the material-subtraction ramp (needed when fine-tuning "
                        "a model that already predicts the material residual)")
    p.add_argument("--finetune-from", default=None,
                   help="load only the weights from this checkpoint and start a fresh "
                        "LR schedule (use instead of --resume, which continues the "
                        "earlier run's annealed LR)")
    # search-mamba scaling
    p.add_argument("--search-d-model", type=int, default=384)
    p.add_argument("--search-n-layer", type=int, default=12)
    p.add_argument("--compile", default="off",
                   choices=["off", "default", "reduce-overhead", "max-autotune"],
                   help="torch.compile mode. 'off' (default) is safest on 8 GB, where "
                        "the CUDA-graph modes (reduce-overhead/max-autotune) pin a "
                        "memory pool and run out of memory; to compile, use 'default'.")
    args = p.parse_args()

    global COMPILE_MODE
    COMPILE_MODE = args.compile
    if COMPILE_MODE not in (None, "off"):
        print(f"[train] torch.compile mode = {COMPILE_MODE} (experimental on 8 GB)")

    if ddp_world() > 1:
        import torch.distributed as dist
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(ddp_local_rank())
        device = (f"cuda:{ddp_local_rank()}"
                  if torch.cuda.is_available() else "cpu")
        if is_main():
            print(f"[train] DDP: world={ddp_world()} backend={backend}")
    else:
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocab = encoder.vocab_size() + 100

    if args.triton:
        # the fused kernel must reproduce the reference path's forward and
        # gradients on this GPU before training starts
        from triton_scan import HAS_TRITON, verify as verify_triton
        if not HAS_TRITON or device != "cuda":
            sys.exit("[train] --triton requires CUDA + the triton package. Aborting.")
        if is_main():
            print("[train] verifying Triton scan kernel against the reference path...")
            verify_triton(device=device, thorough=False, verbose=False)
            print("[train] Triton scan verified (forward + gradients match). Using fused kernel.")
        if ddp_world() > 1:
            import torch.distributed as dist
            dist.barrier()

    if args.phase in ("eval", "all"):
        trainer = EvalMambaTrainer(
            args.data, eval_config_for(args, vocab), batch_size=args.batch_size,
            lr=args.lr, device=device, grad_accum=args.grad_accum,
            num_workers=args.num_workers, bf16=args.bf16)
        model = trainer.train(num_epochs=args.epochs, resume=args.resume,
                               save_every=args.save_every)

    if args.phase in ("vectors", "all"):
        if args.phase == "vectors":
            cfg = eval_config_for(args, vocab)
            cpath = "chess_mamba_config.json"
            if os.path.exists(cpath):
                cd = json.load(open(cpath))
                cfg = MambaConfig(**{k: v for k, v in cd.items()
                                     if k in MambaConfig.__dataclass_fields__})
                cfg.vocab_size = vocab
            model = ChessMamba(cfg, action_space=ACTION_SPACE).to(device)
            model.load_state_dict_compat(torch.load("chess_mamba.pt", map_location=device,
                                                     weights_only=True))
        model.eval()
        compute_and_save_advantage_vectors(model, args.data, device=device)

    if args.phase in ("search", "all"):
        scfg = SearchMambaConfig(
            d_model=args.search_d_model, n_layer=args.search_n_layer,
            d_state=32, n_track_state=min(args.n_track_state, 31), mimo_p=2,
            vocab_size=vocab, bidirectional=False,   # must stay causal for MARS
            scan_checkpoint=not args.no_checkpoint,
            grad_checkpoint=not (args.no_checkpoint or args.no_layer_ckpt),
            use_triton_scan=args.triton)
        DynamicsTrainer(
            args.data, eval_ckpt="chess_mamba.pt",
            eval_cfg_path="chess_mamba_config.json", search_config=scfg,
            batch_size=max(32, args.batch_size), device=device,
            num_workers=args.num_workers, lambda_c=args.lambda_consist,
            bf16=args.bf16, triton=args.triton,
            value_labels=args.value_labels, deviate_p=args.deviate_p,
            value_bins=args.value_bins, dev_vweight=args.dev_vweight,
            value_nstep=args.value_nstep, value_mix_beta=args.value_mix_beta,
            lambda_vfeat=args.lambda_vfeat, w_value=args.w_value,
            mat_scale=args.mat_scale, refute_p=args.refute_p,
            selfplay_dir=args.selfplay_dir,
            selfplay_ratio=args.selfplay_ratio,
            outcome_weight=args.outcome_weight, w_search_pol=args.w_search_pol,
            cont_hidden=args.cont_hidden, lpft_steps=args.lpft_steps,
            head_lr_mult=args.head_lr_mult,
            mat_beta_fixed=args.mat_beta_fixed).train(
                num_epochs=min(args.epochs, 8),
                max_steps=args.max_steps, save_every=args.save_every,
                resume=args.resume, finetune=args.finetune_from)

    if ddp_world() > 1:
        import torch.distributed as dist
        dist.barrier()
        dist.destroy_process_group()
    if is_main():
        print("\nAll requested phases complete.")


if __name__ == "__main__":
    main()

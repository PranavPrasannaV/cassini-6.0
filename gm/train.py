"""Train MambaGM on grouped ChessBench positions (DDP, bf16, resumable across pre-emption).

    torchrun --nproc_per_node 4 train.py --name gm768 --data /mnt/data/train \
        --val /mnt/data/val --d-model 768 --layers 16 --batch 1024 --steps 400000

Losses, per position with Stockfish win probabilities w_i over its legal moves:
  policy  cross-entropy to softmax((w_i - max w) / tau) over legal moves
  q       binary cross-entropy of sigmoid(q_i) against w_i, every legal move
  value   HL-Gauss cross-entropy against max_i w_i (64 bins on [0, 1])

Checkpoints go to /mnt/ckpt/RUN and to blob ckpt/RUN/ every --ckpt-every steps; a restarted
run pulls ckpt/RUN/latest.pt from blob and continues from that step.

Options beyond the base model:
  --warm RUN/stepA,RUN/stepB,...  start from the average of these blob checkpoints (weights
        only, fresh optimiser; parameters the new options add start at their zero/identity
        init with --new-lr-mult x the LR); the data cursor continues where the source stopped
  --tactics --smolgen-every K --q-bins N --mlh   model options (model.py docstring)
  --scan-mode M     scan topology: seq (default) / rays / half / xseq / xrays / xknight (model.py docstring)
  --n-global G      1 or 2 global tokens at the ends of every scan (model.py docstring; 0 = off)
  --phase-init P    rotation phases start ~ U(-P, P) instead of 0, where their gradient is 0 (0 = off)
  --wd-ssm-exempt   no weight decay on the SSM's A_log_mag / A_phase / A_log / track_theta
  --freeze-ssm-a    those tensors get no gradient at all (no update, no weight decay); the optimiser groups stay
                    as without it, so an --init fork keeps its source's spectrum and optimiser state
  --bc-groups G     B/C sets per Mamba block: 1, or one per ray-scan channel group (model.GMConfig.bc_groups)
  --rope-pairs K    Mamba-3's complex state as data-dependent RoPE on B/C, K pairs of decay states (GMConfig.rope_pairs)
  --rope-bound B    > 1: the rope step bounded, B x sigmoid (step 1 at init); 0 = softplus (GMConfig.rope_bound)
  --n-track T       negative-eigenvalue tracking states per Mamba block, the last T of --d-state (GMConfig.n_track)
  --mimo-mix        true MIMO with --mimo-p P > 1: per-channel mixes of the P B / C vectors (GMConfig.mimo_mix;
                    mimo_s / mimo_c want --wd-exempt)
  --par-layers L    hybrid HP: attention layers that also run a parallel narrow ray-scan Mamba block (GMConfig.par_layers)
  --par-width W     HP: that block's inner width (default 128; GMConfig.par_width)
  --los-bias        hybrid HB: line-of-sight templates as a learned per-head attention bias (GMConfig.los_bias)
  --wd-exempt LIST  comma list of parameter-name suffixes without weight decay (e.g. track_theta,rope_omega)
  --bc-bias         Mamba-3's learnable B/C bias after BCNorm, init 1 (model.GMConfig.bc_bias)
  --excl-scan       exclusive line-of-sight read in the ray scan modes (model.GMConfig.excl_scan)
  --ray-reset F     state reset at occupied squares in F of each line-family group's channels (0 = off)
  --perm-groups K   per-sample scan groups replacing the last knight chains, e.g. kown,kopp (king spirals) or
                    plist,plist (pieces by value) (model.GMConfig.perm_groups; "" = off)
  --schedule wsd    warmup, hold, then 1-sqrt decay to 0 over the last --decay-frac of steps
  --ema D           an EMA of the weights (fp32), saved as ck["ema"] and validated too
  --overest X       Q-loss weight X on moves whose predicted value exceeds the target
  --child-frac F    value-only rows for the positions after a random legal move (targets.py)
  --lc0 PREFIX --lc0-frac F   F of every batch from an Lc0 pack (visit-count policy, best and
        played move values, root/result value, moves left); its own resume cursor
  --lc0-qmin S      t1_pack packs: Q targets only on moves holding >= S of the root visits (0 = all visited)
  --tb PREFIX --tb-frac F     F of every batch from exact-tablebase endgames (data/tb_gen.py)
  --bt4 PREFIX    distillation: the ChessBench rows come only from the train positions Leela's
        BT4 labelled (loader.Bt4Loader), with BT4's policy as the policy target and Stockfish's
        Q and value targets; its own cursor from 0. --bt4-parts names the label parts (blob
        bt4pack/) that are fetched and merged into PREFIX before training
  --bt4-q {sf,bt4,mix} --bt4-v {sf,bt4,mix} --bt4-mix F   the Q and value teachers on a --topk
        pack. sf = Stockfish (default); bt4 = BT4's child-evaluated Q on its top-K moves / its
        W/D/L; mix = F * BT4 + (1 - F) * Stockfish where both exist (Q: Stockfish alone on the
        other moves)
  --train-only PREFIXES   only parameters whose names start with one of these (comma list) learn;
        e.g. policy. = the policy head on a frozen trunk, Q and value outputs exactly the warm start's
"""
import argparse, json, math, os, subprocess, sys, time

# the fastest scan launch setting on A100 (gm/bench2.py): BD=16, 4 warps
os.environ.setdefault("CM_SCAN_BD", "16")
os.environ.setdefault("CM_SCAN_WARPS", "4")

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MambaGM, GMConfig, NUM_MOVES, ML_BINS, hl_gauss_target, ml_scale, value_from_bins  # noqa: E402
from loader import (Bt4Loader, GroupedLoader, Lc0Loader, MultiLc0Loader,  # noqa: E402
                    decode, decode_lc0_val, fixed_batches, lc0_fixed_batches)
import targets  # noqa: E402

NEG = -1e9


class _FP8QATLinear(torch.nn.Module):
    """Opt-in FP8 (e4m3fn) straight-through QAT wrapper sharing the exact weight/bias Parameter objects
    of an nn.Linear so state_dict(), optimizer state, and EMA remain 100% identical to standard MambaGM."""

    def __init__(self, lin: torch.nn.Linear, per_channel: bool = True):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias
        self.per_channel = per_channel

    def forward(self, x):
        w = self.weight
        dt = x.dtype
        if self.per_channel:
            sw = (w.detach().float().abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-12)
        else:
            sw = (w.detach().float().abs().amax() / 448.0).clamp(min=1e-12)
        wq = ((w.float() / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sw).to(w.dtype)
        w_eff = w + (wq - w).detach()
        sx = (x.detach().float().abs().amax() * 1.15 / 448.0).clamp(min=1e-6)
        xq = ((x.float() / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sx).to(dt)
        x_eff = x + (xq - x).detach()
        return F.linear(x_eff, w_eff.to(dt), None if self.bias is None else self.bias.to(dt))


def _apply_fp8_qat(model, mode: str) -> int:
    """Wrap trunk linears (qkv, out_proj, w12, w3 — matching fast_v7.StaticFP8Linear) with _FP8QATLinear."""
    mode = mode.strip().lower()
    assert mode in ("pc", "pt"), f"unknown --fp8-qat={mode}"
    per_ch = (mode == "pc")
    target_names = ("qkv", "out_proj", "w12", "w3")
    replaced = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in target_names:
            parent_name, attr = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            setattr(parent, attr, _FP8QATLinear(mod, per_channel=per_ch))
            replaced += 1
    return replaced


def _newton_schulz5_batched(G, steps=5):
    """Batched 5-step Newton-Schulz orthogonalization over (K, M, N) matrices (Muon) in bf16 on CUDA."""
    assert G.ndim == 3
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(torch.bfloat16) if G.is_cuda else G.float()
    trans = X.size(-2) > X.size(-1)
    if trans:
        X = X.transpose(-1, -2)
    X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(-1, -2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if trans:
        X = X.transpose(-1, -2)
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """V11 hybrid optimizer: shape-batched Muon (orthogonalized Nesterov momentum) on 2D trunk weight matrices
    (group['muon']=True), and multi-tensor _foreach AdamW on embeddings, biases, norms, and heads (muon=False)."""

    def __init__(self, param_groups, lr=4e-4, betas=(0.9, 0.95), eps=1e-8, muon_momentum=0.95):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=0.0, muon=False,
                        muon_momentum=muon_momentum, muon_lr_ratio=0.0, mult=1.0)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            lr = g["lr"]
            wd = g["weight_decay"]
            if g.get("muon", False):
                mom = g.get("muon_momentum", 0.95)
                ratio = g.get("muon_lr_ratio", 0.0)
                ps, grads, bufs = [], [], []
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["buf"] = torch.zeros_like(p)
                    ps.append(p)
                    grads.append(p.grad)
                    bufs.append(st["buf"])
                if not ps:
                    continue
                torch._foreach_lerp_(bufs, grads, 1.0 - mom)
                upds = torch._foreach_lerp(grads, bufs, mom)
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                buckets = {}
                for p, u in zip(ps, upds):
                    buckets.setdefault((p.size(0), p.size(1)), []).append((p, u))
                for (m_dim, n_dim), items in buckets.items():
                    if ratio > 0.0:
                        eff_lr = lr * ratio * max(1.0, m_dim / n_dim) ** 0.5
                    else:
                        eff_lr = lr * 0.2 * max(m_dim, n_dim) ** 0.5
                    ps_b = [it[0] for it in items]
                    orth = _newton_schulz5_batched(torch.stack([it[1] for it in items], dim=0))
                    torch._foreach_add_(ps_b, list(orth.unbind(0)), alpha=-eff_lr)
            else:
                b1, b2 = g["betas"]
                eps = g["eps"]
                ps, grads, ms, vs, steps = [], [], [], [], []
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    ps.append(p)
                    grads.append(p.grad)
                    ms.append(st["exp_avg"])
                    vs.append(st["exp_avg_sq"])
                    steps.append(st["step"])
                if not ps:
                    continue
                torch._foreach_lerp_(ms, grads, 1.0 - b1)
                torch._foreach_mul_(vs, b2)
                torch._foreach_addcmul_(vs, grads, grads, value=1.0 - b2)
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                t0 = steps[0]
                if all(t == t0 for t in steps):
                    bc1 = 1.0 - b1 ** t0
                    bc2 = 1.0 - b2 ** t0
                    denom = torch._foreach_sqrt(vs)
                    torch._foreach_div_(denom, math.sqrt(bc2))
                    torch._foreach_add_(denom, eps)
                    torch._foreach_addcdiv_(ps, ms, denom, value=-(lr / bc1))
                else:
                    for p, m, v, t in zip(ps, ms, vs, steps):
                        bc1 = 1.0 - b1 ** t
                        bc2 = 1.0 - b2 ** t
                        denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                        p.addcdiv_(m, denom, value=-(lr / bc1))
        return loss


def prof_summary(prof, wall, steps, top=80):
    """A torch.profiler run -> one log row: wall seconds; the device-side events (kernels, memcpy / memset; CPU ops
    also carry the device time of what they launch, so only device events are summed) by self time; the top CPU ops by
    self CPU time (launch overhead, graph breaks)."""
    from torch.autograd import DeviceType
    av = list(prof.key_averages())
    kern = sorted((e for e in av if e.device_type != DeviceType.CPU and e.self_device_time_total > 0),
                  key=lambda e: -e.self_device_time_total)
    cpu = sorted((e for e in av if e.device_type == DeviceType.CPU), key=lambda e: -e.self_cpu_time_total)
    return {"kind": "prof", "steps": steps, "wall_s": wall,
            "device_s": sum(e.self_device_time_total for e in kern) / 1e6,
            "kernels": [{"op": e.key[:160], "self_ms": e.self_device_time_total / 1e3, "count": int(e.count)}
                        for e in kern[:top]],
            "cpu_ops": [{"op": e.key[:160], "self_cpu_ms": e.self_cpu_time_total / 1e3,
                         "device_ms": e.device_time_total / 1e3, "count": int(e.count)} for e in cpu[:40]]}


def cursor_rows_b(pa, pw, cb_rank):
    """--cursor-rows: the ChessBench rows per rank per step a checkpoint's data_pos counts in (pa = its
    args, pw = its world), or 0 when that equals this run's cb_rank (nothing to convert)."""
    pr = pa["batch"] // pw
    b = pr - sum(int(round(pa.get(f, 0) * pr)) for k, f in (("lc0", "lc0_frac"), ("tb", "tb_frac"), ("lc0b", "lc0b_frac"))
                 if pa.get(k))
    return 0 if b == cb_rank else b


def args_():
    p = argparse.ArgumentParser()
    # --name, not --run: torchrun 2.13 reads "--run" as an ambiguous abbreviation of its own
    # --run-path even after the script name
    p.add_argument("--name", dest="run", required=True)
    p.add_argument("--data", default="", help="packed train prefix (optional when --lc0-frac 1.0)")
    p.add_argument("--val", default="", help="packed validation prefix")
    p.add_argument("--val-lc0", default="", help="V11: Lc0 V7 validation pack prefix (e.g. /mnt/data/lc7m_e1_val)")
    p.add_argument("--val-lc0-batches", type=int, default=40)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--d-state", type=int, default=16)
    p.add_argument("--expand", type=int, default=1)
    p.add_argument("--mlp-mult", type=float, default=2.75, help="SwiGLU hidden = mult x d_model (model.GMConfig default 2.75)")
    p.add_argument("--mimo-p", type=int, default=4, help="B/C channels per state (model.GMConfig default 4; summed before the scan)")
    p.add_argument("--orders", type=int, default=4, help="scan orders cycled over layers")
    p.add_argument("--scan-mode", default="seq", help="scan topology, one of model.SCAN_MODES (default seq)")
    p.add_argument("--conv2d", type=int, default=0, help="depthwise KxK board convolution per layer (model.GMConfig.conv2d)")
    p.add_argument("--dt-range", default="", help="LO,HI: on a fresh start, re-draw every dt bias log-uniform on [LO, HI] (default init 0.001,0.1)")
    p.add_argument("--bt4-stream-merge", action="store_true", help="merge the BT4 parts one at a time to save disk; read by the job launcher, no effect in this script")
    p.add_argument("--cursor-rows", action="store_true", help="on a resume whose ChessBench / BT4 rows per rank per step differ from the checkpoint's (e.g. --lc0 added mid-run), convert that loader's cursor by rows within its epoch (none replayed, under one batch skipped) instead of reusing its batch count")
    p.add_argument("--bt4-subset", type=int, default=0, help="train on a fixed uniform random subset of N BT4 positions (0 = all)")
    p.add_argument("--bt4-first", type=int, default=0, help="two-phase start: epoch 0 takes BT4 positions [0, N) first, in the order a run on those alone takes them, then the rest (0 = off)")
    p.add_argument("--log-gnorm", action="store_true", help="log the mean pre-clip gradient norm of each 100-step train row (gnorm)")
    p.add_argument("--stop-step", type=int, default=0, help="two-phase start: end cleanly after the checkpoint at this step (a multiple of --ckpt-every, below --steps); a later job of the same --name resumes there (0 = off)")
    p.add_argument("--bt4-ml", action="store_true", help="use BT4's moves-left output as the --mlh target (Bt4Loader ml_src=bt4)")
    p.add_argument("--ray-train", action="store_true",
                   help="ray scan modes: use the fused ray training op (model.RAY_TRAIN; same as CM_RAY_TRAIN=1)")
    p.add_argument("--n-global", type=int, default=0, help="global tokens at the ends of every scan (1 or 2; 0 = none)")
    p.add_argument("--phase-init", type=float, default=0.0, help="rotation phases ~ U(-P, P) at init (0 = off)")
    p.add_argument("--act-scan", type=int, default=0, help="V7 B6: width of the action-scan Q correction over "
                   "the legal-move list (model.ActScan; training and val only); 0 = off")
    p.add_argument("--act-layers", type=int, default=2)
    p.add_argument("--act-mix", type=int, default=1, choices=[0, 1],
                   help="ActScan's mixer: 1 = a bidirectional Mamba over the moves, 0 = none (per-move control)")
    p.add_argument("--aux-heads", default="", help="auxiliary heads, comma list of qst, opp (need --lc0-aux7), wdl "
                   "(V10 B3, BT4's W/D/L; needs --bt4) (model.GMConfig.aux_heads)")
    p.add_argument("--w-qst", type=float, default=0.25, help="weight of the short-term value (qst) loss")
    p.add_argument("--w-wdl", type=float, default=1.0, help="weight of the wdl head's loss (V10 B3, --aux-heads wdl)")
    p.add_argument("--w-opp", type=float, default=0.15, help="weight of the opponent-reply policy (opp) loss")
    p.add_argument("--rank-w", type=float, default=0.0,
                   help="V10 B4: weight of the margin loss on a data/b4_pack.py pack's pairs (0 = off)")
    p.add_argument("--rank-margin", type=float, default=0.05,
                   help="B4: sigmoid(Q(SF's move)) - sigmoid(Q(v6's move)) >= this (expected score)")
    p.add_argument("--lc0-aux7", action="store_true", help="--lc0 is a V7 pack; its lc7 rows feed the aux heads")
    p.add_argument("--lc0-best-q", action="store_true", help="V11: train & validate Lc0 V/WDL targets on clean best_q/best_d instead of exploratory root_q/root_d")
    p.add_argument("--lc0b", default="", help="a second Lc0-format pack (e.g. Stockfish labels from data/c4_pack.py)")
    p.add_argument("--lc0b-frac", type=float, default=0.1, help="share of each batch from --lc0b")
    p.add_argument("--lc0b-root-w", type=float, default=1.0, help="--lc0b value target: root_q vs game result")
    p.add_argument("--lc0b-val-only", action="store_true", help="V11: --lc0b rows train value/WDL/Q only (mask pol, soft_pol, mlh, err, and rep>0)")
    p.add_argument("--lc0b-no-aux7", action="store_true", help="V13: disable aux7 (qst/dst/opp) on --lc0b self-play stream")
    p.add_argument("--lc0b-pol-temp", type=float, default=1.0, help="V13: policy target softening temperature on --lc0b (pt**(1/T) over legal moves)")
    p.add_argument("--fp8-qat", default="", help="V11: opt-in FP8 (e4m3fn) QAT on trunk linears ('pc'=per-channel weights, 'pt'=per-tensor; ''=off)")
    p.add_argument("--attn-layers", default="", help="self-attention layers (model.GMConfig.attn_layers: every:K, all, "
                   "or a comma list); '' = none")
    p.add_argument("--attn-heads", type=int, default=0, help="attention heads (0 = d_model // 32)")
    p.add_argument("--ssd-layers", default="", help="Ray-SSD: layers whose mixer is the dual-form ray SSM "
                   "(model.GMConfig.ssd_layers: every:K, all, or a comma list; needs a ray scan mode); '' = none")
    p.add_argument("--ssd-hp", type=int, default=1, help="SSD heads per line family")
    p.add_argument("--ssd-los", type=float, default=0.0, help="share of each sliding family's SSD heads "
                   "that read only along their line of sight")
    p.add_argument("--ssd-bc", type=int, default=1, help="SSD B / C groups (1, or the number of line families)")
    p.add_argument("--ssd-ng", type=int, default=1, help="SSD decay groups on the state axis (1 = one decay per head)")
    p.add_argument("--ssd-ci", type=int, default=0, help="SSD per-channel input step, rank of its dt projection "
                   "(0 = off: the head's dt)")
    p.add_argument("--wd-ssm-exempt", action="store_true", help="no weight decay on A_log_mag / A_phase / A_log / track_theta")
    p.add_argument("--freeze-ssm-a", action="store_true", help="A_log_mag / A_phase / A_log / track_theta frozen (no gradient: no update, no weight decay)")
    p.add_argument("--bc-groups", type=int, default=1, help="B/C sets per Mamba block: 1, or one per ray-scan channel group (model.GMConfig.bc_groups)")
    p.add_argument("--rope-pairs", type=int, default=0, help="complex state as data-dependent RoPE on B/C, pairs of decay states (model.GMConfig.rope_pairs)")
    p.add_argument("--rope-bound", type=float, default=0.0, help="> 1: rope step bound x sigmoid, bounded, step 1 at init; 0 = softplus (model.GMConfig.rope_bound)")
    p.add_argument("--n-track", type=int, default=0, help="negative-eigenvalue tracking states per Mamba block (model.GMConfig.n_track)")
    p.add_argument("--mimo-mix", action="store_true", help="true MIMO: per-channel mixes of the --mimo-p B / C vectors (model.GMConfig.mimo_mix)")
    p.add_argument("--par-layers", default="", help="hybrid HP: attention layers with a parallel ray-scan Mamba block (model.GMConfig.par_layers)")
    p.add_argument("--par-width", type=int, default=128, help="HP: the parallel block's inner width (model.GMConfig.par_width)")
    p.add_argument("--los-bias", action="store_true", help="hybrid HB: line-of-sight attention-bias templates (model.GMConfig.los_bias)")
    p.add_argument("--wd-exempt", default="", help="comma list of parameter-name suffixes without weight decay")
    p.add_argument("--bc-bias", action="store_true", help="Mamba-3's B/C bias after BCNorm, init 1 (model.GMConfig.bc_bias)")
    p.add_argument("--excl-scan", action="store_true", help="exclusive line-of-sight read in the ray scan modes (model.GMConfig.excl_scan)")
    p.add_argument("--ray-reset", type=float, default=0.0, help="share of each line-family group's channels "
                   "whose state resets at occupied squares (model.GMConfig.ray_reset)")
    p.add_argument("--perm-groups", default="", help="per-sample scan groups replacing the last knight "
                   "chains, e.g. kown,kopp or plist,plist (model.GMConfig.perm_groups)")
    p.add_argument("--batch", type=int, default=1024, help="global batch")
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=0.03, help="policy target temperature (win prob)")
    p.add_argument("--w-q", type=float, default=1.0)
    p.add_argument("--w-v", type=float, default=1.0)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-batches", type=int, default=40)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--prof-steps", type=int, default=0, help="profile this many training steps from step 300 "
                   "(torch.profiler; one 'prof' row in log.jsonl); 0 = off")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=-1,
                   help="torch.manual_seed(N) before the model is built: init only, not the data order (-1 = unset)")
    p.add_argument("--init", default="", help="start from run INIT's latest checkpoint (weights, "
                   "optimizer, step) instead of from scratch; INIT = RUN/stepNNNNNNN "
                   "takes that saved step instead (ckpt/RUN/stepNNNNNNN.pt)")
    p.add_argument("--cooldown", type=int, default=0, help="with --init: decay the LR from INIT's "
                   "current value to ~0 over this many steps (1-sqrt shape), then stop")
    # options described in the module docstring
    p.add_argument("--warm", default="", help="comma list of blob checkpoints RUN/stepNNNNNNN to average")
    p.add_argument("--new-lr-mult", type=float, default=3.0)
    p.add_argument("--warm-layer-map", default="",
                   help="with --warm: this run's layer i = the warm checkpoint's layer MAP[i] (comma list, one entry "
                        "per --layers); an entry ending in n (e.g. 7n) is an inserted copy of that layer with its "
                        "attention out_proj and MLP w3 zeroed, so it passes the residual stream through unchanged at "
                        "the start (grow); leaving source layers out drops them (prune)")
    p.add_argument("--tactics", action="store_true")
    p.add_argument("--smolgen-every", type=int, default=0)
    p.add_argument("--q-bins", type=int, default=0)
    p.add_argument("--mlh", action="store_true")
    p.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"])
    p.add_argument("--min-lr", type=float, default=1e-5, help="cosine schedule minimum LR floor (default 1e-5)")
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--ema", type=float, default=0.0)
    p.add_argument("--overest", type=float, default=1.0)
    p.add_argument("--child-frac", type=float, default=0.0)
    p.add_argument("--w-ml", type=float, default=0.1)
    p.add_argument("--ckpt-root", default="/mnt/ckpt")
    p.add_argument("--lc0", default="", help="Lc0 pack prefix (data/lc0_v6.py) mixed into every batch")
    p.add_argument("--lc0-frac", type=float, default=0.25, help="share of each batch from --lc0")
    p.add_argument("--lc0-root-w", type=float, default=0.75, help="Lc0 value target: root_q vs game result")
    p.add_argument("--lc0-policy-only", action="store_true",
                   help="--lc0 rows train the policy only (no value / Q / moves-left targets)")
    p.add_argument("--lc0-qmin", type=float, default=0.0,
                   help="data/t1_pack.py packs: per-move Q targets only on moves with at least this root visit share")
    p.add_argument("--tb", default="", help="tablebase pack prefix (data/tb_gen.py) mixed into every batch")
    p.add_argument("--tb-frac", type=float, default=0.04)
    p.add_argument("--bt4", default="", help="BT4 policy pack (loader.bt4_merge) over train positions")
    p.add_argument("--bt4-parts", default="", help="comma list of bt4pack/ label parts (fetched by the job launcher)")
    p.add_argument("--bt4-q", default="sf", choices=("sf", "bt4", "mix"), help="Q teacher on the BT4 rows")
    p.add_argument("--bt4-v", default="sf", choices=("sf", "bt4", "mix"), help="value teacher on the BT4 rows")
    p.add_argument("--bt4-mix", type=float, default=0.5, help="BT4's weight in the mix targets")
    p.add_argument("--train-only", default="", help="comma list of parameter-name prefixes that learn")
    # V11 opt-in architecture, target & optimizer flags (all default off -> bit-identical to v6)
    p.add_argument("--spatial-value", action="store_true", help="V11: BT4-style 64x32->256 spatial value/wdl/qst/err & mlh heads")
    p.add_argument("--no-film", action="store_true", help="V11: omit per-layer FiLM on attention layers")
    p.add_argument("--nla", action="store_true", help="V11: CeresNets Non-Linear Attention (SiLU on Q, K, V)")
    p.add_argument("--hist-k", type=int, default=0, help="V11: >1 = feed last K-1 canonical history plies + repetition count")
    p.add_argument("--hist-mamba", type=int, default=0, help="V11: >0 = temporal selective SSM width over history plies per square")
    p.add_argument("--soft-pol", action="store_true", help="V11: auxiliary soft-policy head (extras=True only)")
    p.add_argument("--soft-pol-w", type=float, default=0.5, help="V11: weight of soft-policy loss")
    p.add_argument("--soft-pol-t", type=float, default=4.0, help="V11: temperature of soft-policy target")
    p.add_argument("--w-err", type=float, default=4.0, help="V11: weight of value-error (uncertainty) MSE loss")
    p.add_argument("--lc0-wdl", action="store_true", help="V11: extract WDL targets from Lc0 root_d/result_d")
    p.add_argument("--lc0-err", action="store_true", help="V11: expose game outcome res_ev for value-error head")
    p.add_argument("--opt", default="adamw", choices=("adamw", "muon"), help="V11: optimizer (adamw default, or hybrid muon)")
    p.add_argument("--muon-lr", type=float, default=0.0, help="V11: explicit Muon peak LR (0 = Moonlight auto-scaled from --lr)")
    p.add_argument("--qk-norm", action="store_true", help="V11B: per-head RMSNorm on Q and K before SDPA")
    p.add_argument("--nla-mish", action="store_true", help="V11B: use Mish instead of SiLU for --nla")
    p.add_argument("--loop-core", default="", help="V11B: S,C,R,T Depth-Recurrent Thinking Core (S stem + C core x R + T tail)")
    p.add_argument("--moe-experts", type=int, default=0, help="V11B: >0 = per-board Square-Choice Sparse MoE FFN with E experts")
    p.add_argument("--moe-topk", type=int, default=2, help="V11B: active experts per square on average (C = 64 * topk // E)")
    p.add_argument("--moe-shared", type=float, default=0.5, help="V11B: always-on shared SwiGLU expert width multiplier")
    return p.parse_args()


def blob_url():
    path = os.path.expanduser("~/.gm_url")
    return open(path).read().strip().split("?", 1) if os.path.exists(path) else (None, None)


def azcopy(src, dst):
    return subprocess.run(["/mnt/bin/azcopy", "copy", src, dst, "--log-level", "ERROR"],
                          capture_output=True, text=True).returncode == 0


QL = 80              # Q-bin targets per row (--q-bins): legal moves beyond this are dropped


def losses(model, b, a):
    """b: a targets.py batch dict; a: the run's args (tau, w_q, w_v, w_ml, overest, q_bins).
    Losses per row type follow the masks; the metrics are over ChessBench-style rows."""
    legal, win, qmask = b["legal"], b["win"], b["qmask"]
    if getattr(a, "act_scan", 0):
        # V7 B6: ActScan reads the legal moves in ascending move index, -1 after them (beyond QL: dropped)
        li = legal.float().topk(QL, -1).indices
        key = torch.where(legal.gather(1, li), li, li + 8192).sort(1).values
        q_idx = torch.where(key < 8192, key, torch.full_like(key, -1))
    else:
        q_idx = qmask.float().topk(QL, -1).indices if a.q_bins else None
    with torch.autocast(legal.device.type, dtype=torch.bfloat16):
        if "hist" in b or "rep" in b:
            o = model(b["pieces"], b["glob"], b["ep_sq"], q_idx=q_idx, extras=True,
                      hist=b.get("hist"), hist_mask=b.get("hist_mask"), rep=b.get("rep"))
        else:
            o = model(b["pieces"], b["glob"], b["ep_sq"], q_idx=q_idx, extras=True)
    pl, ql, vl = o["pol"].float(), o["q"].float(), o["value"].float()
    pm, vm = b["pmask"].float(), b["vmask"].float()
    best = win.masked_fill(~legal, -1.0).amax(-1)
    tgt = ((win - best.unsqueeze(1)) / a.tau).masked_fill(~legal, NEG).softmax(-1)
    if b["pol"] is not None:
        tgt = torch.where(b["ptgt"].unsqueeze(1), b["pol"], tgt)
    logp = pl.masked_fill(~legal, NEG).log_softmax(-1)
    l_pol = (-(tgt * logp).sum(-1) * pm).sum() / pm.sum().clamp_min(1)
    over = a.overest - 1.0
    if a.q_bins:
        qb = o["qbins"]
        tw, m = win.gather(1, q_idx), qmask.gather(1, q_idx).float()
        t = hl_gauss_target(tw.reshape(-1), bins=a.q_bins).view(*tw.shape, a.q_bins)
        ce = -(t * qb.log_softmax(-1)).sum(-1)
        pred = model_expect(qb)
        wgt = m * (1 + over * (pred > tw).float())
        l_q = (ce * wgt).sum() / m.sum().clamp_min(1)
    else:
        bce = F.binary_cross_entropy_with_logits(ql, win, reduction="none")
        qm = qmask.float()
        wgt = qm * (1 + over * (torch.sigmoid(ql) > win).float())
        l_q = (bce * wgt).sum() / qm.sum().clamp_min(1)
    l_v = (-(hl_gauss_target(b["vt"]) * vl.log_softmax(-1)).sum(-1) * vm).sum() / vm.sum().clamp_min(1)
    loss = l_pol + a.w_q * l_q + a.w_v * l_v
    out = {"l_pol": l_pol, "l_q": l_q, "l_v": l_v}
    if "mlh" in o:
        mm = b["mlmask"].float()
        mt = hl_gauss_target(ml_scale(b["mlt"]), bins=ML_BINS)
        l_ml = (-(mt * o["mlh"].float().log_softmax(-1)).sum(-1) * mm).sum() / mm.sum().clamp_min(1)
        loss = loss + a.w_ml * l_ml
        out["l_ml"] = l_ml
    if "qst" in o and "qst" in b:                   # short-term value (Lc0 V7 rows)
        sm = b["qstmask"].float()
        l_qst = (-(hl_gauss_target(b["qst"]) * o["qst"].float().log_softmax(-1)).sum(-1) * sm).sum() / sm.sum().clamp_min(1)
        loss = loss + a.w_qst * l_qst
        out["l_qst"] = l_qst
    elif "qst" in o:
        loss = loss + 0.0 * o["qst"].sum()
    if "opp" in o and "oppt" in b:                  # the opponent's reply (KataGo's auxiliary policy)
        om = b["oppmask"].float()
        lp = o["opp"].float().log_softmax(-1).gather(1, b["oppt"].unsqueeze(1)).squeeze(1)
        l_opp = (-lp * om).sum() / om.sum().clamp_min(1)
        loss = loss + a.w_opp * l_opp
        out["l_opp"] = l_opp
    elif "opp" in o:
        loss = loss + 0.0 * o["opp"].sum()
    if "wdl" in o and "wdlt" in b:                  # V10 B3 / V11: W/D/L
        wm = b["wdlmask"].float()
        l_wdl = (-(b["wdlt"] * o["wdl"].float().log_softmax(-1)).sum(-1) * wm).sum() / wm.sum().clamp_min(1)
        loss = loss + a.w_wdl * l_wdl
        out["l_wdl"] = l_wdl
    if "soft_pol" in o and getattr(a, "soft_pol_w", 0.0) > 0:     # V11: softened policy aux head
        stgt = tgt.clamp_min(0.0).pow(1.0 / getattr(a, "soft_pol_t", 4.0)).masked_fill(~legal, 0.0)
        stgt = stgt / stgt.sum(-1, keepdim=True).clamp_min(1e-6)
        slogp = o["soft_pol"].float().masked_fill(~legal, NEG).log_softmax(-1)
        l_spol = (-(stgt * slogp).sum(-1) * pm).sum() / pm.sum().clamp_min(1)
        loss = loss + a.soft_pol_w * l_spol
        out["l_spol"] = l_spol
    if "err" in o and "res_ev" in b:                              # V11: value-error (uncertainty) head
        em = b["errmask"].float()
        pred_ev = value_from_bins(vl).detach()
        etgt = (b["res_ev"] - pred_ev).pow(2).clamp(0.0, 1.0)
        epred = F.softplus(o["err"].float().squeeze(-1))
        l_err = ((epred - etgt).pow(2) * em).sum() / em.sum().clamp_min(1)
        loss = loss + getattr(a, "w_err", 4.0) * l_err
        out["l_err"] = l_err
    if "rkm" in b and b["rkm"].any():               # V10 B4: SF's order on v6's blind-spot pairs (not SF's scale)
        km = b["rkm"].float()
        rr = torch.arange(len(km), device=km.device)
        dq = torch.sigmoid(ql[rr, b["rkg"]]) - torch.sigmoid(ql[rr, b["rkb"]])
        l_rank = (F.relu(getattr(a, "rank_margin", 0.05) - dq) * km).sum() / km.sum().clamp_min(1)
        if getattr(a, "rank_w", 0.0):
            loss = loss + a.rank_w * l_rank
        out["l_rank"] = l_rank
        out["rank_acc"] = ((dq > 0).float() * km).sum() / km.sum().clamp_min(1)
    with torch.no_grad():
        # rows with a Stockfish label on every legal move (ChessBench, tablebase and BT4 rows; not
        # Lc0 rows, whose Q targets cover the best and played moves only)
        cb = (b["pmask"] & legal.any(-1) & (qmask == legal).all(-1)).float()
        n = cb.sum().clamp_min(1)
        pa = pl.masked_fill(~legal, NEG).argmax(-1)
        if b["pol"] is not None:
            # agreement with the explicit policy target's top move (BT4 / Lc0 rows)
            dm = (b["ptgt"] & legal.any(-1)).float()
            out["dist_top1"] = ((pa == b["pol"].argmax(-1)).float() * dm).sum() / dm.sum().clamp_min(1)
        if "wdl" in o and "wdlt" in b:
            wp = o["wdl"].float().softmax(-1)
            wev = wp[:, 0] + 0.5 * wp[:, 1]
            wm = b["wdlmask"].float()
            out["wdl_mae"] = ((wev - b["vt"]).abs() * wm).sum() / wm.sum().clamp_min(1)
        qa = ql.masked_fill(~legal, NEG).argmax(-1)
        wa = win.masked_fill(~legal, -1.0).argmax(-1)
        r = torch.arange(len(pa), device=pa.device)
        qe = torch.sigmoid(ql)
        # the search's leaf value (puct_rs --leaf q: max over the legal moves of sigmoid(Q)) against the best label
        leaf = qe.masked_fill(~legal, 0.0).amax(-1)
        out.update({"pol_top1": ((pa == wa).float() * cb).sum() / n,
                    "q_top1": ((qa == wa).float() * cb).sum() / n,
                    # regret: win probability given up by playing the head's choice vs the best move
                    "pol_regret": ((best - win[r, pa]) * cb).sum() / n,
                    "q_regret": ((best - win[r, qa]) * cb).sum() / n,
                    "v_mae": ((value_from_bins(vl) - b["vt"]).abs() * vm).sum() / vm.sum().clamp_min(1),
                    "leaf_mae": ((leaf - best).abs() * cb).sum() / n,
                    "leaf_bias": ((leaf - best) * cb).sum() / n,
                    "q_mae": ((qe - win).abs() * qmask * cb.unsqueeze(1)).sum()
                             / (qmask * cb.unsqueeze(1)).sum().clamp_min(1)})
    return loss, out


def init_src(init):
    """--init's blob path: RUN -> ckpt/RUN/latest.pt; RUN/stepNNNNNNN -> ckpt/RUN/stepNNNNNNN.pt (a fork from a
    saved step, e.g. the last constant-LR checkpoint before a WSD decay)."""
    run, _, st = init.partition("/")
    if st:
        assert run and st.startswith("step") and st[4:].isdigit() and "/" not in st, init
        return f"ckpt/{run}/{st}.pt"
    return f"ckpt/{init}/latest.pt"


def model_expect(qb):
    nb = qb.shape[-1]
    c = (torch.arange(nb, device=qb.device, dtype=torch.float32) + 0.5) / nb
    return (qb.softmax(-1) * c).sum(-1)


def remap_layers(sd, spec, n_layers):
    """--warm-layer-map: the state dict with layers.i.* taken from the source's layers.MAP[i].*; an entry "Kn" copies
    layer K with attn.out_proj.weight and mlp.w3.weight zeroed (the inserted layer adds nothing to the residual stream
    at the start). Every non-layer tensor is kept as it is."""
    ents = [e.strip() for e in spec.split(",") if e.strip()]
    if len(ents) != n_layers:
        raise SystemExit(f"--warm-layer-map has {len(ents)} entries, --layers is {n_layers}")
    out = {k: v for k, v in sd.items() if not k.startswith("layers.")}
    for i, e in enumerate(ents):
        new = e.endswith("n")
        src = int(e[:-1] if new else e)
        pre = f"layers.{src}."
        ks = [k for k in sd if k.startswith(pre)]
        if not ks:
            raise SystemExit(f"--warm-layer-map: the warm checkpoint has no layer {src}")
        for k in ks:
            t = sd[k].clone()
            if new and (k.endswith(".attn.out_proj.weight") or k.endswith(".mlp.w3.weight")):
                t.zero_()
            out[f"layers.{i}." + k[len(pre):]] = t
    return out


def warm_start(a, model, base, sas, ck_dir, rank, ddp):
    """--warm: average the listed blob checkpoints into ck_dir/start.pt (rank 0, also copied to
    blob ckpt/RUN/start.pt for the record), load it non-strictly. Returns (new parameter names,
    data cursor continuing the source run's stream at this run's batch size)."""
    start = os.path.join(ck_dir, "start.pt")
    if rank == 0:
        avg, meta = None, []
        for spec in a.warm.split(","):
            spec = spec.strip()
            if os.path.exists(spec):                 # a local file (tests)
                local, tmp = spec, False
            else:
                run, name = spec.split("/")
                local, tmp = os.path.join(ck_dir, f"warm_{run}_{name}.pt"), True
                if not os.path.exists(local) and not azcopy(f"{base}/ckpt/{run}/{name}.pt?{sas}", local):
                    raise SystemExit(f"--warm: could not fetch ckpt/{run}/{name}.pt")
            ck = torch.load(local, map_location="cpu", weights_only=False)
            sd = {k: v.float() for k, v in ck["model"].items()}
            avg = sd if avg is None else {k: avg[k] + sd[k] for k in avg}
            meta.append({"src": spec, "step": ck["step"], "data_pos": ck.get("data_pos", ck["step"]),
                         "batch": ck.get("args", {}).get("batch", a.batch)})
            if tmp:
                os.remove(local)
        avg = {k: v / len(meta) for k, v in avg.items()}
        if a.warm_layer_map:
            avg = remap_layers(avg, a.warm_layer_map, a.layers)
            meta[-1]["layer_map"] = a.warm_layer_map
        torch.save({"model": avg, "warm": meta}, start + ".tmp"); os.replace(start + ".tmp", start)
        if base:
            azcopy(start, f"{base}/ckpt/{a.run}/start.pt?{sas}")
    if ddp:
        dist.barrier()
    st = torch.load(start, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(st["model"], strict=False)
    if unexpected:
        raise SystemExit(f"--warm: checkpoint keys the model lacks: {unexpected[:5]}")
    last = max(st["warm"], key=lambda m: m["step"])
    if rank == 0:
        print(f"warm start from the average of {[m['src'] for m in st['warm']]}; "
              f"{len(missing)} new tensors", flush=True)
    return list(missing), last["data_pos"] * last["batch"]


def main():
    a = args_()
    if a.stop_step and not (0 < a.stop_step < a.steps and a.stop_step % a.ckpt_every == 0):
        raise SystemExit(f"--stop-step must be below --steps and a multiple of --ckpt-every, got {a.stop_step}")
    if a.bt4_first and not a.bt4:
        raise SystemExit("--bt4-first needs --bt4")
    aux = set(a.aux_heads.split(",")) - {""}
    if aux & {"qst", "opp"} and not a.lc0_aux7:     # those aux heads' targets come from V7 Lc0 rows only
        raise SystemExit("--aux-heads qst / opp need --lc0-aux7")
    if "wdl" in aux and not (a.bt4 or a.lc0_wdl):   # V10 B3 / V11: W/D/L from BT4 or Lc0
        raise SystemExit("--aux-heads wdl needs --bt4 or --lc0-wdl")
    if "err" in aux and not a.lc0_err:
        raise SystemExit("--aux-heads err needs --lc0-err")
    if (a.lc0_aux7 or a.lc0_wdl or a.lc0_err) and not a.lc0:
        raise SystemExit("--lc0-aux7 / --lc0-wdl / --lc0-err need --lc0")
    if a.ray_train:                     # opt-in: the fused ray training op in grouped_mamba
        import model as _model
        _model.RAY_TRAIN = True
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if a.seed >= 0:                    # seeds the init only; the data order is shared
        torch.manual_seed(a.seed)
    cfg = GMConfig(d_model=a.d_model, n_layer=a.layers, d_state=a.d_state, expand=a.expand,
                   mlp_mult=a.mlp_mult, mimo_p=a.mimo_p,
                   n_orders=a.orders,
                   use_triton_scan=dev.type == "cuda", grad_checkpoint=a.grad_ckpt,
                   tactics=a.tactics, smolgen_every=a.smolgen_every, q_bins=a.q_bins, mlh=a.mlh,
                   scan_mode=a.scan_mode, n_global=a.n_global, phase_init=a.phase_init, conv2d=a.conv2d,
                   bc_bias=a.bc_bias, excl_scan=a.excl_scan, ray_reset=a.ray_reset, perm_groups=a.perm_groups,
                   attn_layers=a.attn_layers, attn_heads=a.attn_heads, aux_heads=a.aux_heads,
                   ssd_layers=a.ssd_layers, ssd_hp=a.ssd_hp, ssd_los=a.ssd_los, ssd_bc=a.ssd_bc,
                   ssd_ng=a.ssd_ng, ssd_ci=a.ssd_ci, act_scan=a.act_scan, act_layers=a.act_layers,
                   act_mix=a.act_mix, bc_groups=a.bc_groups, rope_pairs=a.rope_pairs, n_track=a.n_track,
                   mimo_mix=a.mimo_mix, rope_bound=a.rope_bound, par_layers=a.par_layers, par_width=a.par_width,
                   los_bias=a.los_bias, spatial_value=a.spatial_value, no_film=a.no_film, nla=a.nla,
                   hist_k=a.hist_k, hist_mamba=a.hist_mamba, soft_pol=a.soft_pol,
                   qk_norm=a.qk_norm, nla_mish=a.nla_mish, loop_core=a.loop_core,
                   moe_experts=a.moe_experts, moe_topk=a.moe_topk, moe_shared=a.moe_shared)
    model = MambaGM(cfg).to(dev)
    if a.dt_range:
        # Mamba's dt-bias init (engine/mamba.py) on another range; a fresh run's start only (a resume or a warm
        # start loads over it). Own generator, so every DDP rank draws the same values.
        lo, hi = (float(x) for x in a.dt_range.split(","))
        gen = torch.Generator().manual_seed(20261016)
        with torch.no_grad():
            for layer in model.layers:
                if layer.mamba is None:                  # an attention layer
                    continue
                bias = layer.mamba.dt_proj.bias
                dt = torch.exp(torch.rand(bias.numel(), generator=gen) * (math.log(hi) - math.log(lo)) + math.log(lo))
                bias.copy_((dt + torch.log(-torch.expm1(-dt))).to(bias))
    nparams = sum(p.numel() for p in model.parameters())

    ck_dir = os.path.join(a.ckpt_root, a.run); os.makedirs(ck_dir, exist_ok=True)
    base, sas = blob_url()
    step = 0
    data_pos = 0      # training batches this rank has consumed: the loader's resume cursor
    latest = os.path.join(ck_dir, "latest.pt")
    if rank == 0 and base:
        # take blob's checkpoint unless this node holds a newer one. A node's temp disk can keep
        # an older latest.pt of this run (it ran here, moved on and came back); resuming from it
        # would repeat steps and overwrite blob with the older line
        def step_of(p):
            return torch.load(p, map_location="cpu", weights_only=False)["step"]
        got = latest + ".blob"
        if azcopy(f"{base}/ckpt/{a.run}/latest.pt?{sas}", got) and os.path.exists(got):
            if not os.path.exists(latest) or step_of(got) > step_of(latest):
                os.replace(got, latest)
                # the run's log history goes with it: a resumed run appends to it, and uploading
                # a fresh or stale local log would overwrite the history in blob
                azcopy(f"{base}/ckpt/{a.run}/log.jsonl?{sas}", os.path.join(ck_dir, "log.jsonl"))
            else:
                os.remove(got)
        if os.path.exists(latest) and not os.path.exists(os.path.join(ck_dir, "log.jsonl")):
            azcopy(f"{base}/ckpt/{a.run}/log.jsonl?{sas}", os.path.join(ck_dir, "log.jsonl"))
    if ddp:
        dist.barrier()
    fresh = not os.path.exists(latest)
    if fresh and a.init:
        # a cooldown fork: take INIT's state once; from then on this run resumes from its own
        if rank == 0 and base:
            azcopy(f"{base}/{init_src(a.init)}?{sas}", latest + ".init")
            # keep the starting point in blob too (start.pt): the before/after comparison needs it
            azcopy(latest + ".init", f"{base}/ckpt/{a.run}/start.pt?{sas}")
            os.replace(latest + ".init", latest)
        if ddp:
            dist.barrier()
    per_rank = a.batch // world
    n_lc0 = int(round(a.lc0_frac * per_rank)) if a.lc0 else 0
    n_tb = int(round(a.tb_frac * per_rank)) if a.tb else 0
    n_lc0b = int(round(a.lc0b_frac * per_rank)) if a.lc0b else 0
    cb_rank = per_rank - n_lc0 - n_tb - n_lc0b  # ChessBench rows per rank per step
    data_pos_lc0 = data_pos_tb = data_pos_lc0b = 0
    ck = torch.load(latest, map_location="cpu", weights_only=False) if os.path.exists(latest) else None
    new_keys = []
    if ck is not None:
        new_keys = ck.get("new_keys", [])
        if a.bt4_first and ck.get("world", world) != world:     # the data cursor counts per-rank batches
            raise SystemExit(f"--bt4-first resume: checkpoint written by world {ck['world']}, this job has {world}")
    elif a.warm:
        new_keys, consumed = warm_start(a, model, base, sas, ck_dir, rank, ddp)
        data_pos = consumed // (cb_rank * world) if cb_rank > 0 else 0  # continue the source run's stream
        if a.bt4:
            data_pos = 0                               # a new stream: the BT4-labelled positions

    if a.train_only:
        # everything else frozen: no gradient, so the optimiser and the EMA (a lerp) leave it exact
        keep = tuple(x for x in a.train_only.split(",") if x)
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(keep))
        if rank == 0:
            print(f"training only {a.train_only}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
                  f"of {nparams:,} params", flush=True)

    if a.freeze_ssm_a:
        # the decay spectrum held where it is: AdamW neither steps nor decays a tensor without a gradient, and the
        # groups below are built as without the flag (an --init fork loads its source's optimiser state)
        for n, p in model.named_parameters():
            if n.rsplit(".", 1)[-1] in ("A_log_mag", "A_phase", "A_log", "track_theta"):
                p.requires_grad_(False)

    # parameter groups: weight decay on matrices (not the square embedding); parameters that new
    # options added to a warm-started model learn at --new-lr-mult x the LR
    groups = {}
    nk = set(new_keys)
    for n, p in model.named_parameters():
        wd = a.wd if (p.dim() >= 2 and "square" not in n) else 0.0
        if a.wd_ssm_exempt and n.rsplit(".", 1)[-1] in ("A_log_mag", "A_phase", "A_log", "track_theta"):
            wd = 0.0                        # the decay rates and phases are not weights to shrink
        if a.wd_exempt and n.rsplit(".", 1)[-1] in a.wd_exempt.split(","):
            wd = 0.0
        mult = a.new_lr_mult if n in nk else 1.0
        is_muon = (a.opt == "muon" and p.dim() == 2 and n.startswith(("layers.", "agen.", "loop_in", "loop_gate", "loop_out"))
                   and "norm" not in n and "static" not in n and "los_w" not in n and "router" not in n)
        groups.setdefault((wd, mult, is_muon), []).append(p)
    if a.opt == "muon":
        mratio = (a.muon_lr / a.lr) if a.muon_lr > 0 else 0.0
        opt = MuonAdamW([{"params": ps, "weight_decay": wd, "mult": mult, "muon": is_muon,
                          "muon_lr_ratio": mratio}
                         for (wd, mult, is_muon), ps in sorted(groups.items())],
                        lr=a.lr, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW([{"params": ps, "weight_decay": wd, "mult": mult}
                                 for (wd, mult, _), ps in sorted(groups.items())],
                                lr=a.lr, betas=(0.9, 0.95), fused=dev.type == "cuda")
    ema = [p.detach().clone().float() for p in model.parameters()] if a.ema else None

    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        if ema is not None:
            src = ck.get("ema") or dict(model.named_parameters())
            ema = [src[n].detach().to(dev).float().clone() for n, _ in model.named_parameters()]
        # a checkpoint without a data cursor: continue at batch `step` of the stream, which is past
        # every batch it can have consumed
        data_pos = ck.get("data_pos", step)
        data_pos_lc0 = ck.get("data_pos_lc0", 0)
        data_pos_tb = ck.get("data_pos_tb", 0)
        data_pos_lc0b = ck.get("data_pos_lc0b", 0)
        if a.cooldown:
            prev = ck.get("args", {})
            if "cd_s0" in prev:                  # resuming the fork itself
                a.cd_s0, a.cd_lr0 = prev["cd_s0"], prev["cd_lr0"]
            else:                                # first start: INIT's schedule at its step
                lr, wu, n = prev["lr"], prev["warmup"], prev["steps"]
                frac = min(1.0, (step - wu) / max(1, n - wu))
                lr0 = 1e-5 + 0.5 * (lr - 1e-5) * (1 + math.cos(math.pi * frac))
                if prev.get("schedule") == "wsd":    # a WSD INIT's own LR at its step (constant before its decay)
                    d0 = n * (1 - prev.get("decay_frac", 0.2))
                    lr0 = (lr * (step + 1) / wu if step < wu else lr if step < d0
                           else max(1e-7, lr * (1 - math.sqrt(min(1.0, (step - d0) / max(1, n - d0))))))
                a.cd_s0, a.cd_lr0 = step, lr0
            a.steps = a.cd_s0 + a.cooldown
        if rank == 0:
            print(f"resumed {a.run} at step {step}"
                  + (f" (cooldown from step {a.cd_s0}, lr {a.cd_lr0:.3g} -> 0 by {a.steps})" if a.cooldown else ""),
                  flush=True)
    elif a.cooldown:
        raise SystemExit("--cooldown needs --init with a checkpoint to start from")
    elif ema is not None:
        ema = [p.detach().clone().float() for p in model.parameters()]   # after the warm load
    if a.fp8_qat:
        n_qat = _apply_fp8_qat(model, a.fp8_qat)
        if rank == 0:
            print(f"fp8_qat mode={a.fp8_qat} wrapped {n_qat} trunk linears (exact StaticFP8Linear match)", flush=True)
    fwd = model if a.no_compile else torch.compile(model)
    if ddp:
        fwd = torch.nn.parallel.DistributedDataParallel(fwd, device_ids=[dev.index])

    if a.bt4_ml and not (a.mlh and a.bt4):
        raise SystemExit("--bt4-ml needs --mlh and --bt4")
    if cb_rank < 0:
        raise SystemExit(f"batch fractions exceed 1.0: cb_rank={cb_rank}")
    if cb_rank > 0 and not a.data:
        raise SystemExit("--data is required when cb_rank > 0 (or set --lc0-frac 1.0)")
    # --cursor-rows: the batch size the checkpoint's data_pos counts in, when this resume changed it (else 0)
    start_b = (cursor_rows_b(ck["args"], ck.get("world", world), cb_rank)
               if a.cursor_rows and ck is not None and "args" in ck and cb_rank > 0 else 0)
    if cb_rank > 0:
        train = (Bt4Loader(a.bt4, a.data, cb_rank, dev, q_src=a.bt4_q, v_src=a.bt4_v, mix=a.bt4_mix,
                           **({"ml_src": "bt4"} if a.bt4_ml else {}), **({"subset": a.bt4_subset} if a.bt4_subset else {}),
                           **({"first": a.bt4_first} if a.bt4_first else {}),
                           **({"wdl_src": "bt4"} if "wdl" in a.aux_heads.split(",") else {}),
                           rank=rank, world=world, start=data_pos, start_b=start_b) if a.bt4
                 else GroupedLoader(a.data, cb_rank, dev, rank=rank, world=world, start=data_pos, start_b=start_b))
    else:
        train = None
    if start_b and train is not None:
        if rank == 0:
            print(f"--cursor-rows: data cursor {data_pos:,} batches of {start_b} rows -> {train.start:,} batches of "
                  f"{cb_rank} (epoch {train.start // train.per_epoch}, batch {train.start % train.per_epoch:,})", flush=True)
        data_pos = train.start
    lc0_kw = dict(w_root=a.lc0_root_w, qmin=a.lc0_qmin, policy_only=a.lc0_policy_only,
                  wdl=a.lc0_wdl, err=a.lc0_err, hist_k=a.hist_k, best_q=a.lc0_best_q, rank=rank, world=world, start=data_pos_lc0,
                  **({"aux7": True} if a.lc0_aux7 else {}))
    lc0 = ((MultiLc0Loader(a.lc0, n_lc0, dev, **lc0_kw) if "," in a.lc0 else Lc0Loader(a.lc0, n_lc0, dev, **lc0_kw))
           if n_lc0 else None)
    lc0b_kw = dict(w_root=a.lc0b_root_w, wdl=a.lc0_wdl,
                   aux7=(a.lc0_aux7 and not a.lc0b_val_only and not a.lc0b_no_aux7),
                   err=(a.lc0_err and not a.lc0b_val_only), hist_k=a.hist_k,
                   val_q_only=a.lc0b_val_only, pol_temp=a.lc0b_pol_temp,
                   rank=rank, world=world, start=data_pos_lc0b)
    lc0b = ((MultiLc0Loader(a.lc0b, n_lc0b, dev, **lc0b_kw) if "," in a.lc0b else Lc0Loader(a.lc0b, n_lc0b, dev, **lc0b_kw))
            if n_lc0b else None)
    tbl = GroupedLoader(a.tb, n_tb, dev, seed=1, rank=rank, world=world, start=data_pos_tb) if n_tb else None
    assert any(x is not None for x in (train, lc0, lc0b, tbl)), "no active training data loader"
    # fixed validation batches: every check scores the same positions, so the val log is a trend
    val = fixed_batches(a.val, per_rank, a.val_batches, rank, world) if a.val else None
    val_lc0 = (lc0_fixed_batches(a.val_lc0, per_rank, a.val_lc0_batches, w_root=a.lc0_root_w, aux7=a.lc0_aux7,
                                 wdl=a.lc0_wdl, err=a.lc0_err, hist_k=a.hist_k, best_q=a.lc0_best_q, rank=rank, world=world)
               if a.val_lc0 else None)
    if rank == 0:
        primary = train if train is not None else lc0
        print(f"MambaGM d={a.d_model} L={a.layers} N={a.d_state} ex={a.expand}: "
              f"{nparams/1e6:.1f}M params | train positions {primary.n:,} | world {world} | "
              f"batch {a.batch} | steps {a.steps} | data cursor batch {data_pos:,} "
              f"(epoch {primary.epoch}, batch {primary.skip:,} of {primary.per_epoch:,})"
              + (f" | opt={a.opt} sv={a.spatial_value} nofilm={a.no_film} nla={a.nla} hist={a.hist_k} hm={a.hist_mamba}"
                 if (a.opt != "adamw" or a.spatial_value or a.no_film or a.nla or a.hist_k or a.hist_mamba) else "")
              + (f" | v2: tactics={a.tactics} smolgen_every={a.smolgen_every} q_bins={a.q_bins} "
                 f"mlh={a.mlh} ema={a.ema} overest={a.overest} child={a.child_frac} "
                 f"new tensors={len(new_keys)}" if (a.warm or new_keys) else ""), flush=True)
        log = open(os.path.join(ck_dir, "log.jsonl"), "a")

    def lr_at(s):
        if a.cooldown:
            return max(1e-7, a.cd_lr0 * (1 - math.sqrt(min(1.0, (s - a.cd_s0) / a.cooldown))))
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        if a.schedule == "wsd":
            d0 = a.steps * (1 - a.decay_frac)
            if s < d0:
                return a.lr
            return max(1e-7, a.lr * (1 - math.sqrt(min(1.0, (s - d0) / max(1, a.steps - d0)))))
        frac = (s - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * min(frac, 1.0)))

    def run_val(tag):
        model.eval(); vacc = {}
        with torch.no_grad():
            for raw in val:
                vb = targets.from_cb(*decode(*(t.to(dev, non_blocking=True) for t in raw)))
                _, vm = losses(model, vb, a)
                for k, v in vm.items():
                    vacc[k] = vacc.get(k, 0.0) + float(v) / a.val_batches
        if ddp:
            t = torch.tensor(list(vacc.values()), device=dev); dist.all_reduce(t)
            vacc = dict(zip(vacc, (t / world).tolist()))
        if rank == 0:
            print(f"{tag} " + " ".join(f"{k}={v:.4g}" for k, v in vacc.items()), flush=True)
            log.write(json.dumps({"kind": tag.lower(), "step": step, **vacc}) + "\n"); log.flush()
        model.train()

    def run_val_lc0(tag):
        model.eval(); vacc = {}
        with torch.no_grad():
            for raw in val_lc0:
                vb = decode_lc0_val(raw, dev, w_root=a.lc0_root_w, wdl=a.lc0_wdl, err=a.lc0_err, hist_k=a.hist_k, best_q=a.lc0_best_q)
                _, vm = losses(model, vb, a)
                for k, v in vm.items():
                    vacc[k] = vacc.get(k, 0.0) + float(v) / a.val_lc0_batches
        if ddp:
            t = torch.tensor(list(vacc.values()), device=dev); dist.all_reduce(t)
            vacc = dict(zip(vacc, (t / world).tolist()))
        if rank == 0:
            print(f"{tag} " + " ".join(f"{k}={v:.4g}" for k, v in vacc.items()), flush=True)
            log.write(json.dumps({"kind": tag.lower(), "step": step, **vacc}) + "\n"); log.flush()
        model.train()

    def swap_ema():
        # exchange the live weights and the EMA in place (twice = restored)
        with torch.no_grad():
            for p, e in zip(model.parameters(), ema):
                tmp = p.detach().clone(); p.copy_(e); e.copy_(tmp)

    model.train()
    t0, seen, acc = time.time(), 0, {}
    prof = None                                # --prof-steps
    while step < (a.stop_step or a.steps):     # --stop-step ends the run cleanly at that checkpoint
        if a.prof_steps and rank == 0 and step == 300 and prof is None:
            torch.cuda.synchronize()
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                      torch.profiler.ProfilerActivity.CUDA])
            prof.__enter__(); prof_t0, prof_end = time.time(), step + a.prof_steps
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("mult", 1.0)
        parts = []
        if train is not None:
            b0 = next(train) if a.bt4 else targets.from_cb(*next(train))   # Bt4Loader gives the dict
            parts.append(b0)
            if a.child_frac:
                cr = targets.child_rows(b0, a.child_frac)
                if cr is not None:
                    parts.append(cr)
        if lc0 is not None:
            parts.append(next(lc0))
            data_pos_lc0 += 1
        if tbl is not None:
            parts.append(targets.from_cb(*next(tbl)))
            data_pos_tb += 1
        if lc0b is not None:
            b_lc0b = next(lc0b)
            if rank == 0 and step == 100:
                mf = {k: round(float(b_lc0b[k].float().mean().item()), 4)
                      for k in ("pmask", "vmask", "wdlmask", "mlmask", "qstmask", "dstmask", "oppmask", "errmask")
                      if k in b_lc0b}
                print(f"lc0b_masks@100: {mf}", flush=True)
            parts.append(b_lc0b)
            data_pos_lc0b += 1
        b = parts[0] if len(parts) == 1 else targets.cat(parts)
        loss, m = losses(fwd, b, a)
        if train is not None:
            data_pos += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            if rank == 0:
                print(f"step {step}: non-finite grad norm, skipped", flush=True)
            continue
        opt.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach().float() for p in model.parameters()], 1.0 - a.ema)
        step += 1; seen += a.batch
        if prof is not None and step == prof_end:
            torch.cuda.synchronize(); wall = time.time() - prof_t0
            prof.__exit__(None, None, None)
            row = prof_summary(prof, wall, a.prof_steps)
            print(f"PROF {a.prof_steps} steps: wall {wall:.2f} s, device {row['device_s']:.2f} s", flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
            prof = False                       # once
            t0, seen, acc = time.time(), 0, {}  # the profiled window does not count toward pos/s
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        acc["n"] = acc.get("n", 0) + 1
        if a.log_gnorm:                        # the gradient trace of a loss spike
            acc["gnorm"] = acc.get("gnorm", 0.0) + float(gn)
        if step % 100 == 0 and rank == 0:
            dt = time.time() - t0
            rec = {"step": step, "lr": lr_at(step), "pos_s": seen / dt,
                   **{k: v / acc["n"] for k, v in acc.items() if k != "n"}}
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            log.write(json.dumps({"kind": "train", **rec}) + "\n"); log.flush()
            t0, seen, acc = time.time(), 0, {}
        if step % a.val_every == 0:
            if val is not None:
                run_val("VAL")
            if val_lc0 is not None:
                run_val_lc0("VAL_LC0")
            if ema is not None and (val is not None or val_lc0 is not None):
                swap_ema()
                if val is not None:
                    run_val("VAL_EMA")
                if val_lc0 is not None:
                    run_val_lc0("VAL_LC0_EMA")
                swap_ema()
        if step % a.ckpt_every == 0 or step == a.steps:
            if rank == 0:
                ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                      "data_pos": data_pos, "data_pos_lc0": data_pos_lc0,
                      "data_pos_tb": data_pos_tb, **({"data_pos_lc0b": data_pos_lc0b} if lc0b is not None else {}), "cfg": cfg.__dict__,
                      "args": vars(a), "new_keys": new_keys}
                if a.stop_step or a.bt4_first:
                    ck["world"] = world
                if ema is not None:
                    ck["ema"] = {n: e.detach().cpu() for (n, _), e in zip(model.named_parameters(), ema)}
                tmp = latest + ".tmp"; torch.save(ck, tmp); os.replace(tmp, latest)
                if base:
                    azcopy(latest, f"{base}/ckpt/{a.run}/latest.pt?{sas}")
                    azcopy(os.path.join(ck_dir, "log.jsonl"), f"{base}/ckpt/{a.run}/log.jsonl?{sas}")
                    if step % (a.ckpt_every * 10) == 0 or step == a.steps:
                        azcopy(latest, f"{base}/ckpt/{a.run}/step{step:07d}.pt?{sas}")
                        if ema is not None:
                            # the EMA as a stand-alone evaluator checkpoint (uci_gm.load format)
                            em = dict(model.state_dict())
                            em.update(ck["ema"])
                            ep = latest + ".ema"
                            torch.save({"model": em, "step": step, "cfg": cfg.__dict__, "args": vars(a)}, ep)
                            azcopy(ep, f"{base}/ckpt/{a.run}/ema{step:07d}.pt?{sas}")
            if ddp:
                dist.barrier()
    if train is not None:
        train.close()
    for extra in (lc0, tbl, lc0b):
        if extra is not None:
            extra.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

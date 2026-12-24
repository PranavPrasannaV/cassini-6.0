"""MambaGM: the evaluator network for MARS.

A Mamba (selective state-space) network over the 64 squares, built from the same
Mamba3Block as the original Eval Mamba (engine/mamba.py: complex transitions, MIMO,
BCNorm, trapezoidal scan, Triton kernel). What is new:

  * Board-only input, side-to-move canonical (black-to-move boards are mirrored and
    colour-swapped), one token per square. No move history: the search owns repetition.
  * Each layer scans the squares in a different order (ranks, files, diagonals,
    anti-diagonals), both directions, so information travels along every line a piece
    moves on within a few layers.
  * A global FiLM per layer from the pooled board (a cheap stand-in for Lc0's smolgen).
  * A SwiGLU MLP after every Mamba block.
  * Heads on square pairs: policy and action-value logits for every (from, to) pair,
    plus 72 under-promotion slots; a 64-bin HL-Gauss state-value head.

Move index space (canonical orientation): from*64 + to for ordinary moves and queen
promotions; 4096 + (from_file*3 + dir)*3 + piece for under-promotions, dir = to_file -
from_file + 1, piece 0/1/2 = n/b/r. NUM_MOVES = 4168.

Evaluator v2 options, all off by default so v1 checkpoints load as they are. Each new branch
starts as the identity or as a copy of the v1 output, so a v1 checkpoint can be warm-started
into any combination (train.py --warm):
  tactics       per-square attack/defence/pin/hanging features (gm/tactics.py), computed on
                the GPU from the pieces, added through zero-initialised projections
  smolgen_every a smolgen-style global square-mixing branch (no attention: a 64x64 mixing
                matrix generated from the whole board, Lc0's smolgen) on every k-th layer;
                output projection zero-initialised
  q_bins        the action-value head as HL-Gauss bins per move instead of one logit; the
                bins start as a narrow Gaussian around the v1 head's win probability
  mlh           a moves-left head (HL-Gauss over log plies), trained on Lc0 and tablebase rows

Scan topology (default "seq" = the network above, same code path). A scan order is a
concatenation of rays, and in "seq" the state flows from the end of one rank into the start of
the next. The other modes cut each layout into its rays and scan every ray as its own sequence,
so the state starts at zero at the board's edge (an exact reset); "x" modes split the Mamba
channels into groups that scan different line families in the same layer (VMamba-style
cross-scan). Same parameters in every mode.
  rays     each layer scans its order's rays (rank / file / diagonal / anti-diagonal cycle)
  half     half the channels scan the order as one sequence, half its rays
  xseq     every layer: 4 channel groups, the 4 orders as whole sequences (no reset)
  xrays    every layer: 4 channel groups, the rays of the 4 line families
  xknight  every layer: 8 channel groups, the 4 line families + the 4 knight-vector chains

Global tokens (n_global = 0 = the network above, same code path).
n_global = 1 or 2 learned tokens join the 64 squares in the residual stream; every layer's scan
runs [g0, squares in the layer's order, g1]. The reverse scan ends at g0, so g0's output has read
the whole board; the next layer's forward scan starts from g0, so that summary is the state every
square of the next scan starts from (g1 the same for the other direction). A selective scan's
state is the only channel between distant squares; this hands each layer's scans a whole-board
initial state one layer later, at two tokens' cost. The heads read the 64 squares as before.
"""
import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# appended, not prepended: engine/ has its own model.py and train.py that must not shadow ours
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
from mamba import MambaConfig, Mamba3Block, RMSNorm  # noqa: E402
import mamba as _MB  # noqa: E402  (INFER_SCAN is read at call time: the ray inference path)

NUM_MOVES = 4096 + 72
VALUE_BINS = 64


def scan_orders():
    sq = [(s % 8, s // 8) for s in range(64)]          # (file, rank)
    rank_major = list(range(64))
    file_major = sorted(range(64), key=lambda s: (sq[s][0], sq[s][1]))
    diag = sorted(range(64), key=lambda s: (sq[s][0] - sq[s][1], sq[s][1]))
    anti = sorted(range(64), key=lambda s: (sq[s][0] + sq[s][1], sq[s][1]))
    return [rank_major, file_major, diag, anti]


LINE_FAMILIES = ("rank", "file", "diag", "anti")          # scan_orders() concatenates these
KNIGHT_FAMILIES = ("n+1+2", "n+2+1", "n-1+2", "n-2+1")
SCAN_MODES = ("seq", "rays", "half", "xseq", "xrays", "xknight")


def ray_families():
    """The board's line families as rays (square lists; every square on exactly one ray of each
    family): ranks, files, diagonals (file - rank constant), anti-diagonals (file + rank
    constant), each ray in scan_orders() order, and the chains of the four knight vectors
    (df, dr) = (1,2), (2,1), (-1,2), (-2,1) (a bidirectional scan covers the opposite vectors)."""
    fam = {"rank": [[8 * r + f for f in range(8)] for r in range(8)],
           "file": [[8 * r + f for r in range(8)] for f in range(8)],
           "diag": [[9 * r + d for r in range(8) if 0 <= r + d < 8] for d in range(-7, 8)],
           "anti": [[8 * r + s - r for r in range(8) if 0 <= s - r < 8] for s in range(15)]}
    for df, dr in ((1, 2), (2, 1), (-1, 2), (-2, 1)):
        rays = []
        for s in range(64):
            f, r = s % 8, s // 8
            if 0 <= f - df < 8 and 0 <= r - dr < 8:
                continue                                     # not the start of a chain
            ray = []
            while 0 <= f < 8 and 0 <= r < 8:
                ray.append(8 * r + f)
                f, r = f + df, r + dr
            rays.append(ray)
        fam[f"n{df:+d}{dr:+d}"] = rays
    return fam


def ray_layout(rays):
    """Rays -> (idx (S*Lr,) gather index into the 64 squares + one zero pad row at 64, S, Lr,
    where (64,) each square's position in the flattened layout)."""
    Lr = max(len(r) for r in rays)
    lay = torch.full((len(rays), Lr), 64, dtype=torch.long)
    for i, r in enumerate(rays):
        lay[i, :len(r)] = torch.tensor(r)
    flat = lay.reshape(-1)
    real = flat < 64
    assert sorted(flat[real].tolist()) == list(range(64)), "a layout must cover each square once"
    where = torch.empty(64, dtype=torch.long)
    where[flat[real]] = torch.nonzero(real).squeeze(1)
    return flat, len(rays), Lr, where


def ray_tables(layouts):
    """[(idx, S, Lr)] per channel group (ray_layout) -> (tbl (G, R, LMAX) int32, lens (G, R) int32) for
    triton_scan_rays_infer: group j's ray r is tbl[j, r, :lens[j, r]] (ray_layout pads each ray at its
    end with 64); slots past a group's S rays have length 0."""
    R = max(S for _, S, _ in layouts)
    LMAX = max(Lr for _, _, Lr in layouts)
    tbl = torch.zeros(len(layouts), R, LMAX, dtype=torch.int32)
    lens = torch.zeros(len(layouts), R, dtype=torch.int32)
    for j, (idx, S, Lr) in enumerate(layouts):
        lay = idx.view(S, Lr)
        n = (lay < 64).sum(1)
        assert all(bool((lay[r, :n[r]] < 64).all()) for r in range(S)), "pads must sit at the end of a ray"
        tbl[j, :S, :Lr] = torch.where(lay < 64, lay, torch.zeros_like(lay)).to(torch.int32)
        lens[j, :S] = n.to(torch.int32)
    return tbl, lens


def scan_groups(mode, i, n_orders, d_inner):
    """Layer i's channel groups for scan mode `mode`: [(c0, c1, rays)], or None for "seq"."""
    if mode == "seq":
        return None
    assert mode in SCAN_MODES, mode
    fam, orders = ray_families(), scan_orders()
    k = i % n_orders
    spec = {"rays": [fam[LINE_FAMILIES[k]]],
            "half": [[orders[k]], fam[LINE_FAMILIES[k]]],
            "xseq": [[o] for o in orders],
            "xrays": [fam[n] for n in LINE_FAMILIES],
            "xknight": [fam[n] for n in LINE_FAMILIES + KNIGHT_FAMILIES]}[mode]
    w = d_inner // len(spec)
    assert w * len(spec) == d_inner, (mode, d_inner)
    return [(j * w, (j + 1) * w, rays) for j, rays in enumerate(spec)]


PERM_KINDS = ("kown", "kopp", "plist")


def king_spiral():
    """(64, 64) long; row k = the 64 squares by Chebyshev distance from square k (k itself first), within a
    ring by angle around k (counter-clockwise from the +file direction), then by square."""
    T = torch.empty(64, 64, dtype=torch.long)
    for k in range(64):
        kf, kr = k % 8, k // 8
        T[k] = torch.tensor(sorted(range(64), key=lambda s: (max(abs(s % 8 - kf), abs(s // 8 - kr)),
                                                            math.atan2(s // 8 - kr, s % 8 - kf) % (2 * math.pi), s)))
    return T


def perm_orders(kinds, pieces, spiral):
    """{kind: (order, inverse)}, each (B, 64) long, from canonical pieces (1-6 the side to move's PNBRQK,
    7-12 the opponent's). kown / kopp: king_spiral rows of the side to move's / the opponent's king (square 0 when
    there is none, e.g. the empty board of a graph capture). plist: the empty squares by square, then the pieces by
    value P < N < B < R < Q < K, the side to move's before the opponent's at equal value, then by square: forwards
    the scan reads kings and queens last, backwards first."""
    out = {}
    sq = torch.arange(64, device=pieces.device)
    for k in dict.fromkeys(kinds):
        if k in ("kown", "kopp"):
            ksq = (pieces == (6 if k == "kown" else 12)).to(torch.int32).argmax(1)
            p = spiral[ksq]
        else:
            assert k == "plist", k
            occ = (pieces != 0).long()
            key = occ * 4096 + torch.where(pieces > 6, pieces - 6, pieces) * 256 + (pieces > 6).long() * 64 + sq
            p = key.argsort(1)
        out[k] = (p, p.argsort(1))
    return out


def _pg_scans(scan, delta, xb, Bc, Cc, A_real, A_imag, track, rt, pg, groups):
    """Per-sample scan orders (perm_groups) on the Triton ray paths: scan(delta, u, Bc, Cc, Ar, Ai, tk, tbl, lens)
    -> (2, B, 64, W) is triton_scan_rays_infer / _train with the rest bound. The fixed groups run in one call on their
    channel slice; each per-sample group (the tail) runs on its channels and B, C gathered into the sample's order, as
    one ray of 64 (the identity table pg[1], pg[2]), and is scattered back to the square positions -> (2, B, 64, D)."""
    perms, t1, l1 = pg
    first = min(perms)
    sl = lambda t, a, b: None if t is None else t[a:b]
    parts = []
    if first > 0:
        cf = groups[first][0]
        parts.append(scan(delta[..., :cf], xb[..., :cf], Bc, Cc, sl(A_real, 0, cf), sl(A_imag, 0, cf),
                          sl(track, 0, cf), rt[0][:first], rt[1][:first]))
    for j in sorted(perms):
        c0, c1 = groups[j][0], groups[j][1]
        p, inv = perms[j]

        def gt(t):
            return t.gather(1, p.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
        y = scan(gt(delta[..., c0:c1]), gt(xb[..., c0:c1]), gt(Bc), gt(Cc), sl(A_real, c0, c1), sl(A_imag, c0, c1),
                 sl(track, c0, c1), t1, l1)
        parts.append(y.gather(2, inv.unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, c1 - c0)))
    return torch.cat(parts, -1) if len(parts) > 1 else parts[0]


def _scan1(blk, u, delta, Bc, Cc, Ar, Ai, tk, keep=None):
    """One direction of Mamba3Block's trapezoidal scan on a channel slice (u, delta (B,L,C);
    Bc, Cc (B,L,N) MIMO-contracted), without the u*D skip: the fused Triton kernel on CUDA as in
    the block, else the block's reference recurrence over the whole (short) sequence. keep ((B,L,C) multipliers
    on the gates, for ray_reset) always takes the reference recurrence (the per-group kernel has no reset)."""
    cfg = blk.config
    if cfg.use_triton_scan and u.is_cuda and keep is None:
        from triton_scan import HAS_TRITON, triton_trapezoidal_scan
        if HAS_TRITON:
            return triton_trapezoidal_scan(delta=delta, u=u, B_contracted=Bc, C_contracted=Cc,
                                           A_real=Ar, A_imag=Ai, track=tk,
                                           n_rot=cfg.n_rot_state, n_state=cfg.d_state)
    h = torch.zeros(u.shape[0], u.shape[2], cfg.d_state, device=u.device, dtype=torch.float32)
    if keep is not None:
        return blk._scan_chunk(delta, u, Bc, Cc, h, None, Ar, Ai, tk, keep=keep)[0]
    return blk._scan_chunk(delta, u, Bc, Cc, h, None, Ar, Ai, tk)[0]


# CM_RAY_TRAIN=1 (opt-in): grouped_mamba with grad on CUDA runs every group's two ray scans as one Triton op with an
# analytic backward (triton_scan_rays_train) instead of per-group gathers, scans, flips and scatters; same forward
# bits (it is the ray inference kernel)
RAY_TRAIN = os.environ.get("CM_RAY_TRAIN") == "1"
# CM_RAY_INFER2 (opt-in, the ray inference path with INFER_SCAN set): "1" = triton_scan_rays_infer2 (both directions
# of a ray in one program; the same bits); "f" = that kernel with the block's epilogue fused in, in the compiled
# forward only (it reproduces torch.compile's fused epilogue; eager rounds silu(z) to bf16 and keeps "1"'s path)
RAY_INFER2 = os.environ.get("CM_RAY_INFER2", "")
# CM_RAY_TRAIN2=1 (opt-in): CM_RAY_TRAIN's op with the K1 / K2 kernels (triton_scan_rays_train2: the summed output,
# a backward that keeps each ray's states in registers); groups without per-sample orders, exclusive read or reset
RAY_TRAIN2 = os.environ.get("CM_RAY_TRAIN2") == "1"
# CM_FUSE (opt-in, 2026-10-28; inference only, plain attention layers): fewer elementwise passes per layer, for GPUs
# without torch.compile (Windows has no Triton). 1 = the casts each Linear's autocast would make are folded into the ops
# that write those tensors (the same bits out); 2 = also FiLM as one addcmul and the RMSNorms through F.rms_norm (fused
# kernels; outputs within fp32 rounding); 3 = also the two residual adds folded into the projection GEMMs (cuBLAS adds
# the fp32 residual in its epilogue: x + h W^T with the product never rounded to bf16; CUDA, autocast-dtype weights);
# 4 = level 2 with cmkern.py's fused CUDA kernels (residual + norm2, residual, FiLM, SwiGLU: PTX through the driver API,
# checked against the PyTorch ops at load; level 2 wherever they are off). Read at call time; unset / 0 = as before
FUSE = int(os.environ.get("CM_FUSE", "0") or 0)
_cmkern = None


def kern_ready(dev):
    """CM_FUSE 4: cmkern's kernels loaded and checked on dev (loaded on first use, never inside a CUDA-graph capture)."""
    global _cmkern
    if _cmkern is None:
        try:
            import cmkern as _ck
        except Exception as e:                               # noqa: BLE001 (no cmkern.py: level 2)
            print(f"cmkern: not importable ({type(e).__name__}: {e}); CM_FUSE level 2 instead", file=sys.stderr)
            _cmkern = False
            return False
        _cmkern = _ck
    if _cmkern is False:
        return False
    if (not _cmkern.ready(dev) and dev not in _cmkern.STATUS and dev not in _cmkern._D
            and not torch.cuda.is_current_stream_capturing()):
        _cmkern.load(dev)
    return _cmkern.ready(dev)


def residual_linear(x, a, w):
    """CM_FUSE >= 3: x + F.linear(a, w) (no bias) for an fp32 residual stream x: one addmm with out_dtype fp32 when a and
    w are both the autocast dtype on CUDA, else the plain sum (as forward() computes it)."""
    if (FUSE == 3 and x.is_cuda and x.dtype == torch.float32 and a.dtype == w.dtype
            and a.dtype in (torch.bfloat16, torch.float16)
            and not (a.dtype == torch.float16 and getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False))):
        with torch.autocast(device_type="cuda", enabled=False):
            y = torch.addmm(x.reshape(-1, x.shape[-1]), a.reshape(-1, a.shape[-1]), w.t(), out_dtype=torch.float32)
        return y.view(x.shape)
    return x + F.linear(a, w)


def ray_runs(groups):
    """[(c0, c1, S, Lr)] per channel group -> the same list with consecutive groups of equal ray count S and longest
    ray Lr merged (one triton_scan_rays_infer2 launch each)."""
    runs = []
    for c0, c1, S, Lr in groups:
        if runs and runs[-1][1] == c0 and runs[-1][2:] == (S, Lr):
            runs[-1] = (runs[-1][0], c1, S, Lr)
        else:
            runs.append((c0, c1, S, Lr))
    return runs


def excl_tables(groups, d_inner):
    """excl_scan: (prev, prev_mask, next, next_mask), each (64, d_inner): for channel c of group (c0, c1, rays), the
    square one step back / ahead of square s on s's ray in that group (s itself where there is none, masked to 0)."""
    prv = torch.arange(64).unsqueeze(1).repeat(1, d_inner)
    nxt = prv.clone()
    pm = torch.zeros(64, d_inner)
    nm = torch.zeros(64, d_inner)
    for c0, c1, rays in groups:
        for r in rays:
            for k, sq in enumerate(r):
                if k > 0:
                    prv[sq, c0:c1] = r[k - 1]; pm[sq, c0:c1] = 1.0
                if k + 1 < len(r):
                    nxt[sq, c0:c1] = r[k + 1]; nm[sq, c0:c1] = 1.0
    return prv, pm, nxt, nm


def reset_channels(groups, d_inner, frac):
    """ray_reset: rc (d_inner,) float, 1 on the first round(frac x width) channels of every group that scans a line
    family (rank / file / diagonal / anti-diagonal rays: blockers stop sliders there), 0 elsewhere (knight chains,
    whole-board orders, the rest of each line group: x-rays stay readable there)."""
    fam = ray_families()
    lines = [fam[n] for n in LINE_FAMILIES]
    rc = torch.zeros(d_inner)
    for c0, c1, rays in groups:
        if any(rays == f for f in lines):
            rc[c0:c0 + int(round(frac * (c1 - c0)))] = 1.0
    return rc


def excl_read(yf, yb, excl):
    """excl_scan: the forward scans' outputs read one square back along each ray, the reversed scans' one square ahead
    (yf, yb (B, 64, D) at the natural square positions; excl = excl_tables' four (64, D) tensors)."""
    prv, pm, nxt, nm = excl
    Bn = yf.shape[0]
    return (yf.gather(1, prv.unsqueeze(0).expand(Bn, -1, -1)) * pm
            + yb.gather(1, nxt.unsqueeze(0).expand(Bn, -1, -1)) * nm)


def rope_rotate(t, ang):
    """V7 G: t (B, L, N) with its first 2K entries rotated in pairs (2k, 2k + 1) by -ang (B, L, K): R(-a) = [[c, s], [-s, c]].
    Returns fp32."""
    K = ang.shape[-1]
    c, s = torch.cos(ang), torch.sin(ang)
    a, b = t[..., 0:2 * K:2].float(), t[..., 1:2 * K:2].float()
    rot = torch.stack([c * a + s * b, c * b - s * a], -1).flatten(-2)
    return torch.cat([rot, t[..., 2 * K:].float()], -1)


def _grouped_bc(blk, x, xb, z, delta, Bc, Cc, A_real, A_imag, track, groups, rt):
    """V7 G: grouped_mamba with one B/C set per channel group (bc_groups; Bc, Cc (B, L, G, N)) and / or the complex state
    as data-dependent RoPE (rope_pairs; Bc, Cc then may be the shared (B, L, N)). A complex diagonal SSM equals a real one
    whose B and C are rotated by the running angle phi_t (Mamba-3); exact when both states of a pair decay alike, so A is
    averaged within the rotated pairs. phi = the rotation step softplus(rope_proj(x)) accumulated along each of the group's
    rays (ray_layout order, pads add 0), times rope_omega: rays of different families accumulate different angles, hence
    one rotated B / C per group. The reversed scan reads the same rotated B / C: a valid reverse recurrence whose step
    rotation is the forward one's, negated (v7/test_v7g.py checks both against explicit complex recurrences).
    V7 H mimo_mix: Bc, Cc unsummed (..., N, P), P x P scans per group mixed per channel by mimo_s / mimo_c
    (gm/test_v7h.py).
    Each group scans with its own B / C: the fused ray op on a one-group table (on CUDA with any of CM_RAY_TRAIN,
    CM_RAY_TRAIN2, CM_SCAN_INFER: exact, and its forward is the ray inference kernel, so no grad is fine too) or the
    reference."""
    cfg = blk.config
    Bn = x.shape[0]
    K = cfg.rope_pairs
    # V7 H mimo_mix: Bc, Cc arrive unsummed (B, L, [G,] N, P); channel d's output is sum_{p,q} mimo_s[d, p] mimo_c[d, q] x
    # (the scan with B_p read out by C_q), the scan being linear in its input: P x P scans per group
    P = cfg.mimo_p if cfg.mimo_mix else 0
    if K:
        ap = A_real[:, :2 * K].reshape(-1, K, 2).mean(-1, keepdim=True).expand(-1, K, 2).reshape(-1, 2 * K)
        A_real = torch.cat([ap, A_real[:, 2 * K:]], -1)
        zr = blk.rope_proj(xb).float()                           # (B, L, bc_groups)
        # rope_bound B (V7 round 2): the step bounded in (0, B); 0 = v1's unbounded softplus
        step = cfg.rope_bound * torch.sigmoid(zr) if cfg.rope_bound else F.softplus(zr)
    fused = rt is not None and (RAY_TRAIN or RAY_TRAIN2 or bool(_MB.INFER_SCAN)) and cfg.use_triton_scan and x.is_cuda

    def pad(t):
        return torch.cat([t, t.new_zeros(Bn, 1, t.shape[-1])], 1)
    ys = []
    for j, (c0, c1, idx, S, Lr, where) in enumerate(groups):
        gj = j if cfg.bc_groups > 1 else 0
        bc = Bc[:, :, j] if cfg.bc_groups > 1 else Bc
        cc = Cc[:, :, j] if cfg.bc_groups > 1 else Cc
        bcs = [bc[..., i] for i in range(P)] if P else [bc]
        ccs = [cc[..., i] for i in range(P)] if P else [cc]
        if K:
            s = pad(step[..., gj:gj + 1])[:, idx].view(Bn, S, Lr)
            phi = s.cumsum(-1).reshape(Bn, S * Lr)[:, where]         # (B, 64): the running step along j's rays
            ang = phi.unsqueeze(-1) * blk.rope_omega[gj].float()     # (B, 64, K)
            bcs, ccs = [rope_rotate(t, ang) for t in bcs], [rope_rotate(t, ang) for t in ccs]
        Ar, Ai, tk = (None if t is None else t[c0:c1] for t in (A_real, A_imag, track))
        if fused:
            from triton_scan import triton_scan_rays_train
            yg = None
            for pi, bp in enumerate(bcs):
                for qi, cq in enumerate(ccs):
                    y2 = triton_scan_rays_train(delta[..., c0:c1], xb[..., c0:c1], bp, cq, Ar, Ai, tk, cfg.n_rot_state,
                                                cfg.d_state, rt[0][j:j + 1], rt[1][j:j + 1])
                    t = y2[0] + y2[1]
                    if P:
                        t = t * (blk.mimo_s[c0:c1, pi] * blk.mimo_c[c0:c1, qi])
                    yg = t if yg is None else yg + t
            ys.append(yg + xb[..., c0:c1] * blk.D[c0:c1])
            continue

        def g(t):
            return t[:, idx].reshape(Bn * S, Lr, t.shape[-1])
        u, dl = g(pad(xb[..., c0:c1])), g(pad(delta[..., c0:c1]))
        y = None
        for pi, bp in enumerate([g(pad(t)) for t in bcs]):
            for qi, cp in enumerate([g(pad(t)) for t in ccs]):
                t = (_scan1(blk, u, dl, bp, cp, Ar, Ai, tk)
                     + _scan1(blk, u.flip(1), dl.flip(1), bp.flip(1), cp.flip(1), Ar, Ai, tk).flip(1))
                if P:
                    t = t * (blk.mimo_s[c0:c1, pi] * blk.mimo_c[c0:c1, qi])
                y = t if y is None else y + t
        y = y + u * blk.D[c0:c1]
        ys.append(y.reshape(Bn, S * Lr, c1 - c0)[:, where])
    y = torch.cat(ys, -1) if len(ys) > 1 else ys[0]
    return blk.out_proj(y * F.silu(z))


def grouped_mamba(blk, x, groups, rt=None, excl=None, reset=None, pg=None):
    """Mamba3Block.forward (bidirectional) over the 64 squares with the scan split into channel
    groups [(c0, c1, idx, S, Lr, where)], each scanning S independent sequences of length Lr
    (ray_layout). Pads gather a zero row, so u = 0 there and they leave the state at zero; a
    reversed scan therefore also starts each ray from zero.
    rt = (tbl, lens) (ray_tables): with mamba.INFER_SCAN set, CUDA and no grad, all groups and both
    directions run in one inference kernel (triton_scan_rays_infer, opt-in).
    excl (None = off): excl_tables' tensors; each direction is then read one square back along its ray.
    reset (None = off): (occ (B, 64) 1 on occupied squares, rc (D,) reset_channels); a reset channel's gate
    is 0 on occupied squares in both directions.
    pg (None = off): ({group index: (order, inverse) (B, 64)}, identity table, its lengths): those groups
    (the tail) scan their channels in each sample's own square order (_pg_scans; the reference path below the same)."""
    cfg = blk.config
    Bn = x.shape[0]
    assert pg is None or (excl is None and reset is None), "per-sample groups take no exclusive read / reset"
    xb, z = blk.in_proj(x).chunk(2, dim=-1)
    xb = F.silu(xb)
    delta, Bm, Cm = blk._ssm_proj(xb)
    Bc, Cc = Bm.sum(-1), Cm.sum(-1)
    A_real, A_imag = blk._compute_A()
    track = blk._track_gate() if cfg.n_track_state > 0 else None
    if cfg.bc_groups > 1 or cfg.rope_pairs or cfg.mimo_mix:
        return _grouped_bc(blk, x, xb, z, delta, Bm if cfg.mimo_mix else Bc, Cm if cfg.mimo_mix else Cc, A_real, A_imag,
                           track, groups, rt)
    if (rt is not None and _MB.INFER_SCAN and cfg.use_triton_scan and x.is_cuda
            and not torch.is_grad_enabled()):
        from triton_scan import triton_scan_rays_infer
        rot = blk._rot_live(A_imag) if _MB.INFER_SCAN == "norot" else True
        if pg is not None:
            ys = _pg_scans(lambda dl, u, bc, cc, ar, ai, tk, tb, ln: triton_scan_rays_infer(
                dl, u, bc, cc, ar, ai, tk, cfg.n_rot_state, cfg.d_state, tb, ln, fast=_MB.INFER_SCAN == "fast",
                rot=rot), delta, xb, Bc, Cc, A_real, A_imag, track, rt, pg, groups)
            return blk.out_proj((ys[0] + ys[1] + xb * blk.D) * F.silu(z))
        if RAY_INFER2 and excl is None and reset is None:
            from triton_scan import triton_scan_rays_infer2
            runs = ray_runs([(g[0], g[1], g[3], g[4]) for g in groups])
            args = (delta, xb, Bc, Cc, A_real, A_imag, track, cfg.n_rot_state, cfg.d_state, rt[0], rt[1], runs)
            if RAY_INFER2 == "f" and torch.compiler.is_compiling():
                return blk.out_proj(triton_scan_rays_infer2(*args, fast=_MB.INFER_SCAN == "fast", rot=rot,
                                                            z=z, Dp=blk.D))
            ys = triton_scan_rays_infer2(*args, fast=_MB.INFER_SCAN == "fast", rot=rot)
            return blk.out_proj((ys + xb * blk.D) * F.silu(z))
        ys = triton_scan_rays_infer(delta, xb, Bc, Cc, A_real, A_imag, track, cfg.n_rot_state, cfg.d_state,
                                    rt[0], rt[1], fast=_MB.INFER_SCAN == "fast", rot=rot,
                                    **({"keep": reset} if reset is not None else {}))
        if excl is not None:
            return blk.out_proj((excl_read(ys[0], ys[1], excl) + xb * blk.D) * F.silu(z))
        y = ys[0] + ys[1] + xb * blk.D
        return blk.out_proj(y * F.silu(z))
    if (rt is not None and RAY_TRAIN2 and cfg.use_triton_scan and x.is_cuda and pg is None and excl is None
            and reset is None):
        from triton_scan import triton_scan_rays_train2
        ys = triton_scan_rays_train2(delta, xb, Bc, Cc, A_real, A_imag, track, cfg.n_rot_state, cfg.d_state,
                                     rt[0], rt[1], ray_runs([(g[0], g[1], g[3], g[4]) for g in groups]))
        return blk.out_proj((ys + xb * blk.D) * F.silu(z))
    if rt is not None and RAY_TRAIN and cfg.use_triton_scan and x.is_cuda:
        from triton_scan import triton_scan_rays_train
        if pg is not None:
            ys = _pg_scans(lambda dl, u, bc, cc, ar, ai, tk, tb, ln: triton_scan_rays_train(
                dl, u, bc, cc, ar, ai, tk, cfg.n_rot_state, cfg.d_state, tb, ln),
                delta, xb, Bc, Cc, A_real, A_imag, track, rt, pg, groups)
            return blk.out_proj((ys[0] + ys[1] + xb * blk.D) * F.silu(z))
        ys = triton_scan_rays_train(delta, xb, Bc, Cc, A_real, A_imag, track, cfg.n_rot_state, cfg.d_state,
                                    rt[0], rt[1], **({"keep": reset} if reset is not None else {}))
        if excl is not None:
            return blk.out_proj((excl_read(ys[0], ys[1], excl) + xb * blk.D) * F.silu(z))
        y = ys[0] + ys[1] + xb * blk.D
        return blk.out_proj(y * F.silu(z))

    def pad(t):
        return torch.cat([t, t.new_zeros(Bn, 1, t.shape[-1])], 1)
    Bc, Cc = pad(Bc), pad(Cc)
    ys = []
    yfs, ybs = [], []
    kfull = None if reset is None else pad(1.0 - reset[0].float().unsqueeze(-1) * reset[1].float())
    for jg, (c0, c1, idx, S, Lr, where) in enumerate(groups):
        if pg is not None and jg in pg[0]:          # a per-sample group: one ray of 64 in the sample's order
            p, inv = pg[0][jg]

            def gp(t):
                return t.gather(1, p.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
            u, dl, bc, cc = gp(xb[..., c0:c1]), gp(delta[..., c0:c1]), gp(Bc[:, :64]), gp(Cc[:, :64])
            Ar, Ai, tk = (None if t is None else t[c0:c1] for t in (A_real, A_imag, track))
            y = (_scan1(blk, u, dl, bc, cc, Ar, Ai, tk)
                 + _scan1(blk, u.flip(1), dl.flip(1), bc.flip(1), cc.flip(1), Ar, Ai, tk).flip(1)
                 + u * blk.D[c0:c1])
            ys.append(y.gather(1, inv.unsqueeze(-1).expand(-1, -1, c1 - c0)))
            continue

        def g(t):
            return t[:, idx].reshape(Bn * S, Lr, t.shape[-1])
        u, dl, bc, cc = g(pad(xb[..., c0:c1])), g(pad(delta[..., c0:c1])), g(Bc), g(Cc)
        Ar, Ai, tk = (None if t is None else t[c0:c1] for t in (A_real, A_imag, track))
        if excl is not None or reset is not None:   # both directions apart, at the square positions
            kp = None if kfull is None else g(kfull[..., c0:c1])
            yf = _scan1(blk, u, dl, bc, cc, Ar, Ai, tk, keep=kp)
            yb = _scan1(blk, u.flip(1), dl.flip(1), bc.flip(1), cc.flip(1), Ar, Ai, tk,
                        keep=None if kp is None else kp.flip(1)).flip(1)
            yfs.append(yf.reshape(Bn, S * Lr, c1 - c0)[:, where])
            ybs.append(yb.reshape(Bn, S * Lr, c1 - c0)[:, where])
            continue
        y = (_scan1(blk, u, dl, bc, cc, Ar, Ai, tk)
             + _scan1(blk, u.flip(1), dl.flip(1), bc.flip(1), cc.flip(1), Ar, Ai, tk).flip(1)
             + u * blk.D[c0:c1])
        ys.append(y.reshape(Bn, S * Lr, c1 - c0)[:, where])
    if excl is not None or reset is not None:
        yf, yb = torch.cat(yfs, -1), torch.cat(ybs, -1)
        y = (excl_read(yf, yb, excl) if excl is not None else yf + yb) + xb * blk.D
        return blk.out_proj(y * F.silu(z))
    y = torch.cat(ys, -1) if len(ys) > 1 else ys[0]
    return blk.out_proj(y * F.silu(z))


@dataclass
class GMConfig:
    d_model: int = 768
    n_layer: int = 16
    d_state: int = 32
    expand: int = 2
    mimo_p: int = 4
    mlp_mult: float = 2.75
    d_head: int = 128            # width of the square-pair policy / Q heads
    n_orders: int = 4            # scan orders cycled over layers (1 = rank-major only, ablation)
    use_triton_scan: bool = False
    grad_checkpoint: bool = False
    # evaluator v2 (module docstring); defaults = v1
    tactics: bool = False
    smolgen_every: int = 0
    q_bins: int = 0
    mlh: bool = False
    scan_mode: str = "seq"       # scan topology (module docstring); "seq" = v1
    n_global: int = 0            # global tokens at the ends of every scan (module docstring); 0 = v1
    phase_init: float = 0.0      # rotation phases ~ U(-p, p) (engine/mamba.py A_phase note); 0 = v1
    conv2d: int = 0              # depthwise KxK board conv on each mixer input (GMLayer); 0 = v1
    bc_bias: bool = False        # Mamba-3's learnable B/C bias after BCNorm (engine/mamba.py); False = v1
    excl_scan: bool = False      # exclusive line-of-sight read in the ray scan modes (grouped_mamba); False = v1
    ray_reset: float = 0.0       # share of each line-family group's channels whose scan state resets at
                                 # occupied squares (ray casting; knight chains never); 0 = v1
    perm_groups: str = ""        # comma list of PERM_KINDS (kown, kopp, plist) replacing the last scan
                                 # groups of the ray scan mode (xknight: the knight chains) by per-sample orders; "" = v1
    attn_layers: str = ""        # layers whose mixer is self-attention over the 64 squares with a smolgen logit
                                 # bias instead of the Mamba scan (AttnMixer): "every:K" (layers i % K == K - 1), "all",
                                 # or a comma list of layer indices; "" = v1
    attn_heads: int = 0          # attention heads (0 = d_model // 32, i.e. d_head 32 as in BT3 / BT4)
    ssd_layers: str = ""         # Ray-SSD: layers whose mixer is the ray scan in its dual (masked-matrix)
                                 # form with one decay per head (SSDMixer); attn_layers' syntax; needs a ray scan mode; "" = v1
    ssd_hp: int = 1              # SSD heads per line family (heads = families x ssd_hp)
    ssd_los: float = 0.0         # share of each sliding family's SSD heads that read only along their line of
                                 # sight; 0 = v1
    ssd_bc: int = 1              # SSD B / C groups: 1 = one pair shared by all heads (as the Mamba block), or one
                                 # per family
    ssd_ng: int = 1              # SSD decay groups on the state axis (A (heads, ng)); 1 = one decay per head
    ssd_ci: int = 0              # SSD per-channel input step, rank of its dt projection; 0 = the head's dt
    aux_heads: str = ""          # comma list of qst (short-term value bins) / opp (opponent-reply policy),
                                 # trained on Lc0 V7 rows, in extras=True outputs only; "" = v1
    act_scan: int = 0            # V7 B6: width of the action-scan Q correction (ActScan) over the legal-move
                                 # list, in extras=True outputs only (no inference path); 0 = v1
    act_layers: int = 2          # ActScan layers
    act_mix: int = 1             # ActScan's mixer: 1 = a bidirectional Mamba over the move list, 0 = none
                                 # (the same tokens and MLPs per move: the control without the scan)
    bc_groups: int = 1           # V7 G: B/C sets per Mamba block: 1 = one shared by every channel, or one per
                                 # ray-scan channel group (xknight: per family); ray scan modes only; 1 = v1
    rope_pairs: int = 0          # V7 G: Mamba-3's complex state as data-dependent RoPE on B/C, on this many pairs
                                 # of decay states (_grouped_bc); ray scan modes only; 0 = v1
    rope_bound: float = 0.0      # V7 round 2: > 1 = the rope step is rope_bound x sigmoid(rope_proj(x)), bounded
                                 # in (0, rope_bound), step 1 at init; 0 = v1's unbounded softplus
    n_track: int = 0             # V7 G: negative-eigenvalue tracking states per Mamba block (engine/mamba.py
                                 # n_track_state: the last n_track of d_state); 0 = v1
    mimo_mix: bool = False       # V7 H: true MIMO, each channel mixes the mimo_p B / C vectors with its own weights
                                 # (engine/mamba.py mimo_s / mimo_c, init 1 = v1's sum); ray scan modes only; False = v1
    par_layers: str = ""         # V7 hybrid HP: attention layers (attn_layers' syntax) that also run a narrow bidirectional
                                 # ray-scan Mamba block in parallel, its output summed with attention's; ray scan mode; "" = v1
    par_width: int = 128         # HP: that block's inner width (d_inner; the layer's scan groups at this width)
    los_bias: bool = False       # V7 hybrid HB: line-of-sight templates (los_templates) weighted per head and added to every
                                 # attention layer's logits, weights zero-init; False = v1
    spatial_value: bool = False  # V11: BT4-style per-square 64x32->256 spatial value/wdl/qst/err & 64x16->128 mlh heads
    no_film: bool = False        # V11: omit per-layer FiLM (frees ~31M params/latency on all-attention Smolgen nets)
    nla: bool = False            # V11: CeresNets Non-Linear Attention (SiLU on Q, K, V before SDPA)
    hist_k: int = 0              # V11: >1 = include past hist_k-1 canonical board plies + repetition count embedding
    hist_mamba: int = 0          # V11: >0 = temporal selective SSM width over the hist_k plies per square
    soft_pol: bool = False       # V11: auxiliary soft-policy PairHead (extras=True only; zero inference cost)
    qk_norm: bool = False        # V11B: per-head RMSNorm on Q and K before SDPA (stabilizes scale & Muon)
    nla_mish: bool = False       # V11B: use Mish instead of SiLU for NLA (exact CeresNets activation)
    loop_core: str = ""          # V11B: "S,C,R,T" Depth-Recurrent Thinking Core (S stem + C core looped R times + T tail)
    moe_experts: int = 0         # V11B: >0 = per-board Square-Choice Sparse MoE FFN with E experts (static CUDA-graph shapes)
    moe_topk: int = 2            # V11B: active experts per square on average (capacity C = 64 * moe_topk // moe_experts)
    moe_shared: float = 0.5      # V11B: always-on DeepSeek-style shared SwiGLU expert width multiplier (0 = none)


ML_BINS = 32
ML_MAX = 512.0                   # plies; the moves-left bins cover log1p(plies) / log1p(ML_MAX)


class SwiGLU(nn.Module):
    def __init__(self, d, mult):
        super().__init__()
        h = int(d * mult)
        self.w12 = nn.Linear(d, 2 * h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class SquareChoiceMoE(nn.Module):
    """V11B: Per-board Square-Choice Sparse MoE FFN (shared SwiGLU expert + E routed SwiGLU experts).
    Each expert selects its top C = 64 * topk // E squares independently per board -> 100% static shapes
    for torch.compile and CUDA graphs, zero cross-batch coupling, automatic balanced load."""

    def __init__(self, d, mult, n_experts, topk=2, shared_mult=0.5):
        super().__init__()
        assert (64 * topk) % n_experts == 0, (n_experts, topk)
        self.E = n_experts
        self.C = (64 * topk) // n_experts
        self.router = nn.Linear(d, n_experts, bias=False)
        self.shared = SwiGLU(d, shared_mult) if shared_mult > 0 else None
        self.experts = nn.ModuleList(SwiGLU(d, mult) for _ in range(n_experts))

    def forward(self, x):
        B, L, D = x.shape
        gates = F.softmax(self.router(x).float(), dim=-1)                    # (B, L, E)
        y = self.shared(x) if self.shared is not None else torch.zeros_like(x)
        for e, exp in enumerate(self.experts):
            val, idx = gates[:, :, e].topk(self.C, dim=1, sorted=False)      # (B, C)
            ex_idx = idx.unsqueeze(-1).expand(-1, -1, D)
            ye = exp(x.gather(1, ex_idx)) * val.unsqueeze(-1).to(y.dtype)
            y = y.scatter_add(1, ex_idx, ye.to(y.dtype))
        return y


class Smolgen(nn.Module):
    """Global square mixing without attention (after Lc0's smolgen): the whole board is
    compressed to one vector, which generates a 64x64 row-stochastic mixing matrix M; the
    branch returns W_o (M @ W_v h). The last generator layer (`gen`, 256 -> 4096) is shared by
    every layer that has the branch, as in Lc0, and passed in. W_o starts at zero, so a
    warm-started network is unchanged at step 0. ~16M MACs per position per layer (the
    layer itself is ~450M)."""

    def __init__(self, d, d_c=32, d_g=256, d_v=128):
        super().__init__()
        self.compress = nn.Linear(d, d_c, bias=False)
        self.g1 = nn.Linear(64 * d_c, d_g)
        self.n1 = nn.LayerNorm(d_g)
        self.g2 = nn.Linear(d_g, d_g)
        self.n2 = nn.LayerNorm(d_g)
        self.bias = nn.Parameter(torch.zeros(64, 64))     # static part: knight/king patterns
        self.v = nn.Linear(d, d_v, bias=False)
        self.o = nn.Linear(d_v, d, bias=False)
        self.o._zero_init = True

    def forward(self, h, gen):
        B = h.shape[0]
        g = self.n1(F.silu(self.g1(self.compress(h).reshape(B, -1))))
        g = self.n2(F.silu(self.g2(g)))
        m = (gen(g).reshape(B, 64, 64).float() + self.bias).softmax(-1).to(h.dtype)
        return self.o(torch.bmm(m, self.v(h)))


def attn_layer_set(spec, n_layer):
    """GMConfig.attn_layers / ssd_layers -> the set of layer indices."""
    if not spec:
        return set()
    if spec == "all":
        return set(range(n_layer))
    if spec.startswith("every:"):
        k = int(spec[6:])
        return {i for i in range(n_layer) if i % k == k - 1}
    out = {int(x) for x in spec.split(",")}
    assert all(0 <= i < n_layer for i in out), spec
    return out


LOS_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))   # (file, rank) steps
LOS_K = 2 * len(LOS_DIRS)


def los_table():
    """(64, 8, 7) long: for square i and sliding direction d (LOS_DIRS), the squares from i along d in order, 64 past
    the board's edge."""
    t = torch.full((64, len(LOS_DIRS), 7), 64, dtype=torch.long)
    for s in range(64):
        for k, (df, dr) in enumerate(LOS_DIRS):
            f, r, n = s % 8 + df, s // 8 + dr, 0
            while 0 <= f < 8 and 0 <= r < 8:
                t[s, k, n] = 8 * r + f
                f, r, n = f + df, r + dr, n + 1
    return t


def los_onehot(tbl):
    """(16, 64, 7, 64) float: [d, i, k, j] (and again at d + 8) = 1 when j is the k-th square from i along direction d."""
    e = F.one_hot(tbl, 65)[..., :64].permute(1, 0, 2, 3).float()
    return torch.cat([e, e], 0)


def los_templates(pieces, tbl, E):
    """HB: (B, 16, 64, 64) board templates from pieces (B, 64), tbl = los_table(), E = los_onehot(tbl). Channel d < 8:
    vis_d[i, j] = 1 when j lies along LOS_DIRS[d] from i with every square strictly between empty; channel 8 + d: hit_d =
    vis_d on an occupied j (the first piece met along d). Off-board slots count as occupied and map to no square."""
    occ = (pieces != 0).float()
    o = torch.cat([occ, torch.ones_like(occ[:, :1])], 1)[:, tbl].permute(0, 2, 1, 3)       # (B, 8, 64, 7)
    empty = torch.cumprod(1.0 - o, -1)                                                     # slots 0..k all empty
    vis = torch.cat([torch.ones_like(empty[..., :1]), empty[..., :-1]], -1)                # slots 0..k-1 all empty
    return torch.einsum("bcik,cikj->bcij", torch.cat([vis, vis * o], 1), E)


class AttnMixer(nn.Module):
    """Multi-head self-attention over the 64 squares (canonical a1..h8 order, as the residual stream
    keeps them) with Lc0's smolgen attention-logit bias (lczero-training tfprocess.py smolgen_weights; Chessformer's
    GAB is the same module): per head a 64x64 bias generated from the whole board, per-square compression to d_c ->
    flatten -> d_g (swish, LayerNorm) -> heads x d_g (swish, LayerNorm), then one projection d_g -> 4096 shared by
    every attention layer of the net (MambaGM.agen, passed in), plus a static learned 64x64 bias per head. Replaces its
    layer's Mamba mixer; the layer's FiLM, norms and MLP stay. QKV biases kept (BT1-BT4 keep them)."""

    def __init__(self, d, heads, d_c=32, d_g=256, los=False, nla=False, qk_norm=False, nla_mish=False):
        super().__init__()
        assert d % heads == 0, (d, heads)
        self.h, self.dh, self.d_g = heads, d // heads, d_g
        self.nla = bool(nla)
        self.nla_mish = bool(nla_mish)
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.compress = nn.Linear(d, d_c, bias=False)
        self.g1 = nn.Linear(64 * d_c, d_g)
        self.n1 = nn.LayerNorm(d_g)
        self.g2 = nn.Linear(d_g, heads * d_g)
        self.n2 = nn.LayerNorm(heads * d_g)
        self.static = nn.Parameter(torch.zeros(heads, 64, 64))
        if los:                                              # HB: per-head weights of the 16 line-of-sight templates
            self.los_w = nn.Parameter(torch.zeros(heads, LOS_K))
        self.q_norm = RMSNorm(self.dh) if qk_norm else None
        self.k_norm = RMSNorm(self.dh) if qk_norm else None

    def bias(self, h, gen):
        B = h.shape[0]
        g = self.n1(F.silu(self.g1(self.compress(h).reshape(B, -1))))
        g = self.n2(F.silu(self.g2(g))).reshape(B, self.h, self.d_g)
        return gen(g).reshape(B, self.h, 64, 64) + self.static

    def core(self, h, gen, los=None):
        """The attention output before out_proj, (B, L, D)."""
        B, L, D = h.shape
        q, k, v = self.qkv(h).reshape(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q = self.q_norm(q).to(v.dtype)
            k = self.k_norm(k).to(v.dtype)
        if self.nla:
            act = F.mish if self.nla_mish else F.silu
            q, k, v = act(q), act(k), act(v)
        if los is None and FUSE and not torch.is_grad_enabled():
            # CM_FUSE: gen + static summed in fp32 as bias() does, written once in q's dtype (the same bits)
            g = self.n1(F.silu(self.g1(self.compress(h).reshape(B, -1))))
            gl = gen(self.n2(F.silu(self.g2(g))).reshape(B, self.h, self.d_g)).reshape(B, self.h, 64, 64)
            mask = _cmkern.bias(gl, self.static) if FUSE >= 4 and gl.is_cuda and q.dtype == gl.dtype and kern_ready(gl.device) else None
            if mask is None:
                mask = torch.add(gl, self.static, out=torch.empty(gl.shape, dtype=q.dtype, device=gl.device))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        elif los is None:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias(h, gen).to(q.dtype))
        else:                                                # HB: + the templates, weighted per head
            b = self.bias(h, gen) + torch.einsum("hk,bkij->bhij", self.los_w.to(los.dtype), los)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=b.to(q.dtype))
        return o.transpose(1, 2).reshape(B, L, D)

    def forward(self, h, gen, los=None):
        return self.out_proj(self.core(h, gen, los))


def ssd_family_masks(families):
    """Ray-SSD: per line family, the (64, 64) forward mask (fw[i, j] = 1 when j is on i's ray at or before i in the
    ray's order) and the backward mask (its transpose)."""
    fw = torch.zeros(len(families), 64, 64)
    for g, rays in enumerate(families):
        for ray in rays:
            for a, i in enumerate(ray):
                fw[g, i, ray[:a + 1]] = 1.0
    return fw, fw.transpose(1, 2).contiguous()


def king_step_rays(rays):
    """True for a sliding family (consecutive ray squares a king step apart); False for knight chains."""
    return all(max(abs(a % 8 - b % 8), abs(a // 8 - b // 8)) == 1 for r in rays for a, b in zip(r, r[1:]))


class SSDMixer(nn.Module):
    """Ray-SSD: the ray scan of the ray scan modes (xknight: 8 line families) computed in its dual
    (masked-matrix) form. Each head is a bidirectional selective SSM on the rays of one line family (heads = families x
    hp) with Mamba-2's restriction of one decay per head and token (the Mamba3Block decays per channel and state). On a
    ray, the recurrence h_t = exp(dt_t A) h_{t-1} + dt_t B_t x_t, y_t = C_t . h_t is exactly
        y_i = sum over j on i's ray at or before i of (C_i . B_j) exp(A (cs_i - cs_j)) dt_j x_j,  cs = cumsum(dt) on the ray,
    plus the same with the ray reversed: a (64, 64) mixing matrix per head, so the layer is batched matrix products like
    attention, with no sequential step (rays are at most 8 squares and the state is d_state wide, so the dual form also
    does fewer operations than the scan). B / C are RMS-normed, one pair shared by all heads (bc 1, as the Mamba block)
    or one per family. los: that share of each sliding family's heads (knight chains never) reads only along its line of
    sight: pair (j, i) is kept iff no occupied square lies strictly between them, so a square sees the empty squares
    and the first piece in each direction (the blocker mask the scan form needs reset kernels for). Replaces its layer's
    Mamba block; FiLM, norms and MLP stay. Checked against the recurrence and a brute-force line of sight
    (test_r2.py)."""

    def __init__(self, d, d_inner, families, hp, d_state, los=0.0, bc=1, ng=1, ci=0):
        super().__init__()
        G = len(families)
        H = G * hp
        assert d_inner % H == 0, (d_inner, H)
        assert bc in (1, G), (bc, G)
        assert ng >= 1 and d_state % ng == 0, (d_state, ng)
        self.H, self.P, self.N, self.bc = H, d_inner // H, d_state, bc
        self.ng, self.ci = ng, ci
        self.in_proj = nn.Linear(d, 2 * d_inner, bias=False)
        self.xp = nn.Linear(d_inner, H + 2 * bc * d_state, bias=True)
        self.b_norm, self.c_norm = RMSNorm(d_state), RMSNorm(d_state)
        dt = torch.exp(torch.rand(H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))          # softplus^-1 of dt in [1e-3, 1e-1]
        if ng == 1:
            self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1.0, 16.0)))  # Mamba-2's A init
        else:   # group k's rate ~ U(1 + 15k / ng, 1 + 15(k + 1) / ng): the S4D-real spread 1..16 across the groups
            lo = 1.0 + 15.0 * torch.arange(ng) / ng
            self.A_log = nn.Parameter(torch.log(lo + torch.rand(H, ng) * (15.0 / ng)))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d, bias=False)
        if ci:  # per-channel input step, the Mamba block's x_proj -> dt_proj shape and dt init
            self.ci_down = nn.Linear(d_inner, ci, bias=False)
            self.ci_dt = nn.Linear(ci, d_inner, bias=True)
            with torch.no_grad():
                dc = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
                self.ci_dt.bias.copy_(dc + torch.log(-torch.expm1(-dc)))
        fw, bw = ssd_family_masks(families)
        fam = torch.arange(H) // hp                                             # head -> family
        self.register_buffer("fw", fw[fam], persistent=False)                    # (H, 64, 64)
        self.register_buffer("bw", bw[fam], persistent=False)
        self.register_buffer("bcg", fam if bc > 1 else torch.zeros(H, dtype=torch.long), persistent=False)
        sliding = torch.tensor([king_step_rays(r) for r in families])
        lh = sliding[fam] & (torch.arange(H) % hp < round(los * hp))
        self.los = bool(lh.any())
        self.register_buffer("los_h", lh.float().view(1, H, 1, 1), persistent=False)

    def mix(self, x, occ=None):
        """x (B, 64, d_inner) -> the per-head mixing matrices w (B, H, 64, 64), at least fp32 (row i reads column j)."""
        Bn, L, _ = x.shape
        H, N, nb = self.H, self.N, self.bc
        dt_raw, Bm, Cm = self.xp(x).split([H, nb * N, nb * N], dim=-1)
        wd = torch.promote_types(x.dtype, torch.float32)                         # fp32 under bf16 autocast
        fw, bw, lh = self.fw.to(wd), self.bw.to(wd), self.los_h.to(wd)
        with torch.autocast(device_type=x.device.type, enabled=False):
            Bm = self.b_norm(Bm.to(wd).view(Bn, L, nb, N))
            Cm = self.c_norm(Cm.to(wd).view(Bn, L, nb, N))
            dt = F.softplus(dt_raw.to(wd) + self.dt_bias.to(wd)).transpose(1, 2)   # (B, H, 64)
            cs = torch.einsum("hij,bhj->bhi", fw, dt)                         # cumsum along each ray
            rc = torch.einsum("hij,bhj->bhi", bw, dt)                         # the same, ray reversed
            if self.ng == 1:
                A = -torch.exp(self.A_log.to(wd)).view(1, H, 1, 1)
                S = torch.einsum("bign,bjgn->bgij", Cm, Bm)[:, self.bcg]           # (B, H, 64, 64): C_i . B_j
                lf = torch.exp(A * torch.where(fw > 0, cs[..., :, None] - cs[..., None, :], 0.0)) * fw
                lb = torch.exp(A * torch.where(bw > 0, rc[..., :, None] - rc[..., None, :], 0.0)) * bw
            else:   # one decay per (head, state group); S, lf, lb gain a group axis summed at the end
                k = self.ng
                A = -torch.exp(self.A_log.to(wd)).view(1, H, k, 1, 1)
                S = torch.einsum("bigkn,bjgkn->bgkij", Cm.view(Bn, L, nb, k, N // k),
                                 Bm.view(Bn, L, nb, k, N // k))[:, self.bcg]      # (B, H, k, 64, 64)
                lf = torch.exp(A * torch.where(fw > 0, cs[..., :, None] - cs[..., None, :], 0.0).unsqueeze(2)) * fw[:, None]
                lb = torch.exp(A * torch.where(bw > 0, rc[..., :, None] - rc[..., None, :], 0.0).unsqueeze(2)) * bw[:, None]
            if self.los and occ is not None:
                o = occ.to(wd)
                oc = torch.einsum("hij,bj->bhi", fw, o)                       # occupied squares up to i
                ro = torch.einsum("hij,bj->bhi", bw, o)
                oi = o[:, None, :, None]
                vf = ((oc[..., :, None] - oc[..., None, :] - oi) < 0.5).to(wd)    # none strictly between j and i
                vb = ((ro[..., :, None] - ro[..., None, :] - oi) < 0.5).to(wd)
                if self.ng > 1:
                    lh, vf, vb = lh.unsqueeze(2), vf.unsqueeze(2), vb.unsqueeze(2)
                lf = lf * (1 - lh + lh * vf)
                lb = lb * (1 - lh + lh * vb)
            w = S * (lf + lb) if self.ng == 1 else (S * (lf + lb)).sum(2)
            return w if self.ci else w * dt[:, :, None, :]                     # source j scaled by dt_j (ci: in values)

    def values(self, x):
        """The sources the mixing matrices read: x itself, or (ci) dt_c(j) x_c(j) with the per-channel input step."""
        if not self.ci:
            return x
        return x * F.softplus(self.ci_dt(self.ci_down(x)))

    def forward(self, h, occ=None):
        Bn, L, _ = h.shape
        x, z = self.in_proj(h).chunk(2, dim=-1)
        x = F.silu(x)
        w = self.mix(x, occ)
        xh = self.values(x).view(Bn, L, self.H, self.P).transpose(1, 2)            # (B, H, 64, P)
        y = torch.matmul(w.to(xh.dtype), xh).transpose(1, 2).reshape(Bn, L, -1) + x * self.D
        return self.out_proj(y * F.silu(z))


class GMLayer(nn.Module):
    def __init__(self, cfg: GMConfig, mcfg: MambaConfig, order, smolgen=False, groups=None, attn=False, ssd=False,
                 pcfg=None):
        super().__init__()
        self.ng = cfg.n_global
        self.norm1 = RMSNorm(cfg.d_model)
        if cfg.no_film:
            self.film = None
        else:
            self.film = nn.Linear(cfg.d_model, 2 * cfg.d_model)
            self.film._zero_init = True
        # an attention layer has no Mamba block; its shared smolgen projection is MambaGM.agen, held
        # here in a list (not a submodule, so the state dict keeps one copy)
        self.attn, self._agen, self.ssd = None, None, None
        self.pmamba = None
        if attn:
            assert not cfg.n_global, "attention layers: no global tokens"
            self.attn = AttnMixer(cfg.d_model, cfg.attn_heads or cfg.d_model // 32, los=cfg.los_bias, nla=cfg.nla,
                                  qk_norm=cfg.qk_norm, nla_mish=cfg.nla_mish)
            self.mamba = None
            if pcfg is not None:                             # HP: the parallel narrow ray-scan block
                assert groups is not None, "par_layers need a ray scan mode"
                self.pmamba = Mamba3Block(pcfg)
        elif ssd:                                            # Ray-SSD: the dual form of the ray scan
            assert groups is not None and not cfg.n_global, "SSD layers need a ray scan mode without global tokens"
            self.ssd = SSDMixer(cfg.d_model, mcfg.d_inner, [rays for _, _, rays in groups], cfg.ssd_hp, cfg.d_state,
                                cfg.ssd_los, cfg.ssd_bc, cfg.ssd_ng, cfg.ssd_ci)
            self.mamba = None
        else:
            self.mamba = Mamba3Block(mcfg)
            if mcfg.bc_groups > 1 or mcfg.rope_pairs or mcfg.mimo_mix:
                assert groups is not None and not cfg.n_global, "bc_groups / rope_pairs / mimo_mix: a ray scan mode"
                assert mcfg.bc_groups in (1, len(groups)), "bc_groups: 1 or one per scan channel group"
                assert not (cfg.excl_scan or cfg.ray_reset or cfg.perm_groups), "bc_groups / rope_pairs: plain groups"
                assert not (mcfg.rope_pairs and cfg.phase_init), "rope_pairs: the RoPE is the rotation, A_phase stays 0"
            assert not mcfg.rope_bound or (mcfg.rope_pairs and mcfg.rope_bound > 1), "rope_bound: > 1, with rope_pairs"
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = (SquareChoiceMoE(cfg.d_model, cfg.mlp_mult, cfg.moe_experts, cfg.moe_topk, cfg.moe_shared)
                    if cfg.moe_experts > 0 else SwiGLU(cfg.d_model, cfg.mlp_mult))
        self.smol = Smolgen(cfg.d_model) if smolgen else None
        # depthwise conv over the 8x8 board (canonical rank-major squares), residual,
        # zero-initialised: the layer starts as v1's and the conv's gradient is not zero there
        self.dw = None
        if cfg.conv2d:
            self.dw = nn.Conv2d(cfg.d_model, cfg.d_model, cfg.conv2d, padding=cfg.conv2d // 2,
                                groups=cfg.d_model, bias=False)
            nn.init.zeros_(self.dw.weight)
        perm = torch.tensor(order, dtype=torch.long)
        self.register_buffer("perm", perm, persistent=False)
        self.register_buffer("inv", torch.argsort(perm), persistent=False)
        # scan groups (scan_mode != "seq"): channel bounds and shapes here, layouts as buffers
        self.groups = None
        if groups is not None:
            self.groups = []
            for j, (c0, c1, rays) in enumerate(groups):
                idx, S, Lr, where = ray_layout(rays)
                self.register_buffer(f"g_idx{j}", idx, persistent=False)
                self.register_buffer(f"g_where{j}", where, persistent=False)
                self.groups.append((c0, c1, S, Lr))
            tbl, lens = ray_tables([ray_layout(rays)[:3] for _, _, rays in groups])
            self.register_buffer("ray_tbl", tbl, persistent=False)
            self.register_buffer("ray_len", lens, persistent=False)
        # perm_groups: the per-sample groups (the last ones) and the one-ray identity table they scan with
        self.perm_kinds = {}
        if cfg.perm_groups:
            kinds = cfg.perm_groups.split(",")
            assert groups is not None and not cfg.n_global and len(kinds) < len(groups), "perm_groups: a ray scan mode"
            assert not cfg.excl_scan and not cfg.ray_reset, "perm_groups: no exclusive read / reset"
            assert all(k in PERM_KINDS for k in kinds), kinds
            self.perm_kinds = {len(groups) - len(kinds) + i: k for i, k in enumerate(kinds)}
            self.register_buffer("pg_tbl", torch.arange(64, dtype=torch.int32).view(1, 1, 64), persistent=False)
            self.register_buffer("pg_len", torch.full((1, 1), 64, dtype=torch.int32), persistent=False)
        # excl_scan: the exclusive read's neighbour tables
        self.excl = bool(cfg.excl_scan)
        if self.excl:
            assert groups is not None and not cfg.n_global, "excl_scan needs a ray scan mode without global tokens"
            for k, t in zip(("excl_prev", "excl_pm", "excl_next", "excl_nm"), excl_tables(groups, mcfg.d_inner)):
                self.register_buffer(k, t, persistent=False)
        # ray_reset: the reset channels
        self.reset = cfg.ray_reset > 0
        if self.reset:
            assert groups is not None and not cfg.n_global, "ray_reset needs a ray scan mode without global tokens"
            self.register_buffer("reset_rc", reset_channels(groups, mcfg.d_inner, cfg.ray_reset), persistent=False)

    def _rms(self, norm, x, odt):
        """CM_FUSE: norm(x) (fp32 statistics, as RMSNorm) written in dtype odt."""
        if FUSE >= 2:
            with torch.autocast(device_type=x.device.type, enabled=False):
                y = F.rms_norm(x.float(), (x.shape[-1],), norm.weight.float(), norm.eps)
            return y if odt == y.dtype else y.to(odt)
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + norm.eps)
        w = norm.weight.float()
        return y * w if odt == y.dtype else torch.mul(y, w, out=torch.empty(y.shape, dtype=odt, device=y.device))

    def _forward_fused(self, x, los):
        """CM_FUSE: forward() of a plain attention layer at inference. Level 1 writes the autocast dtype directly where
        forward() writes fp32 that every consumer casts (the modulated stream and norm2's output; the value is computed
        in fp32 and rounded once either way); level 2 adds addcmul / F.rms_norm; level 3 the residual GEMMs; level 4 cmkern's kernels."""
        ac = torch.is_autocast_enabled(x.device.type)
        dt = torch.get_autocast_dtype(x.device.type) if ac else x.dtype
        if FUSE >= 4 and x.is_cuda and dt != x.dtype and kern_ready(x.device):
            return self._forward_kern(x, los, dt)
        if self.film is None:
            h = self._rms(self.norm1, x, dt)
        else:
            h = self._rms(self.norm1, x, x.dtype)
            s, b = self.film(h.mean(1, keepdim=True)).chunk(2, dim=-1)
            if FUSE >= 2:
                h = (torch.addcmul(b, h, 1 + s) if dt == h.dtype
                     else torch.addcmul(b, h, 1 + s, out=torch.empty(h.shape, dtype=dt, device=h.device)))
            else:
                hm = h * (1 + s)
                h = hm + b if dt == hm.dtype else torch.add(hm, b, out=torch.empty(hm.shape, dtype=dt, device=hm.device))
        if FUSE == 3:
            x = residual_linear(x, self.attn.core(h, self._agen[0], los), self.attn.out_proj.weight)
            a, b2 = self.mlp.w12(self._rms(self.norm2, x, dt)).chunk(2, dim=-1)
            return residual_linear(x, F.silu(a) * b2, self.mlp.w3.weight)
        out = self.attn(h, self._agen[0]) if los is None else self.attn(h, self._agen[0], los)
        x = x + out
        return x + self.mlp(self._rms(self.norm2, x, dt))

    def _forward_kern(self, x, los, dt):
        """CM_FUSE 4: level 2's forward with cmkern's kernels (each returns None for a tensor it does not take: that op
        runs as level 2 runs it)."""
        K = _cmkern
        if self.film is None:
            hm = self._rms(self.norm1, x, dt)
        else:
            h = self._rms(self.norm1, x, x.dtype)
            f = self.film(h.mean(1, keepdim=True))
            hm = K.film(h, f)
            if hm is None:
                s, b = f.chunk(2, dim=-1)
                hm = torch.addcmul(b, h, 1 + s, out=torch.empty(h.shape, dtype=dt, device=h.device))
        out = self.attn(hm, self._agen[0]) if los is None else self.attn(hm, self._agen[0], los)
        r = K.addrms(x, out, self.norm2.weight, self.norm2.eps)
        x, h2 = r if r is not None else (x + out, None)
        ab = self.mlp.w12(h2 if h2 is not None else self._rms(self.norm2, x, dt))
        m = K.swiglu(ab)
        if m is None:
            a, b2 = ab.chunk(2, dim=-1)
            m = F.silu(a) * b2
        m = self.mlp.w3(m)
        xo = K.add(x, m)
        return xo if xo is not None else x + m

    def forward(self, x, gen=None, occ=None, perms=None, los=None):
        if (FUSE and self.attn is not None and self.pmamba is None and self.dw is None and self.smol is None
                and not isinstance(self.mlp, SquareChoiceMoE) and not self.ng and not torch.is_grad_enabled()):
            return self._forward_fused(x, los)
        h = self.norm1(x)
        if self.film is not None:
            s, b = self.film(h.mean(1, keepdim=True)).chunk(2, dim=-1)
            h = h * (1 + s) + b
        if self.dw is not None:
            B, _, D = h.shape
            c = self.dw(h[:, :64].transpose(1, 2).reshape(B, D, 8, 8)).reshape(B, D, 64).transpose(1, 2)
            h = torch.cat([h[:, :64] + c, h[:, 64:]], 1) if h.shape[1] > 64 else h + c
        if self.ssd is not None:
            out = self.ssd(h, occ)
        elif self.attn is not None:
            out = self.attn(h, self._agen[0]) if los is None else self.attn(h, self._agen[0], los)
            if self.pmamba is not None:                      # HP: + the parallel ray scan (this layer's groups, par_width)
                out = out + grouped_mamba(self.pmamba, h, [(c0, c1, getattr(self, f"g_idx{j}"), S, Lr,
                                                            getattr(self, f"g_where{j}"))
                                                           for j, (c0, c1, S, Lr) in enumerate(self.groups)],
                                          rt=(self.ray_tbl, self.ray_len))
        elif self.ng:
            # [g0, squares in this layer's order, g1]; the residual stream keeps [squares, g0, g1]
            seq = torch.cat([h[:, 64:65], h[:, :64][:, self.perm], h[:, 65:]], 1)
            o = self.mamba(seq)
            out = torch.cat([o[:, 1:65][:, self.inv], o[:, :1], o[:, 65:]], 1)
        elif self.groups is None:
            out = self.mamba(h[:, self.perm])[:, self.inv]
        else:
            out = grouped_mamba(self.mamba, h, [(c0, c1, getattr(self, f"g_idx{j}"), S, Lr,
                                                 getattr(self, f"g_where{j}"))
                                                for j, (c0, c1, S, Lr) in enumerate(self.groups)],
                                rt=(self.ray_tbl, self.ray_len),
                                excl=(self.excl_prev, self.excl_pm, self.excl_next, self.excl_nm) if self.excl else None,
                                reset=(occ, self.reset_rc) if self.reset else None,
                                pg=(({j: perms[k] for j, k in self.perm_kinds.items()}, self.pg_tbl, self.pg_len)
                                    if self.perm_kinds else None))
        if self.smol is not None:
            out = out + self.smol(h, gen)
        x = x + out
        return x + self.mlp(self.norm2(x))


class PairHead(nn.Module):
    """Logits for every (from, to) square pair plus the 72 under-promotion slots."""

    def __init__(self, d, dh):
        super().__init__()
        self.q = nn.Linear(d, dh)
        self.k = nn.Linear(d, dh)
        self.under = nn.Linear(d, 9)       # 3 directions x 3 pieces, from a 7th-rank pawn
        self.scale = dh ** -0.5

    def forward(self, h):
        B = h.shape[0]
        pair = torch.einsum("bfd,btd->bft", self.q(h), self.k(h)) * self.scale
        under = self.under(h[:, 48:56])    # canonical 7th rank = squares 48..55
        return torch.cat([pair.reshape(B, 4096), under.reshape(B, 72)], dim=1)


class QBinHead(PairHead):
    """Action values as HL-Gauss bins on [0, 1] per move (ChessBench's best value loss).

    Keeps PairHead's q/k/under (so a v1 Q head loads into it) and adds zero-initialised
    corrections: bins(m) = base(sigmoid(v1 logit of m)) + corr(q[from] * k[to]), with base a
    narrow Gaussian (sigma 0.75 bin) around the v1 win probability, with a 1% uniform floor.
    At step 0 the expected value is within 0.005 of the v1 head's (plus ~1 bin of truncation
    next to 0 and 1)."""

    def __init__(self, d, dh, nb):
        super().__init__(d, dh)
        self.nb = nb
        self.corr = nn.Linear(dh, nb)
        self.corr._zero_init = True
        self.under_corr = nn.Linear(d, 9 * nb)
        self.under_corr._zero_init = True
        self.register_buffer("centers", (torch.arange(nb, dtype=torch.float32) + 0.5) / nb, persistent=False)

    def _base(self, s):
        # log(0.99 * Gaussian + 0.01 * uniform): a pure Gaussian makes the cross-entropy against
        # a target a few bins away explode; the 1% floor bounds it by log(100 nb) and moves the
        # expected value by at most 0.005
        p = torch.sigmoid(s.float()).unsqueeze(-1)
        g = (-(self.centers - p) ** 2 / (2 * (0.75 / self.nb) ** 2)).softmax(-1)
        return torch.log(0.99 * g + 0.01 / self.nb)

    def bins(self, h, idx):
        """h (B,64,d), idx (B,L) canonical move indices -> bin logits (B,L,nb) float32."""
        B, L = idx.shape
        qh, kh = self.q(h), self.k(h)
        s = torch.einsum("bfd,btd->bft", qh, kh).reshape(B, 4096) * self.scale
        s = torch.cat([s, self.under(h[:, 48:56]).reshape(B, 72)], 1).gather(1, idx)
        pair = idx.clamp_max(4095)
        r = torch.arange(B, device=idx.device).unsqueeze(1)
        z = qh[r, pair // 64] * kh[r, pair % 64]                                 # (B,L,dh)
        uc = self.under_corr(h[:, 48:56]).reshape(B, 72, self.nb)
        ug = uc[r, (idx - 4096).clamp(0, 71)]
        corr = torch.where((idx >= 4096).unsqueeze(-1), ug, self.corr(z))
        return self._base(s) + corr.float()

    def expect(self, bins):
        return (bins.softmax(-1) * self.centers).sum(-1)

    def forward(self, h):
        """Dense logit(expected win probability) for every move: the v1 interface."""
        B = h.shape[0]
        idx = torch.arange(NUM_MOVES, device=h.device).unsqueeze(0).expand(B, -1)
        e = self.expect(self.bins(h, idx)).clamp(1e-4, 1 - 1e-4)
        return torch.log(e) - torch.log1p(-e)


class ActScan(nn.Module):
    """V7 B6 (opt-in, cfg.act_scan = width D): a correction to the Q head's logit of every listed legal move, from
    a bidirectional Mamba over the position's move list, so each move is valued next to the others (D10 / M-E2).
    One token per move: the from- and to-square states, the move kind (0 = a pair move, 1-9 the under-promotion
    slot) and the readouts' view of it (the Q head's logit, the policy's log-probability over the listed moves;
    both detached). The moves are read in ascending move index (from square, then to square; under-promotions
    last). Pads (q_idx -1, after the moves) enter as zeros and are re-zeroed after every sub-layer, so they leave
    the scan state at zero in both directions. The output layer is zero-initialised: at step 0 the Q logits are
    the Q head's. mix 0 = the same tokens and MLPs without the scan (the per-move control)."""

    def __init__(self, d, D, n_layer, d_state, mix, use_triton_scan):
        super().__init__()
        self.src = nn.Linear(d, D, bias=False)
        self.dst = nn.Linear(d, D, bias=False)
        self.kind = nn.Embedding(10, D)
        self.sc = nn.Linear(3, D)
        mc = MambaConfig(d_model=D, n_layer=n_layer, d_state=d_state, expand=2, mimo_p=1, bidirectional=True,
                         use_triton_scan=use_triton_scan, vocab_size=8)
        self.mix = nn.ModuleList(Mamba3Block(mc) for _ in range(n_layer)) if mix else None
        self.n1 = nn.ModuleList(RMSNorm(D) for _ in range(n_layer)) if mix else None
        self.n2 = nn.ModuleList(RMSNorm(D) for _ in range(n_layer))
        self.mlp = nn.ModuleList(SwiGLU(D, 2.0) for _ in range(n_layer))
        self.norm = RMSNorm(D)
        self.out = nn.Linear(D, 1)
        self.out._zero_init = True

    def forward(self, h, q, pol, q_idx):
        """h (B,64,d) final square states; q, pol (B,NUM_MOVES) dense Q / policy logits; q_idx (B,L) the legal
        moves in ascending move index, -1 after them -> q (float32) with the listed moves corrected."""
        valid = q_idx >= 0
        idx = q_idx.clamp_min(0)
        r = torch.arange(idx.shape[0], device=idx.device).unsqueeze(1)
        under = idx >= 4096
        u = (idx - 4096).clamp_min(0)              # loader.move_index: 4096 + (file * 3 + dir) * 3 + piece
        fr = torch.where(under, 48 + u // 9, idx // 64)
        to = torch.where(under, 55 + u // 9 + (u // 3) % 3, idx % 64)
        kind = torch.where(under, 1 + u % 9, torch.zeros_like(u))
        qf = q.detach().float().gather(1, idx)
        lm = torch.zeros(pol.shape, dtype=torch.bool, device=pol.device).scatter(1, idx, valid)
        lp = pol.detach().float().masked_fill(~lm, -1e9).log_softmax(-1).gather(1, idx).clamp_min(-30.0)
        sc = torch.stack([qf.clamp(-20.0, 20.0) / 4, torch.sigmoid(qf), lp / 10], -1)
        x = self.src(h[r, fr]) + self.dst(h[r, to]) + self.kind(kind) + self.sc(sc)
        m = valid.unsqueeze(-1).to(x.dtype)
        x = x * m
        for i in range(len(self.mlp)):
            if self.mix is not None:
                x = (x + self.mix[i](self.n1[i](x))) * m
            x = (x + self.mlp[i](self.n2[i](x))) * m
        c = self.out(self.norm(x)).squeeze(-1).float() * valid
        return q.float().scatter_add(1, idx, c)


class HistMamba(nn.Module):
    """V11: lightweight causal selective SSM over the last K plies per square (chronological: oldest -> current).
    Models piece trajectories, tempo, and repetition cycles along the time axis without scanning static squares."""

    def __init__(self, d_h, d_out):
        super().__init__()
        self.emb = nn.Embedding(13, d_h)
        self.gates = nn.Linear(d_h, 3 * d_h)        # (decay_logit, in_val, out_gate)
        self.norm = RMSNorm(d_h)
        self.out = nn.Linear(d_h, d_out, bias=False)
        self.out._zero_init = True

    def forward(self, pieces, hist, hist_mask=None):
        """pieces (B, 64), hist (B, K-1, 64) [t=1..K-1], hist_mask (B, K-1) bool -> (B, 64, d_out)."""
        B = pieces.shape[0]
        # Chronological order: oldest past ply -> ... -> t=1 -> current (t=0)
        seq = torch.cat([hist.flip(1), pieces.unsqueeze(1)], dim=1)          # (B, K, 64)
        u = self.emb(seq)                                                    # (B, K, 64, d_h)
        if hist_mask is not None:
            m = torch.cat([hist_mask.flip(1), torch.ones((B, 1), dtype=torch.bool, device=pieces.device)], dim=1)
            u = u * m.to(u.dtype).view(B, -1, 1, 1)
        a_log, x_in, z = self.gates(u).chunk(3, dim=-1)
        a = torch.sigmoid(a_log)
        v = F.silu(x_in)
        h = torch.zeros_like(u[:, 0])
        for t in range(seq.shape[1]):
            at = a[:, t]
            h = at * h + (1.0 - at) * v[:, t]
        y = self.norm(h) * F.silu(z[:, -1])
        return self.out(y)


class MambaGM(nn.Module):
    # inference, opt-in (uci_gm.load with CM_FP32_HEADS=1): the policy / Q / value heads in fp32 outside
    # autocast, so their logits are not rounded to bf16
    fp32_heads = False

    def __init__(self, cfg: GMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        mcfg = MambaConfig(d_model=d, n_layer=cfg.n_layer, d_state=cfg.d_state,
                           expand=cfg.expand, mimo_p=cfg.mimo_p, bidirectional=True,
                           use_triton_scan=cfg.use_triton_scan, vocab_size=8, phase_init=cfg.phase_init,
                           bc_bias=cfg.bc_bias, n_track_state=cfg.n_track, bc_groups=cfg.bc_groups,
                           rope_pairs=cfg.rope_pairs, mimo_mix=cfg.mimo_mix, rope_bound=cfg.rope_bound)
        self.piece = nn.Embedding(13, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        # globals: castling (4), en-passant file one-hot (9), halfmove/100, colour (1)
        self.glob = nn.Linear(15, d)
        self.ep_mark = nn.Parameter(torch.zeros(d))
        orders = scan_orders()
        k = cfg.smolgen_every
        at = attn_layer_set(cfg.attn_layers, cfg.n_layer)     # empty = none
        ss = attn_layer_set(cfg.ssd_layers, cfg.n_layer)      # empty = none
        assert not at & ss, "a layer is attention or SSD, not both"
        pl = attn_layer_set(cfg.par_layers, cfg.n_layer)      # HP: empty = none
        assert pl <= at, "par_layers: attention layers only"
        assert not pl or (cfg.scan_mode != "seq" and not (cfg.excl_scan or cfg.ray_reset or cfg.perm_groups)), \
            "par_layers: a ray scan mode with plain groups"
        assert not cfg.los_bias or (at and not cfg.perm_groups), "los_bias: attention layers, no perm_groups"
        pcfg = (MambaConfig(d_model=d, n_layer=cfg.n_layer, d_state=cfg.d_state, expand=cfg.par_width / d, mimo_p=1,
                            bidirectional=True, use_triton_scan=cfg.use_triton_scan, vocab_size=8) if pl else None)
        self.layers = nn.ModuleList(GMLayer(cfg, mcfg, orders[i % cfg.n_orders], smolgen=k > 0 and i % k == k - 1,
                                            groups=scan_groups(cfg.scan_mode, i, cfg.n_orders,
                                                               cfg.par_width if i in pl else mcfg.d_inner),
                                            attn=i in at, ssd=i in ss, pcfg=pcfg if i in pl else None)
                                    for i in range(cfg.n_layer))
        if cfg.los_bias:                                      # HB: template tables (no parameters, not saved)
            tbl = los_table()
            self.register_buffer("los_tbl", tbl, persistent=False)
            self.register_buffer("los_E", los_onehot(tbl), persistent=False)
        self.gen = nn.Linear(256, 64 * 64) if k > 0 else None
        if at:                                                # the smolgen projection all attention layers share
            self.agen = nn.Linear(256, 64 * 64, bias=False)
            for i in at:
                self.layers[i]._agen = [self.agen]
        if cfg.perm_groups:
            self.register_buffer("king_spiral", king_spiral(), persistent=False)
        assert cfg.n_global in (0, 1, 2), cfg.n_global
        if cfg.n_global:
            assert cfg.scan_mode == "seq" and k == 0, "global tokens: seq scans, no smolgen"
            self.gtok = nn.Parameter(torch.randn(cfg.n_global, d) * 0.02)
        if cfg.tactics:
            from tactics import F_SQ, F_G, tactical_features
            self._tactics = tactical_features          # a plain function: not a submodule
            self.tac_sq = nn.Linear(F_SQ, d)
            self.tac_glob = nn.Linear(F_G, d)
            self.tac_sq._zero_init = self.tac_glob._zero_init = True
        self.norm = RMSNorm(d)
        self.policy = PairHead(d, cfg.d_head)
        self.qhead = QBinHead(d, cfg.d_head, cfg.q_bins) if cfg.q_bins else PairHead(d, cfg.d_head)
        self.val_stem = None
        if cfg.spatial_value:
            self.val_stem = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Flatten(1),
                                          nn.Linear(64 * 32, 256), nn.SiLU())
            self.value = nn.Linear(256, VALUE_BINS)
            self.mlh = (nn.Sequential(nn.Linear(d, 16), nn.SiLU(), nn.Flatten(1),
                                      nn.Linear(64 * 16, 128), nn.SiLU(), nn.Linear(128, ML_BINS))
                        if cfg.mlh else None)
        else:
            self.value = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, VALUE_BINS))
            self.mlh = (nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, ML_BINS))
                        if cfg.mlh else None)
        self.apply(self._init)
        self.loop_spec = None
        eff_layers = cfg.n_layer
        if cfg.loop_core:
            S, C, R, T = (int(v) for v in cfg.loop_core.split(","))
            assert S + C + T == cfg.n_layer and C > 0 and R >= 1, (cfg.loop_core, cfg.n_layer)
            self.loop_spec = (S, C, R, T)
            eff_layers = S + C * R + T
        for layer in self.layers:
            mix = layer.attn if layer.attn is not None else (layer.ssd if layer.ssd is not None else layer.mamba)
            nn.init.normal_(mix.out_proj.weight, std=0.02 / math.sqrt(2 * eff_layers))
            if isinstance(layer.mlp, SquareChoiceMoE):
                if layer.mlp.shared is not None:
                    nn.init.normal_(layer.mlp.shared.w3.weight, std=0.02 / math.sqrt(2 * eff_layers))
                for exp in layer.mlp.experts:
                    nn.init.normal_(exp.w3.weight, std=0.02 / math.sqrt(2 * eff_layers))
            else:
                nn.init.normal_(layer.mlp.w3.weight, std=0.02 / math.sqrt(2 * eff_layers))
            if layer.pmamba is not None:
                nn.init.normal_(layer.pmamba.out_proj.weight, std=0.02 / math.sqrt(2 * eff_layers))
        # aux heads: built last, from a forked RNG, so the other parameters and the RNG stream are the default's
        aux = set(cfg.aux_heads.split(",")) - {""}
        assert aux <= {"qst", "opp", "wdl", "err"}, aux
        self.qst_head = self.opp_head = self.wdl_head = self.err_head = None
        # emit_draw (V10 B3, 2026-11-07; off): the plain forward also returns the wdl head's logits (B, 3), for the
        # engine's draw-aware utility. Off, the plain forward returns (pol, q, value) as always
        self.emit_draw = False
        self.emit_err = False
        if aux:
            with torch.random.fork_rng(devices=[]):
                if "qst" in aux:
                    self.qst_head = (nn.Linear(256, VALUE_BINS) if cfg.spatial_value
                                     else nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, VALUE_BINS)))
                if "opp" in aux:
                    self.opp_head = PairHead(d, cfg.d_head)
                if "wdl" in aux:            # V10 B3 / V11: win / draw / loss (side to move)
                    self.wdl_head = (nn.Linear(256, 3) if cfg.spatial_value
                                     else nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 3)))
                if "err" in aux:            # V11: value-error (uncertainty) head predicting (res_ev - pred_ev)^2
                    self.err_head = (nn.Linear(256, 1) if cfg.spatial_value
                                     else nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1)))
                for hd in (self.qst_head, self.opp_head, self.wdl_head, self.err_head):
                    if hd is not None:
                        hd.apply(self._init)
        # V11 opt-in history & soft-policy modules (forked RNG so defaults stay bit-identical)
        self.hist_piece = self.rep_emb = self.hist_mamba_mod = self.soft_policy = None
        if cfg.hist_k > 1 or cfg.soft_pol:
            with torch.random.fork_rng(devices=[]):
                if cfg.hist_k > 1:
                    self.hist_piece = nn.Embedding((cfg.hist_k - 1) * 13, d)
                    nn.init.normal_(self.hist_piece.weight, std=0.01 / math.sqrt(cfg.hist_k - 1))
                    self.rep_emb = nn.Embedding(3, d)
                    nn.init.zeros_(self.rep_emb.weight)
                    if cfg.hist_mamba > 0:
                        self.hist_mamba_mod = HistMamba(cfg.hist_mamba, d)
                        self.hist_mamba_mod.apply(self._init)
                if cfg.soft_pol:
                    self.soft_policy = PairHead(d, cfg.d_head)
                    self.soft_policy.apply(self._init)
        # V11B opt-in Depth-Recurrent Thinking Core state modules (forked RNG so defaults stay bit-identical)
        self.loop_iter = self.loop_in = self.loop_gate = self.loop_out = None
        if self.loop_spec is not None:
            _, _, R, _ = self.loop_spec
            with torch.random.fork_rng(devices=[]):
                self.loop_iter = nn.Parameter(torch.randn(R, d) * 0.02)
                self.loop_in = nn.Linear(d, d, bias=False)
                self.loop_in._zero_init = True
                self.loop_gate = nn.Linear(d, d)
                self.loop_out = nn.Linear(d, d, bias=False)
                self.loop_out._zero_init = True
                for m in (self.loop_in, self.loop_gate, self.loop_out):
                    m.apply(self._init)
        # V7 B6 action scan: built last, from a forked RNG, as the aux heads
        self.act = None
        if cfg.act_scan:
            assert not cfg.q_bins, "act_scan corrects the one-logit Q head"
            with torch.random.fork_rng(devices=[]):
                self.act = ActScan(d, cfg.act_scan, cfg.act_layers, cfg.d_state, cfg.act_mix, cfg.use_triton_scan)
                self.act.apply(self._init)
                if self.act.mix is not None:
                    for blk in self.act.mix:
                        nn.init.normal_(blk.out_proj.weight, std=0.02 / math.sqrt(2 * cfg.act_layers))
                for mlp in self.act.mlp:
                    nn.init.normal_(mlp.w3.weight, std=0.02 / math.sqrt(2 * cfg.act_layers))

    @staticmethod
    def _init(m):
        # Same scheme as engine/mamba.py: N(0, 0.02) weights, zero biases except the
        # Mamba dt bias (_no_reinit); FiLM starts at the identity.
        if isinstance(m, nn.Linear):
            if getattr(m, "_zero_init", False):
                nn.init.zeros_(m.weight)
            else:
                nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None and not getattr(m.bias, "_no_reinit", False):
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, pieces, glob, ep_sq, return_hidden=False, q_idx=None, extras=False,
                hist=None, hist_mask=None, rep=None):
        """pieces (B,64) long in 0..12 canonical; glob (B,15) float; ep_sq (B,) long, 64=none.

        Returns policy logits (B, NUM_MOVES), Q logits (B, NUM_MOVES) and value-bin logits
        (B, VALUE_BINS). sigmoid(Q[m]) is the win probability, for the side to move in this
        position, of playing move m (ChessBench's convention); the value bins hold the win
        probability of the position for the side to move.

        return_hidden=True also returns the final normed square states (B,64,d) and the
        pooled [mean, amax] embedding (B,2d): the world model primes from the first and is
        trained toward the second (gm/world_model.py).

        extras=True (training) returns a dict instead: pol, q (dense logits), value, and with
        q_bins "qbins" (B,L,nb) for the moves q_idx (B,L) (q is then filled from their
        expectations, -20 elsewhere: the dense head is not built), with mlh "mlh" (B,ML_BINS).
        With act_scan (V7 B6) q_idx is the legal-move list ActScan reads, and only extras=True runs.
        """
        if self.act is not None and not extras:
            raise NotImplementedError("act_scan: the V7 B6 pilot head has no inference path (extras=True only)")
        x = self.piece(pieces) + self.square + self.glob(glob).unsqueeze(1)
        ep = F.one_hot(ep_sq, 65)[:, :64].to(x.dtype).unsqueeze(-1)
        x = x + ep * self.ep_mark
        if self.hist_piece is not None and hist is not None:
            K = self.cfg.hist_k - 1
            offs = torch.arange(K, device=hist.device).view(1, K, 1) * 13
            he = self.hist_piece(hist[:, :K] + offs)
            if hist_mask is not None:
                he = he * hist_mask[:, :K].to(he.dtype).view(-1, K, 1, 1)
            x = x + he.sum(dim=1)
            if self.hist_mamba_mod is not None:
                x = x + self.hist_mamba_mod(pieces, hist[:, :K], hist_mask[:, :K] if hist_mask is not None else None).to(x.dtype)
        elif self.hist_mamba_mod is not None:
            K = self.cfg.hist_k - 1
            zh = torch.zeros((pieces.shape[0], K, 64), dtype=pieces.dtype, device=pieces.device)
            zm = torch.zeros((pieces.shape[0], K), dtype=torch.bool, device=pieces.device)
            x = x + self.hist_mamba_mod(pieces, zh, zm).to(x.dtype)
        if self.rep_emb is not None and rep is not None:
            x = x + self.rep_emb(rep).to(x.dtype).unsqueeze(1)
        if self.cfg.tactics:
            tsq, tg = self._tactics(pieces)
            x = x + self.tac_sq(tsq.to(x.dtype)) + self.tac_glob(tg.to(x.dtype)).unsqueeze(1)
        if self.cfg.n_global:
            g = self.gtok.to(x.dtype).unsqueeze(0) + self.glob(glob).unsqueeze(1)
            x = torch.cat([x, g.expand(x.shape[0], -1, -1).to(x.dtype)], 1)
        occ = ((pieces != 0).float() if self.cfg.ray_reset > 0 or self.cfg.ssd_los > 0  # occupied squares
               else None)
        if self.cfg.perm_groups:                              # the per-sample orders, once per forward
            perms = perm_orders(self.cfg.perm_groups.split(","), pieces, self.king_spiral)
            for layer in self.layers:
                if self.cfg.grad_checkpoint and self.training:
                    x = torch.utils.checkpoint.checkpoint(layer, x, self.gen, None, perms, use_reentrant=False)
                else:
                    x = layer(x, self.gen, None, perms)
        los = los_templates(pieces, self.los_tbl, self.los_E) if self.cfg.los_bias else None    # HB
        def _run_layer(layer, h_in):
            if los is not None:
                return (torch.utils.checkpoint.checkpoint(layer, h_in, self.gen, occ, None, los, use_reentrant=False)
                        if self.cfg.grad_checkpoint and self.training else layer(h_in, self.gen, occ, None, los))
            if self.cfg.grad_checkpoint and self.training:
                return (torch.utils.checkpoint.checkpoint(layer, h_in, self.gen, use_reentrant=False) if occ is None else
                        torch.utils.checkpoint.checkpoint(layer, h_in, self.gen, occ, use_reentrant=False))
            return layer(h_in, self.gen) if occ is None else layer(h_in, self.gen, occ)
        if not self.cfg.perm_groups:
            if self.loop_spec is not None:
                S, C, R, T = self.loop_spec
                for layer in self.layers[:S]:
                    x = _run_layer(layer, x)
                x0 = x
                h_d = x
                for r in range(R):
                    x = x + self.loop_iter[r].to(x.dtype)
                    if r > 0:
                        x = x + self.loop_in(x0).to(x.dtype)
                    for layer in self.layers[S:S + C]:
                        x = _run_layer(layer, x)
                    g = torch.sigmoid(self.loop_gate(x).float())
                    h_d = g * h_d.float() + (1.0 - g) * x.float()
                    x = x + self.loop_out(h_d.to(x.dtype)).to(x.dtype)
                for layer in self.layers[S + C:]:
                    x = _run_layer(layer, x)
            else:
                for layer in self.layers:
                    x = _run_layer(layer, x)
        h = self.norm(x)
        if self.cfg.n_global:
            h = h[:, :64]
        vfeat = self.val_stem(h) if self.val_stem is not None else torch.cat([h.mean(1), h.amax(1)], dim=-1)
        if extras:
            out = {"pol": self.policy(h), "value": self.value(vfeat)}
            if self.cfg.q_bins and q_idx is not None:
                qb = self.qhead.bins(h, q_idx)
                e = self.qhead.expect(qb).clamp(1e-4, 1 - 1e-4)
                q = torch.full((h.shape[0], NUM_MOVES), -20.0, device=h.device)
                out["q"] = q.scatter(1, q_idx, torch.log(e) - torch.log1p(-e))
                out["qbins"] = qb
            else:
                out["q"] = self.qhead(h)
                if self.act is not None:
                    assert q_idx is not None, "act_scan needs the legal-move list (q_idx)"
                    out["q"] = self.act(h, out["q"], out["pol"], q_idx)
            if self.mlh is not None:
                out["mlh"] = self.mlh(h if self.val_stem is not None else vfeat)
            if self.qst_head is not None:
                out["qst"] = self.qst_head(vfeat)
            if self.opp_head is not None:
                out["opp"] = self.opp_head(h)
            if self.wdl_head is not None:
                out["wdl"] = self.wdl_head(vfeat)
            if self.err_head is not None:
                out["err"] = self.err_head(vfeat)
            if self.soft_policy is not None:
                out["soft_pol"] = self.soft_policy(h)
            return out
        if return_hidden:
            pooled = torch.cat([h.mean(1), h.amax(1)], dim=-1) if self.val_stem is not None else vfeat
            return self.policy(h), self.qhead(h), self.value(vfeat), h, pooled
        if self.emit_draw and self.wdl_head is not None:     # V10 B3 / V11 (opt-in): + the wdl logits (+ err if emit_err)
            if self.fp32_heads:
                with torch.autocast(h.device.type, enabled=False):
                    hf, pf = h.float(), vfeat.float()
                    out_t = (self.policy(hf), self.qhead(hf), self.value(pf), self.wdl_head(pf))
                    return out_t + (self.err_head(pf),) if (self.emit_err and self.err_head is not None) else out_t
            out_t = (self.policy(h), self.qhead(h), self.value(vfeat), self.wdl_head(vfeat))
            return out_t + (self.err_head(vfeat),) if (self.emit_err and self.err_head is not None) else out_t
        if self.emit_err and self.err_head is not None:      # V11 (opt-in): + err logit
            if self.fp32_heads:
                with torch.autocast(h.device.type, enabled=False):
                    hf, pf = h.float(), vfeat.float()
                    return self.policy(hf), self.qhead(hf), self.value(pf), self.err_head(pf)
            return self.policy(h), self.qhead(h), self.value(vfeat), self.err_head(vfeat)
        if self.fp32_heads:
            with torch.autocast(h.device.type, enabled=False):
                hf, pf = h.float(), vfeat.float()
                return self.policy(hf), self.qhead(hf), self.value(pf)
        return self.policy(h), self.qhead(h), self.value(vfeat)


def amp_dtype():
    """The inference autocast dtype: bf16, unless CM_AMP_DTYPE=fp16 (opt-in, for GPUs before Ampere, which have no
    bf16 tensor cores). bf16_linears casts to it too; a bf16 weight is exact in
    fp16 unless its magnitude is below fp16's range (~6e-8, flushed toward 0). CM_AMP_DTYPE=fp16acc is fp16 too (its
    caller also turns on cuBLAS fp16 accumulation)."""
    return torch.float16 if os.environ.get("CM_AMP_DTYPE") in ("fp16", "fp16acc") else torch.bfloat16


def bf16_linears(model, keep=("dt_proj",)):
    """Inference only (opt-in, eval_graph CM_BF16W=1): cast every nn.Linear's weight and bias to the autocast dtype
    once, in place, so the compiled forward does not cast them on every call; under autocast the GEMMs read the same
    bits. Modules named in keep stay fp32: torch.compile lowers dt_proj as a broadcast bmm off a cast weight but as
    one mm off a bf16 weight (another cuBLAS kernel, other bits), and adds its bias in fp32 inside the softplus
    kernel. Returns the number of modules cast."""
    n = 0
    dt = amp_dtype()                    # bf16 unless CM_AMP_DTYPE=fp16
    # a model with fp32_heads keeps its head Linears fp32: they run outside autocast
    heads = ("policy.", "qhead.", "value.", "val_stem.", "mlh.", "wdl_head.", "err_head.", "soft_policy.") if getattr(model, "fp32_heads", False) else ()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] not in keep and not name.startswith(heads):
            mod.weight.data = mod.weight.data.to(dt)
            if mod.bias is not None:
                mod.bias.data = mod.bias.data.to(dt)
            n += 1
    return n


def value_from_bins(logits):
    """Expected win probability from the HL-Gauss bins on [0, 1]."""
    centers = (torch.arange(VALUE_BINS, device=logits.device, dtype=torch.float32) + 0.5) / VALUE_BINS
    return (logits.float().softmax(-1) * centers).sum(-1)


def hl_gauss_target(v, sigma_bins=0.75, bins=VALUE_BINS):
    """Histogram-loss Gaussian target over `bins` bins on [0, 1] (Imani & White)."""
    edges = torch.linspace(0, 1, bins + 1, device=v.device)
    sigma = sigma_bins / bins
    cdf = 0.5 * (1 + torch.erf((edges.unsqueeze(0) - v.unsqueeze(1)) / (sigma * math.sqrt(2))))
    p = cdf[:, 1:] - cdf[:, :-1]
    return p / p.sum(-1, keepdim=True).clamp_min(1e-8)


def ml_scale(plies):
    """Moves left (plies) -> [0, 1] for the moves-left bins."""
    return (torch.log1p(plies.float().clamp(0, ML_MAX)) / math.log1p(ML_MAX))


def ml_from_bins(logits):
    """Expected moves left (plies) from the moves-left bins."""
    c = (torch.arange(ML_BINS, device=logits.device, dtype=torch.float32) + 0.5) / ML_BINS
    return torch.expm1((logits.float().softmax(-1) * c).sum(-1) * math.log1p(ML_MAX))


if __name__ == "__main__":
    for d, L in ((256, 8), (512, 12), (768, 16), (1024, 20)):
        m = MambaGM(GMConfig(d_model=d, n_layer=L))
        print(f"d={d} L={L}: {sum(p.numel() for p in m.parameters())/1e6:.1f}M params")
    m = MambaGM(GMConfig(d_model=128, n_layer=4))
    out = m(torch.randint(0, 13, (2, 64)), torch.zeros(2, 15), torch.tensor([64, 20]))
    print([o.shape for o in out])

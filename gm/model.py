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
    if (rt is not None and _MB.INFER_SCAN and cfg.use_triton_scan and x.is_cuda
            and not torch.is_grad_enabled()):
        from triton_scan import triton_scan_rays_infer
        rot = blk._rot_live(A_imag) if _MB.INFER_SCAN == "norot" else True
        if pg is not None:
            ys = _pg_scans(lambda dl, u, bc, cc, ar, ai, tk, tb, ln: triton_scan_rays_infer(
                dl, u, bc, cc, ar, ai, tk, cfg.n_rot_state, cfg.d_state, tb, ln, fast=_MB.INFER_SCAN == "fast",
                rot=rot), delta, xb, Bc, Cc, A_real, A_imag, track, rt, pg, groups)
            return blk.out_proj((ys[0] + ys[1] + xb * blk.D) * F.silu(z))
        ys = triton_scan_rays_infer(delta, xb, Bc, Cc, A_real, A_imag, track, cfg.n_rot_state, cfg.d_state,
                                    rt[0], rt[1], fast=_MB.INFER_SCAN == "fast", rot=rot,
                                    **({"keep": reset} if reset is not None else {}))
        if excl is not None:
            return blk.out_proj((excl_read(ys[0], ys[1], excl) + xb * blk.D) * F.silu(z))
        y = ys[0] + ys[1] + xb * blk.D
        return blk.out_proj(y * F.silu(z))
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


class AttnMixer(nn.Module):
    """Multi-head self-attention over the 64 squares (canonical a1..h8 order, as the residual stream
    keeps them) with Lc0's smolgen attention-logit bias (lczero-training tfprocess.py smolgen_weights; Chessformer's
    GAB is the same module): per head a 64x64 bias generated from the whole board, per-square compression to d_c ->
    flatten -> d_g (swish, LayerNorm) -> heads x d_g (swish, LayerNorm), then one projection d_g -> 4096 shared by
    every attention layer of the net (MambaGM.agen, passed in), plus a static learned 64x64 bias per head. Replaces its
    layer's Mamba mixer; the layer's FiLM, norms and MLP stay. QKV biases kept (BT1-BT4 keep them)."""

    def __init__(self, d, heads, d_c=32, d_g=256):
        super().__init__()
        assert d % heads == 0, (d, heads)
        self.h, self.dh, self.d_g = heads, d // heads, d_g
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.compress = nn.Linear(d, d_c, bias=False)
        self.g1 = nn.Linear(64 * d_c, d_g)
        self.n1 = nn.LayerNorm(d_g)
        self.g2 = nn.Linear(d_g, heads * d_g)
        self.n2 = nn.LayerNorm(heads * d_g)
        self.static = nn.Parameter(torch.zeros(heads, 64, 64))

    def bias(self, h, gen):
        B = h.shape[0]
        g = self.n1(F.silu(self.g1(self.compress(h).reshape(B, -1))))
        g = self.n2(F.silu(self.g2(g))).reshape(B, self.h, self.d_g)
        return gen(g).reshape(B, self.h, 64, 64) + self.static

    def forward(self, h, gen):
        B, L, D = h.shape
        q, k, v = self.qkv(h).reshape(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias(h, gen).to(q.dtype))
        return self.out_proj(o.transpose(1, 2).reshape(B, L, D))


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
    def __init__(self, cfg: GMConfig, mcfg: MambaConfig, order, smolgen=False, groups=None, attn=False, ssd=False):
        super().__init__()
        self.ng = cfg.n_global
        self.norm1 = RMSNorm(cfg.d_model)
        self.film = nn.Linear(cfg.d_model, 2 * cfg.d_model)
        self.film._zero_init = True
        # an attention layer has no Mamba block; its shared smolgen projection is MambaGM.agen, held
        # here in a list (not a submodule, so the state dict keeps one copy)
        self.attn, self._agen, self.ssd = None, None, None
        if attn:
            assert not cfg.n_global, "attention layers: no global tokens"
            self.attn = AttnMixer(cfg.d_model, cfg.attn_heads or cfg.d_model // 32)
            self.mamba = None
        elif ssd:                                            # Ray-SSD: the dual form of the ray scan
            assert groups is not None and not cfg.n_global, "SSD layers need a ray scan mode without global tokens"
            self.ssd = SSDMixer(cfg.d_model, mcfg.d_inner, [rays for _, _, rays in groups], cfg.ssd_hp, cfg.d_state,
                                cfg.ssd_los, cfg.ssd_bc, cfg.ssd_ng, cfg.ssd_ci)
            self.mamba = None
        else:
            self.mamba = Mamba3Block(mcfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.mlp_mult)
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

    def forward(self, x, gen=None, occ=None, perms=None):
        h = self.norm1(x)
        s, b = self.film(h.mean(1, keepdim=True)).chunk(2, dim=-1)
        h = h * (1 + s) + b
        if self.dw is not None:
            B, _, D = h.shape
            c = self.dw(h[:, :64].transpose(1, 2).reshape(B, D, 8, 8)).reshape(B, D, 64).transpose(1, 2)
            h = torch.cat([h[:, :64] + c, h[:, 64:]], 1) if h.shape[1] > 64 else h + c
        if self.ssd is not None:
            out = self.ssd(h, occ)
        elif self.attn is not None:
            out = self.attn(h, self._agen[0])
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
                           bc_bias=cfg.bc_bias)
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
        self.layers = nn.ModuleList(GMLayer(cfg, mcfg, orders[i % cfg.n_orders], smolgen=k > 0 and i % k == k - 1,
                                            groups=scan_groups(cfg.scan_mode, i, cfg.n_orders, mcfg.d_inner),
                                            attn=i in at, ssd=i in ss)
                                    for i in range(cfg.n_layer))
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
        self.value = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, VALUE_BINS))
        self.mlh = (nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, ML_BINS))
                    if cfg.mlh else None)
        self.apply(self._init)
        for layer in self.layers:
            mix = layer.attn if layer.attn is not None else (layer.ssd if layer.ssd is not None else layer.mamba)
            nn.init.normal_(mix.out_proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(layer.mlp.w3.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
        # aux heads: built last, from a forked RNG, so the other parameters and the RNG stream are the default's
        aux = set(cfg.aux_heads.split(",")) - {""}
        assert aux <= {"qst", "opp"}, aux
        self.qst_head = self.opp_head = None
        if aux:
            with torch.random.fork_rng(devices=[]):
                if "qst" in aux:
                    self.qst_head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, VALUE_BINS))
                if "opp" in aux:
                    self.opp_head = PairHead(d, cfg.d_head)
                for hd in (self.qst_head, self.opp_head):
                    if hd is not None:
                        hd.apply(self._init)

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

    def forward(self, pieces, glob, ep_sq, return_hidden=False, q_idx=None, extras=False):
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
        """
        x = self.piece(pieces) + self.square + self.glob(glob).unsqueeze(1)
        ep = F.one_hot(ep_sq, 65)[:, :64].to(x.dtype).unsqueeze(-1)
        x = x + ep * self.ep_mark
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
        for layer in (self.layers if not self.cfg.perm_groups else ()):
            if self.cfg.grad_checkpoint and self.training:
                x = (torch.utils.checkpoint.checkpoint(layer, x, self.gen, use_reentrant=False) if occ is None else
                     torch.utils.checkpoint.checkpoint(layer, x, self.gen, occ, use_reentrant=False))
            else:
                x = layer(x, self.gen) if occ is None else layer(x, self.gen, occ)
        h = self.norm(x)
        if self.cfg.n_global:
            h = h[:, :64]
        pooled = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        if extras:
            out = {"pol": self.policy(h), "value": self.value(pooled)}
            if self.cfg.q_bins and q_idx is not None:
                qb = self.qhead.bins(h, q_idx)
                e = self.qhead.expect(qb).clamp(1e-4, 1 - 1e-4)
                q = torch.full((h.shape[0], NUM_MOVES), -20.0, device=h.device)
                out["q"] = q.scatter(1, q_idx, torch.log(e) - torch.log1p(-e))
                out["qbins"] = qb
            else:
                out["q"] = self.qhead(h)
            if self.mlh is not None:
                out["mlh"] = self.mlh(pooled)
            if self.qst_head is not None:
                out["qst"] = self.qst_head(pooled)
            if self.opp_head is not None:
                out["opp"] = self.opp_head(h)
            return out
        if return_hidden:
            return self.policy(h), self.qhead(h), self.value(pooled), h, pooled
        if self.fp32_heads:
            with torch.autocast(h.device.type, enabled=False):
                hf, pf = h.float(), pooled.float()
                return self.policy(hf), self.qhead(hf), self.value(pf)
        return self.policy(h), self.qhead(h), self.value(pooled)


def amp_dtype():
    """The inference autocast dtype: bf16, unless CM_AMP_DTYPE=fp16 (opt-in, for GPUs before Ampere, which have no
    bf16 tensor cores). bf16_linears casts to it too; a bf16 weight is exact in
    fp16 unless its magnitude is below fp16's range (~6e-8, flushed toward 0)."""
    return torch.float16 if os.environ.get("CM_AMP_DTYPE") == "fp16" else torch.bfloat16


def bf16_linears(model, keep=("dt_proj",)):
    """Inference only (opt-in, eval_graph CM_BF16W=1): cast every nn.Linear's weight and bias to the autocast dtype
    once, in place, so the compiled forward does not cast them on every call; under autocast the GEMMs read the same
    bits. Modules named in keep stay fp32: torch.compile lowers dt_proj as a broadcast bmm off a cast weight but as
    one mm off a bf16 weight (another cuBLAS kernel, other bits), and adds its bias in fp32 inside the softplus
    kernel. Returns the number of modules cast."""
    n = 0
    dt = amp_dtype()                    # bf16 unless CM_AMP_DTYPE=fp16
    # a model with fp32_heads keeps its head Linears fp32: they run outside autocast
    heads = ("policy.", "qhead.", "value.", "mlh.") if getattr(model, "fp32_heads", False) else ()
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

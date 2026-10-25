"""MambaGM: the GM-strength evaluator for MARS.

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

Optional branches, all off by default so checkpoints without them load as they are. Each new
branch starts as the identity or as a copy of the base output, so a base checkpoint can be
warm-started into any combination (train.py --warm):
  tactics       per-square attack/defence/pin/hanging features (gm/tactics.py), computed on
                the GPU from the pieces, added through zero-initialised projections
  smolgen_every a smolgen-style global square-mixing branch (no attention: a 64x64 mixing
                matrix generated from the whole board, Lc0's smolgen) on every k-th layer;
                output projection zero-initialised
  q_bins        the action-value head as HL-Gauss bins per move instead of one logit; the
                bins start as a narrow Gaussian around the plain head's win probability
  mlh           a moves-left head (HL-Gauss over log plies), trained on Lc0 and tablebase rows

Scan topology (default "seq" = the network above, same code path). A scan order is a concatenation of rays, and in "seq" the state flows from the end
of one rank into the start of the next. The other modes cut each layout into its rays and scan
every ray as its own sequence, so the state starts at zero at the board's edge (an exact reset);
"x" modes split the Mamba channels into groups that scan different line families in the same
layer (VMamba-style cross-scan). Same parameters in every mode.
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
import mamba as _MB  # noqa: E402  (INFER_SCAN read at call time: the ray inference path)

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


def _scan1(blk, u, delta, Bc, Cc, Ar, Ai, tk):
    """One direction of Mamba3Block's trapezoidal scan on a channel slice (u, delta (B,L,C);
    Bc, Cc (B,L,N) MIMO-contracted), without the u*D skip: the fused Triton kernel on CUDA as in
    the block, else the block's reference recurrence over the whole (short) sequence."""
    cfg = blk.config
    if cfg.use_triton_scan and u.is_cuda:
        from triton_scan import HAS_TRITON, triton_trapezoidal_scan
        if HAS_TRITON:
            return triton_trapezoidal_scan(delta=delta, u=u, B_contracted=Bc, C_contracted=Cc,
                                           A_real=Ar, A_imag=Ai, track=tk,
                                           n_rot=cfg.n_rot_state, n_state=cfg.d_state)
    h = torch.zeros(u.shape[0], u.shape[2], cfg.d_state, device=u.device, dtype=torch.float32)
    return blk._scan_chunk(delta, u, Bc, Cc, h, None, Ar, Ai, tk)[0]


# CM_RAY_TRAIN=1: grouped_mamba with grad on CUDA runs every group's two ray scans as one Triton op with an analytic
# backward (triton_scan_rays_train) instead of per-group gathers, scans, flips and scatters; same forward bits (it is
# the ray inference kernel)
RAY_TRAIN = os.environ.get("CM_RAY_TRAIN") == "1"


def grouped_mamba(blk, x, groups, rt=None):
    """Mamba3Block.forward (bidirectional) over the 64 squares with the scan split into channel
    groups [(c0, c1, idx, S, Lr, where)], each scanning S independent sequences of length Lr
    (ray_layout). Pads gather a zero row, so u = 0 there and they leave the state at zero; a
    reversed scan therefore also starts each ray from zero.
    rt = (tbl, lens) (ray_tables): with mamba.INFER_SCAN set, CUDA and no grad, all groups and both
    directions run in one inference kernel (triton_scan_rays_infer; opt-in)."""
    cfg = blk.config
    Bn = x.shape[0]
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
        ys = triton_scan_rays_infer(delta, xb, Bc, Cc, A_real, A_imag, track, cfg.n_rot_state, cfg.d_state,
                                    rt[0], rt[1], fast=_MB.INFER_SCAN == "fast", rot=rot)
        y = ys[0] + ys[1] + xb * blk.D
        return blk.out_proj(y * F.silu(z))
    if rt is not None and RAY_TRAIN and cfg.use_triton_scan and x.is_cuda:
        from triton_scan import triton_scan_rays_train
        ys = triton_scan_rays_train(delta, xb, Bc, Cc, A_real, A_imag, track, cfg.n_rot_state, cfg.d_state,
                                    rt[0], rt[1])
        y = ys[0] + ys[1] + xb * blk.D
        return blk.out_proj(y * F.silu(z))

    def pad(t):
        return torch.cat([t, t.new_zeros(Bn, 1, t.shape[-1])], 1)
    Bc, Cc = pad(Bc), pad(Cc)
    ys = []
    for c0, c1, idx, S, Lr, where in groups:
        def g(t):
            return t[:, idx].reshape(Bn * S, Lr, t.shape[-1])
        u, dl, bc, cc = g(pad(xb[..., c0:c1])), g(pad(delta[..., c0:c1])), g(Bc), g(Cc)
        Ar, Ai, tk = (None if t is None else t[c0:c1] for t in (A_real, A_imag, track))
        y = (_scan1(blk, u, dl, bc, cc, Ar, Ai, tk)
             + _scan1(blk, u.flip(1), dl.flip(1), bc.flip(1), cc.flip(1), Ar, Ai, tk).flip(1)
             + u * blk.D[c0:c1])
        ys.append(y.reshape(Bn, S * Lr, c1 - c0)[:, where])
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
    # optional branches (module docstring); defaults = off
    tactics: bool = False
    smolgen_every: int = 0
    q_bins: int = 0
    mlh: bool = False
    scan_mode: str = "seq"       # scan topology (module docstring)
    n_global: int = 0            # global tokens at the ends of every scan (module docstring)
    phase_init: float = 0.0      # rotation phases ~ U(-p, p) (engine/mamba.py A_phase note); 0 = off
    conv2d: int = 0              # depthwise KxK board conv on each mixer input (GMLayer); 0 = off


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


class GMLayer(nn.Module):
    def __init__(self, cfg: GMConfig, mcfg: MambaConfig, order, smolgen=False, groups=None):
        super().__init__()
        self.ng = cfg.n_global
        self.norm1 = RMSNorm(cfg.d_model)
        self.film = nn.Linear(cfg.d_model, 2 * cfg.d_model)
        self.film._zero_init = True
        self.mamba = Mamba3Block(mcfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.mlp_mult)
        self.smol = Smolgen(cfg.d_model) if smolgen else None
        # depthwise conv over the 8x8 board (canonical rank-major squares), residual, zero-initialised: the layer
        # starts unchanged and the conv's gradient is not zero there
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

    def forward(self, x, gen=None):
        h = self.norm1(x)
        s, b = self.film(h.mean(1, keepdim=True)).chunk(2, dim=-1)
        h = h * (1 + s) + b
        if self.dw is not None:
            B, _, D = h.shape
            c = self.dw(h[:, :64].transpose(1, 2).reshape(B, D, 8, 8)).reshape(B, D, 64).transpose(1, 2)
            h = torch.cat([h[:, :64] + c, h[:, 64:]], 1) if h.shape[1] > 64 else h + c
        if self.ng:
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
                                rt=(self.ray_tbl, self.ray_len))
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

    Keeps PairHead's q/k/under (so a plain Q head loads into it) and adds zero-initialised
    corrections: bins(m) = base(sigmoid(plain logit of m)) + corr(q[from] * k[to]), with base a
    narrow Gaussian (sigma 0.75 bin) around the plain win probability, with a 1% uniform floor.
    At step 0 the expected value is within 0.005 of the plain head's (plus ~1 bin of truncation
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
        # a target a few bins away explode (~80 nats at warm start); the 1% floor
        # bounds it by log(100 nb) and moves the expected value by at most 0.005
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
        """Dense logit(expected win probability) for every move: the PairHead interface."""
        B = h.shape[0]
        idx = torch.arange(NUM_MOVES, device=h.device).unsqueeze(0).expand(B, -1)
        e = self.expect(self.bins(h, idx)).clamp(1e-4, 1 - 1e-4)
        return torch.log(e) - torch.log1p(-e)


class MambaGM(nn.Module):
    def __init__(self, cfg: GMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        mcfg = MambaConfig(d_model=d, n_layer=cfg.n_layer, d_state=cfg.d_state,
                           expand=cfg.expand, mimo_p=cfg.mimo_p, bidirectional=True,
                           use_triton_scan=cfg.use_triton_scan, vocab_size=8, phase_init=cfg.phase_init)
        self.piece = nn.Embedding(13, d)
        self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        # globals: castling (4), en-passant file one-hot (9), halfmove/100, colour (1)
        self.glob = nn.Linear(15, d)
        self.ep_mark = nn.Parameter(torch.zeros(d))
        orders = scan_orders()
        k = cfg.smolgen_every
        self.layers = nn.ModuleList(GMLayer(cfg, mcfg, orders[i % cfg.n_orders], smolgen=k > 0 and i % k == k - 1,
                                            groups=scan_groups(cfg.scan_mode, i, cfg.n_orders, mcfg.d_inner))
                                    for i in range(cfg.n_layer))
        self.gen = nn.Linear(256, 64 * 64) if k > 0 else None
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
            nn.init.normal_(layer.mamba.out_proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(layer.mlp.w3.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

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
        for layer in self.layers:
            if self.cfg.grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, self.gen, use_reentrant=False)
            else:
                x = layer(x, self.gen)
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
            return out
        if return_hidden:
            return self.policy(h), self.qhead(h), self.value(pooled), h, pooled
        return self.policy(h), self.qhead(h), self.value(pooled)


def bf16_linears(model, keep=("dt_proj",)):
    """Inference only (opt-in, eval_graph CM_BF16W=1): cast every nn.Linear's weight and bias to bf16 once, in place,
    so the compiled forward stops casting them on every call; under autocast the GEMMs read the same bf16 bits.
    Modules named in keep stay fp32: torch.compile lowers dt_proj as a broadcast bmm off a cast weight but one mm off
    a bf16 weight (another cuBLAS kernel, other bits), and adds its bias in fp32 inside the softplus kernel. Returns
    the number of modules cast."""
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] not in keep:
            mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if mod.bias is not None:
                mod.bias.data = mod.bias.data.to(torch.bfloat16)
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

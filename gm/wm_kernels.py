"""Fused world-model step: one Triton kernel per Mamba layer for the whole state update.

Mamba3Block.step (engine/mamba.py) builds the recurrence out of ~10 separate elementwise ops,
each reading and writing a full (lines, d_inner, d_state) fp32 tensor, so it runs far above the
memory-bandwidth bound. Here the whole update runs in one pass that reads and writes h once:

    g      = exp(delta * A_re) * cos(delta * A_im)       rotational channels
           = lambda (real, signed)                       tracking channels
    h      = g * h + 0.5 * (du * Bc) + 0.5 * g * (du_prev * Bc_prev)
    y      = sum_n h * Cc + u * D

and the trapezoid's previous input is kept as its rank-1 factors du_prev = delta*u (lines,
d_inner) and Bc_prev (lines, d_state) instead of their (lines, d_inner, d_state) outer product,
which halves the state. Same math as Mamba3Block.step (checked by check()).
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _wm_step_kernel(h_ptr, dup_ptr, delta_ptr, u_ptr, bc_ptr, bcp_ptr, cc_ptr,
                        ar_ptr, ai_ptr, tr_ptr, dskip_ptr, y_ptr,
                        Dn, N: tl.constexpr, NP: tl.constexpr, NROT: tl.constexpr,
                        BLOCK_D: tl.constexpr):
        # NP = N rounded up to a power of two (Triton block shapes); lanes >= N are masked, so a
        # non-power-of-two state (e.g. 12) still only moves N values per line
        b = tl.program_id(0)
        offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        md = offs_d < Dn
        offs_n = tl.arange(0, NP)
        mn = offs_n < N
        m2 = md[:, None] & mn[None, :]
        delta = tl.load(delta_ptr + b * Dn + offs_d, mask=md, other=0.0)
        u = tl.load(u_ptr + b * Dn + offs_d, mask=md, other=0.0)
        du = delta * u
        du_prev = tl.load(dup_ptr + b * Dn + offs_d, mask=md, other=0.0)
        bc = tl.load(bc_ptr + b * N + offs_n, mask=mn, other=0.0)
        bcp = tl.load(bcp_ptr + b * N + offs_n, mask=mn, other=0.0)
        cc = tl.load(cc_ptr + b * N + offs_n, mask=mn, other=0.0)
        a_off = offs_d[:, None] * N + offs_n[None, :]
        ar = tl.load(ar_ptr + a_off, mask=m2, other=0.0)
        ai = tl.load(ai_ptr + a_off, mask=m2, other=0.0)
        tr = tl.load(tr_ptr + a_off, mask=m2, other=0.0)
        rot = (offs_n < NROT)[None, :]
        g = tl.where(rot, tl.exp(delta[:, None] * ar) * tl.cos(delta[:, None] * ai), tr)
        h_off = b * Dn * N + a_off
        h = tl.load(h_ptr + h_off, mask=m2, other=0.0)
        h = g * h + 0.5 * du[:, None] * bc[None, :] + 0.5 * g * du_prev[:, None] * bcp[None, :]
        tl.store(h_ptr + h_off, h, mask=m2)
        y = tl.sum(h * cc[None, :], axis=1) + u * tl.load(dskip_ptr + offs_d, mask=md, other=0.0)
        tl.store(y_ptr + b * Dn + offs_d, y, mask=md)
        tl.store(dup_ptr + b * Dn + offs_d, du, mask=md)   # each program owns its d-slice: no race


def _consts(block):
    """Per-layer (A_re, A_im, track) as full (d_inner, d_state) fp32 tables, cached (inference
    weights do not change). Rotational channels first, tracking channels last, as in the scan."""
    c = getattr(block, "_wm_consts", None)
    if c is not None and c[0].device == block.D.device:
        return c
    cfg = block.config
    d, n, nrot = cfg.d_inner, cfg.d_state, cfg.n_rot_state
    dev = block.D.device
    ar = torch.zeros(d, n, device=dev); ai = torch.zeros(d, n, device=dev); tr = torch.zeros(d, n, device=dev)
    with torch.no_grad():
        A_real, A_imag = block._compute_A()
        if nrot:
            ar[:, :nrot] = A_real.float()
            if A_imag is not None:
                ai[:, :nrot] = A_imag.float()
        if cfg.n_track_state:
            tr[:, nrot:] = block._track_gate().float()
    c = (ar.contiguous(), ai.contiguous(), tr.contiguous())
    block._wm_consts = c
    return c


def _project(block, x_t):
    """The step's per-token projections: u, z, delta, Bc, Cc (Mamba3Block.step, verbatim)."""
    cfg = block.config
    n, p = cfg.d_state, cfg.mimo_p
    B = x_t.shape[0]
    x_branch, z = block.in_proj(x_t).chunk(2, dim=-1)
    u = F.silu(x_branch)
    dt_raw, B_raw, C_raw = block.x_proj(u).split([cfg.dt_rank, n * p, n * p], dim=-1)
    if cfg.use_bcnorm:
        B_raw = block.b_norm(B_raw); C_raw = block.c_norm(C_raw)
    Bc = B_raw.view(B, n, p).sum(-1).float()
    Cc = C_raw.view(B, n, p).sum(-1).float()
    delta = F.softplus(block.dt_proj(dt_raw)).float()
    return u, z, delta, Bc, Cc


def factored_last(block, x_last):
    """(du, Bc) of a token: the rank-1 factors of the full-state step's dBu_prev."""
    u, _, delta, Bc, _ = _project(block, x_last)
    return (delta * u.float()), Bc


def step_ref(block, x_t, state):
    """Reference (pure torch) factored step. state = (h, du_prev, Bc_prev)."""
    h, du_prev, bc_prev = state
    u, z, delta, Bc, Cc = _project(block, x_t)
    ar, ai, tr = _consts(block)
    nrot = block.config.n_rot_state
    g = torch.exp(delta[:, :, None] * ar) * torch.cos(delta[:, :, None] * ai)
    if block.config.n_track_state:
        g = torch.cat([g[:, :, :nrot], tr[None, :, nrot:].expand(g.shape[0], -1, -1)], -1)
    du = delta * u.float()
    h = g * h.float() + 0.5 * du[:, :, None] * Bc[:, None, :] + 0.5 * g * du_prev[:, :, None] * bc_prev[:, None, :]
    y = torch.einsum("bdn,bn->bd", h, Cc) + u.float() * block.D.float()
    return block.out_proj(y * F.silu(z)), (h, du, Bc)


def step_fused(block, x_t, state):
    """Triton factored step; updates h and du_prev in place (CUDA-graph friendly) and returns
    (out, (h, du_prev, Bc)). Bc is this token's, which becomes the next step's Bc_prev."""
    h, du_prev, bc_prev = state
    u, z, delta, Bc, Cc = _project(block, x_t)
    ar, ai, tr = _consts(block)
    cfg = block.config
    Bn, Dn, N = h.shape
    y = torch.empty(Bn, Dn, device=h.device, dtype=torch.float32)
    BLOCK_D = 64
    _wm_step_kernel[(Bn, triton.cdiv(Dn, BLOCK_D))](
        h, du_prev, delta.contiguous(), u.float().contiguous(), Bc.contiguous(), bc_prev.contiguous(),
        Cc.contiguous(), ar, ai, tr, block.D.float().contiguous(), y,
        Dn, N=N, NP=triton.next_power_of_2(N), NROT=cfg.n_rot_state, BLOCK_D=BLOCK_D, num_warps=4)
    return block.out_proj(y * F.silu(z)), (h, du_prev, Bc)


def check(block, B=64, device="cuda"):
    """Fused step vs Mamba3Block.step (full-state reference): max |diff| of out and h."""
    cfg = block.config
    x = torch.randn(B, cfg.d_model, device=device)
    h0 = torch.randn(B, cfg.d_inner, cfg.d_state, device=device) * 0.1
    x_prev = torch.randn(B, cfg.d_model, device=device)
    with torch.no_grad():
        du0, bc0 = factored_last(block, x_prev)
        dbu0 = du0[:, :, None] * bc0[:, None, :]
        out_ref, (h_ref, _) = block.step(x, (h0.clone(), dbu0))
        out_f, (h_f, _, _) = step_fused(block, x, (h0.clone(), du0.clone(), bc0.clone()))
    return float((out_f - out_ref).abs().max()), float((h_f - h_ref).abs().max())

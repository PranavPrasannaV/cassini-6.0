"""
Fused Triton kernel for the Mamba-3 exponential-trapezoidal selective scan.

Computes the same recurrence as mamba.Mamba3Block._scan_chunk / parallel_scan:

    gates[t] = exp(delta[t]*A_real) * cos(delta[t]*A_imag)   (rot channels)
             = tanh(track_theta)                              (track channels)
    dBu[t]   = delta[t] * B[t] * u[t]
    tok[t]   = 0.5*dBu[t] + 0.5*gates[t]*dBu[t-1]
    h[t]     = gates[t]*h[t-1] + tok[t]
    y[t]     = sum_n h[t] * C[t]

but as one fused kernel per direction instead of dozens of elementwise ops,
so the (B, L, d_inner, d_state) intermediates never touch VRAM. The backward
kernel computes the analytic gradient of the same recurrence (a reverse-time
linear scan), recomputing per-chunk forward states from checkpoints.

Results differ only by floating-point reassociation; the kernel accumulates in
fp32, which is more precise than the AMP fp16 path.

Off by default (MambaConfig.use_triton_scan=False). Enable only after
verify_triton.py passes on the training GPU; train.py --triton runs a quick
verification before training starts.
"""

import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    try:   # the same libdevice torch.compile's kernels call (the fused epilogue matches them bit for bit)
        from torch._inductor.runtime.triton_helpers import libdevice
    except Exception:
        from triton.language.extra import libdevice
    HAS_TRITON = torch.cuda.is_available()
except ImportError:  # CPU boxes / Windows without triton: module stays importable
    triton = None
    tl = None
    HAS_TRITON = False

# Launch config. Scheduling only: the math is identical at any setting, and
# train.py's startup verification re-checks forward and gradients. Defaults are
# tuned for a 3060 Ti; on other GPUs run
#   python3 triton_scan.py bench
# and export the printed values (CM_SCAN_BD / CM_SCAN_WARPS / CM_SCAN_CHUNK).
CHUNK = int(os.environ.get("CM_SCAN_CHUNK", "32"))   # bwd recompute granularity
SCAN_BD = int(os.environ.get("CM_SCAN_BD", "32"))    # channel-block per program
SCAN_WARPS = int(os.environ.get("CM_SCAN_WARPS", "4"))
# Software-pipelining depth: the recurrence is sequential but its loads are
# not, so deeper pipelining prefetches later timesteps' delta/u/B/C.
SCAN_STAGES = int(os.environ.get("CM_SCAN_STAGES", "3"))
# triton_scan_rays_infer2's launch config (its loops are unrolled, so it has no pipelining depth)
RAY2_BD = int(os.environ.get("CM_RAY2_BD", "16"))
RAY2_WARPS = int(os.environ.get("CM_RAY2_WARPS", "1"))
# triton_scan_rays_infer's state step: "" = _ray_infer_kernel; "7" = _ray_infer3_kernel (fewer operations per state step,
# fp32, not bitwise); "h" = _ray_infer3_kernel with fp16 state math
RAY_STEP = os.environ.get("CM_RAY_STEP", "")


if HAS_TRITON:

    @triton.jit
    def _fwd_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr,
                    y_ptr, hck_ptr, dck_ptr,
                    L, D, N, NR,
                    s_db, s_dl, s_dd,
                    s_ub, s_ul, s_ud,
                    s_bb, s_bl, s_bn,
                    s_cb, s_cl, s_cn,
                    s_ad, s_an,
                    s_yb, s_yl, s_yd,
                    s_hb, s_hc, s_hd, s_hn,
                    CH: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr):
        b = tl.program_id(0)
        g = tl.program_id(1)
        offs_d = g * BD + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)

        h = tl.zeros((BD, BN), dtype=tl.float32)
        dbu_prev = tl.zeros((BD, BN), dtype=tl.float32)

        nch = tl.cdiv(L, CH)
        for ci in range(0, nch):
            hp = b * s_hb + ci * s_hc + offs_d[:, None] * s_hd + offs_n[None, :] * s_hn
            tl.store(hck_ptr + hp, h, mask=mdn)
            tl.store(dck_ptr + hp, dbu_prev, mask=mdn)
            for tt in range(0, CH):
                t = ci * CH + tt
                mt = t < L
                mdt = md & mt
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=mdt, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=mdt, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn & mt, other=0.0).to(tl.float32)
                Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                             mask=mn & mt, other=0.0).to(tl.float32)
                da = dlt[:, None]
                gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
                dbu = da * Bv[None, :] * ut[:, None]
                tok = 0.5 * dbu + 0.5 * gate * dbu_prev
                h_new = gate * h + tok
                h = tl.where(mt, h_new, h)
                dbu_prev = tl.where(mt, dbu, dbu_prev)
                yt = tl.sum(h * Cv[None, :], axis=1)
                tl.store(y_ptr + b * s_yb + t * s_yl + offs_d * s_yd, yt, mask=mdt)

    @triton.jit
    def _bwd_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr,
                    dy_ptr, hck_ptr, dck_ptr, hscr_ptr,
                    dd_ptr, du_ptr, dBp_ptr, dCp_ptr, dAr_ptr, dAi_ptr, dTk_ptr,
                    L, D, N, NR, DN,
                    s_db, s_dl, s_dd,
                    s_ub, s_ul, s_ud,
                    s_bb, s_bl, s_bn,
                    s_cb, s_cl, s_cn,
                    s_ad, s_an,
                    s_yb, s_yl, s_yd,
                    s_hb, s_hc, s_hd, s_hn,
                    s_sb, s_sd, s_st, s_sn,
                    s_pg, s_pb, s_pl, s_pn,
                    CH: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr):
        b = tl.program_id(0)
        g = tl.program_id(1)
        offs_d = g * BD + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)

        prev_q = tl.zeros((BD, BN), dtype=tl.float32)
        prev_gate = tl.zeros((BD, BN), dtype=tl.float32)
        dAr_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dAi_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dTk_acc = tl.zeros((BD, BN), dtype=tl.float32)

        nch = tl.cdiv(L, CH)
        for cj in range(0, nch):
            ci = nch - 1 - cj
            hp = b * s_hb + ci * s_hc + offs_d[:, None] * s_hd + offs_n[None, :] * s_hn
            h0 = tl.load(hck_ptr + hp, mask=mdn, other=0.0)
            d0 = tl.load(dck_ptr + hp, mask=mdn, other=0.0)

            # forward recompute within the chunk -> scratch h[tt]
            hr = h0
            dr = d0
            for tt in range(0, CH):
                t = ci * CH + tt
                mt = t < L
                mdt = md & mt
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=mdt, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=mdt, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn & mt, other=0.0).to(tl.float32)
                da = dlt[:, None]
                gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
                dbu = da * Bv[None, :] * ut[:, None]
                tok = 0.5 * dbu + 0.5 * gate * dr
                hr_new = gate * hr + tok
                hr = tl.where(mt, hr_new, hr)
                dr = tl.where(mt, dbu, dr)
                sp = b * s_sb + offs_d[:, None] * s_sd + tt * s_st + offs_n[None, :] * s_sn
                tl.store(hscr_ptr + sp, hr, mask=mdn)

            # reverse pass within the chunk
            for tt2 in range(0, CH):
                tt = CH - 1 - tt2
                t = ci * CH + tt
                mt = t < L
                mdt = md & mt
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=mdt, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=mdt, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn & mt, other=0.0).to(tl.float32)
                Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                             mask=mn & mt, other=0.0).to(tl.float32)
                dyt = tl.load(dy_ptr + b * s_yb + t * s_yl + offs_d * s_yd,
                              mask=mdt, other=0.0).to(tl.float32)
                da = dlt[:, None]
                e = tl.exp(da * Ar)
                cc = tl.cos(da * Ai)
                ss = tl.sin(da * Ai)
                gate = tl.where(is_rot, e * cc, Tk)
                dbu = da * Bv[None, :] * ut[:, None]

                # h[t] and h[t-1]
                sp = b * s_sb + offs_d[:, None] * s_sd + tt * s_st + offs_n[None, :] * s_sn
                h_t = tl.load(hscr_ptr + sp, mask=mdn, other=0.0)
                spm = b * s_sb + offs_d[:, None] * s_sd + (tt - 1) * s_st + offs_n[None, :] * s_sn
                hm1 = tl.load(hscr_ptr + spm, mask=mdn & (tt > 0), other=0.0)
                h_prev = tl.where(tt > 0, hm1, h0)

                # dBu[t-1], recomputed pointwise (chunk-entry carry at tt == 0).
                # The `mt` in the masks keeps padding steps of the last chunk
                # (t >= L) from reading t-1 out of bounds.
                tm = t - 1
                dl_m = tl.load(delta_ptr + b * s_db + tm * s_dl + offs_d * s_dd,
                               mask=md & (tt > 0) & mt, other=0.0).to(tl.float32)
                u_m = tl.load(u_ptr + b * s_ub + tm * s_ul + offs_d * s_ud,
                              mask=md & (tt > 0) & mt, other=0.0).to(tl.float32)
                B_m = tl.load(Bc_ptr + b * s_bb + tm * s_bl + offs_n * s_bn,
                              mask=mn & (tt > 0) & mt, other=0.0).to(tl.float32)
                dbu_m1 = tl.where(tt > 0,
                                  dl_m[:, None] * B_m[None, :] * u_m[:, None], d0)

                # backward linear scan:  q[t] = dy[t]*C[t] + gates[t+1]*q[t+1]
                q = dyt[:, None] * Cv[None, :] + prev_gate * prev_q

                # dC partial (summed over this program's d-slice)
                pcv = tl.sum(dyt[:, None] * h_t, axis=0)
                pp = g * s_pg + b * s_pb + t * s_pl + offs_n * s_pn
                tl.store(dCp_ptr + pp, pcv, mask=mn & mt)

                # dgate / ddBu
                dgate = q * h_prev + 0.5 * q * dbu_m1
                ddbu = 0.5 * q + 0.5 * prev_gate * prev_q

                dAr_acc += tl.where(is_rot & mt, dgate * da * e * cc, 0.0)
                dAi_acc += tl.where(is_rot & mt, -dgate * da * e * ss, 0.0)
                dTk_acc += tl.where((~(offs_n < NR)[None, :]) & mdn & mt, dgate, 0.0)

                # ddelta: gate chain (rot lanes) + dBu chain
                ddl = tl.sum(tl.where(is_rot, dgate * (Ar * e * cc - Ai * e * ss), 0.0), axis=1)
                sB = tl.sum(ddbu * Bv[None, :], axis=1)
                ddl += sB * ut
                dut = sB * dlt
                tl.store(dd_ptr + b * s_db + t * s_dl + offs_d * s_dd, ddl, mask=mdt)
                tl.store(du_ptr + b * s_ub + t * s_ul + offs_d * s_ud, dut, mask=mdt)

                # dB partial
                pbv = tl.sum(ddbu * (dlt * ut)[:, None], axis=0)
                tl.store(dBp_ptr + pp, pbv, mask=mn & mt)

                prev_q = q
                prev_gate = gate

        # Per-batch partial stores (each (b, g) program owns a disjoint tile of
        # its batch's (D, N) slice) instead of atomic_add, which serializes when
        # hundreds of programs hit the same element. torch reduces the partials.
        bp = b * DN + ap
        tl.store(dAr_ptr + bp, dAr_acc, mask=mdn)
        tl.store(dAi_ptr + bp, dAi_acc, mask=mdn)
        tl.store(dTk_ptr + bp, dTk_acc, mask=mdn)


class _TrapezoidalScanFn(torch.autograd.Function):
    """y = trapezoidal selective scan (see module docstring). Analytic backward."""

    @staticmethod
    def forward(ctx, delta, u, Bc, Cc, Ar_p, Ai_p, Tk_p, n_rot):
        B, L, D = u.shape
        N = Bc.shape[-1]
        delta = delta.contiguous()
        u = u.contiguous()
        Bc = Bc.contiguous()
        Cc = Cc.contiguous()
        Ar_c = Ar_p.detach().to(torch.float32).contiguous()
        Ai_c = Ai_p.detach().to(torch.float32).contiguous()
        Tk_c = Tk_p.detach().to(torch.float32).contiguous()

        nch = (L + CHUNK - 1) // CHUNK
        y = torch.empty(B, L, D, device=u.device, dtype=torch.float32)
        hck = torch.empty(B, nch, D, N, device=u.device, dtype=torch.float32)
        dck = torch.empty(B, nch, D, N, device=u.device, dtype=torch.float32)

        BD = SCAN_BD
        BN = triton.next_power_of_2(max(N, 2))
        grid = (B, triton.cdiv(D, BD))
        _fwd_kernel[grid](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y, hck, dck,
            L, D, N, n_rot,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *y.stride(), *hck.stride(),
            CH=CHUNK, BD=BD, BN=BN, num_warps=SCAN_WARPS,
            num_stages=SCAN_STAGES,
        )
        ctx.save_for_backward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, hck, dck)
        ctx.n_rot = n_rot
        ctx.in_dtypes = (delta.dtype, u.dtype, Bc.dtype, Cc.dtype,
                         Ar_p.dtype, Ai_p.dtype, Tk_p.dtype)
        # Return fp32: a cast to fp16 would turn finite |y| > 65504 into inf.
        # Downstream autocast layers handle the mixed dtype.
        return y

    @staticmethod
    def backward(ctx, dy):
        delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, hck, dck = ctx.saved_tensors
        B, L, D = u.shape
        N = Bc.shape[-1]
        dy = dy.contiguous()

        BD = SCAN_BD
        BN = triton.next_power_of_2(max(N, 2))
        G = triton.cdiv(D, BD)
        dd = torch.empty(B, L, D, device=u.device, dtype=torch.float32)
        du = torch.empty(B, L, D, device=u.device, dtype=torch.float32)
        dBp = torch.zeros(G, B, L, N, device=u.device, dtype=torch.float32)
        dCp = torch.zeros(G, B, L, N, device=u.device, dtype=torch.float32)
        # per-batch eigenvalue-grad partials: plain stores in the kernel, reduced here
        dArp = torch.zeros(B, *Ar_c.shape, device=u.device, dtype=torch.float32)
        dAip = torch.zeros(B, *Ai_c.shape, device=u.device, dtype=torch.float32)
        dTkp = torch.zeros(B, *Tk_c.shape, device=u.device, dtype=torch.float32)
        hscr = torch.empty(B, D, CHUNK, N, device=u.device, dtype=torch.float32)

        grid = (B, G)
        _bwd_kernel[grid](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c,
            dy, hck, dck, hscr,
            dd, du, dBp, dCp, dArp, dAip, dTkp,
            L, D, N, ctx.n_rot, Ar_c.shape[0] * Ar_c.shape[1],
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *dy.stride(), *hck.stride(),
            *hscr.stride(), *dBp.stride(),
            CH=CHUNK, BD=BD, BN=BN, num_warps=SCAN_WARPS,
            num_stages=SCAN_STAGES,
        )
        td, tu, tb, tc, tar, tai, ttk = ctx.in_dtypes
        return (dd.to(td), du.to(tu), dBp.sum(0).to(tb), dCp.sum(0).to(tc),
                dArp.sum(0).to(tar), dAip.sum(0).to(tai), dTkp.sum(0).to(ttk),
                None)


if HAS_TRITON:

    @triton.jit
    def _fast_cos(x):
        return tl.inline_asm_elementwise("cos.approx.f32 $0, $1;", "=r,r", [x],
                                         dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _infer_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, y_ptr,
                      L, D, N, NR,
                      s_db, s_dl, s_dd,
                      s_ub, s_ul, s_ud,
                      s_bb, s_bl, s_bn,
                      s_cb, s_cl, s_cn,
                      s_ad, s_an,
                      s_yr, s_yb, s_yl, s_yd,
                      BD: tl.constexpr, BN: tl.constexpr, FAST: tl.constexpr, ROT: tl.constexpr):
        # _fwd_kernel's recurrence, line for line, for inference.
        # ROT = False: the caller has checked A_imag == 0 exactly, so the cos(delta x 0) = 1 factor is
        # dropped; the gate is bit-identical, minus one cos per state.
        # program_id(2) = direction: 0 scans t = 0..L-1, 1 scans t = L-1..0 reading the inputs in
        # place (no flipped copies) and writes y at the natural positions, so y[1] is exactly
        # flip(scan(flip(inputs))). No chunk checkpoints (only the backward needs them).
        # FAST: cos.approx.f32 for the rotation (not bit-identical, opt-in).
        b = tl.program_id(0)
        g = tl.program_id(1)
        rev = tl.program_id(2)
        offs_d = g * BD + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)

        h = tl.zeros((BD, BN), dtype=tl.float32)
        dbu_prev = tl.zeros((BD, BN), dtype=tl.float32)
        for tt in range(0, L):
            t = tt + rev * (L - 1 - 2 * tt)
            dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                          mask=md, other=0.0).to(tl.float32)
            ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                         mask=md, other=0.0).to(tl.float32)
            Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                         mask=mn, other=0.0).to(tl.float32)
            Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                         mask=mn, other=0.0).to(tl.float32)
            da = dlt[:, None]
            if ROT:
                if FAST:
                    gate = tl.where(is_rot, tl.exp(da * Ar) * _fast_cos(da * Ai), Tk)
                else:
                    gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
            else:
                gate = tl.where(is_rot, tl.exp(da * Ar), Tk)
            dbu = da * Bv[None, :] * ut[:, None]
            tok = 0.5 * dbu + 0.5 * gate * dbu_prev
            h = gate * h + tok
            dbu_prev = dbu
            yt = tl.sum(h * Cv[None, :], axis=1)
            tl.store(y_ptr + rev * s_yr + b * s_yb + t * s_yl + offs_d * s_yd, yt, mask=md)

    @triton.jit
    def _infer_fused_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Tk_ptr, z_ptr, Dp_ptr, ys_ptr, out_ptr,
                            L, D, N, NR,
                            s_db, s_dl, s_dd,
                            s_ub, s_ul, s_ud,
                            s_bb, s_bl, s_bn,
                            s_cb, s_cl, s_cn,
                            s_ad, s_an,
                            s_zb, s_zl, s_zd,
                            s_yb, s_yl, s_yd,
                            s_ob, s_ol, s_od,
                            BD: tl.constexpr, BN: tl.constexpr):
        # _infer_kernel's ROT = False recurrence, both directions in one program (reverse first, into the fp32
        # scratch ys, then forward), with inductor's scan epilogue copied line for line on the forward pass so
        # the result matches torch.compile: out = (((y0 + u*D) + (y1 + u*D)) - u*D) * (z / (exp(-z) + 1)),
        # stored bf16. Only valid when A_imag == 0 exactly (the caller checks).
        b = tl.program_id(0)
        g = tl.program_id(1)
        offs_d = g * BD + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn
        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Dd = tl.load(Dp_ptr + offs_d, mask=md, other=0.0)
        for it in tl.static_range(2):
            rev = 1 - it
            h = tl.zeros((BD, BN), dtype=tl.float32)
            dbu_prev = tl.zeros((BD, BN), dtype=tl.float32)
            for tt in range(0, L):
                t = tt + rev * (L - 1 - 2 * tt)
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=md, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=md, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn, other=0.0).to(tl.float32)
                Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                             mask=mn, other=0.0).to(tl.float32)
                da = dlt[:, None]
                gate = tl.where(is_rot, tl.exp(da * Ar), Tk)
                dbu = da * Bv[None, :] * ut[:, None]
                tok = 0.5 * dbu + 0.5 * gate * dbu_prev
                h = gate * h + tok
                dbu_prev = dbu
                yt = tl.sum(h * Cv[None, :], axis=1)
                yp = ys_ptr + b * s_yb + t * s_yl + offs_d * s_yd
                if rev == 1:
                    tl.store(yp, yt, mask=md)
                else:
                    y1 = tl.load(yp, mask=md, other=0.0)
                    zf = tl.load(z_ptr + b * s_zb + t * s_zl + offs_d * s_zd, mask=md, other=0.0).to(tl.float32)
                    tmp4 = ut * Dd
                    tmp5 = yt + tmp4
                    tmp7 = y1 + tmp4
                    tmp8 = tmp5 + tmp7
                    tmp9 = tmp8 - tmp4
                    tmp12 = -zf
                    tmp13 = libdevice.exp(tmp12)
                    tmp15 = tmp13 + 1.0
                    tmp16 = (zf / tmp15)
                    tmp19 = tmp9 * tmp16
                    tl.store(out_ptr + b * s_ob + t * s_ol + offs_d * s_od, tmp19, mask=md)
            if rev == 1:
                tl.debug_barrier()

    @triton.jit
    def _ray_infer_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, y_ptr, tbl_ptr, len_ptr,
                          D, N, NR, R, LMAX, W,
                          s_db, s_dl, s_dd,
                          s_ub, s_ul, s_ud,
                          s_bb, s_bl, s_bn,
                          s_cb, s_cl, s_cn,
                          s_ad, s_an,
                          s_yr, s_yb, s_yl, s_yd,
                          BD: tl.constexpr, BN: tl.constexpr, FAST: tl.constexpr, ROT: tl.constexpr):
        # grouped_mamba's scans (gm/model.py) in one launch. Channel block program_id(1) lies in group
        # j = its first channel // W; program_id(2) = 2 * ray + direction. The program scans ray r of group j
        # (squares tbl[j, r, :len[j, r]]) from a zero state, forward or reversed, reading the squares in
        # place; _infer_kernel's recurrence line for line. A ray slot past the group's rays has len 0 and does
        # nothing.
        b = tl.program_id(0)
        g = tl.program_id(1)
        p2 = tl.program_id(2)
        r = p2 // 2
        rev = p2 % 2
        j = (g * BD) // W
        n = tl.load(len_ptr + j * R + r)
        offs_d = g * BD + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)

        h = tl.zeros((BD, BN), dtype=tl.float32)
        dbu_prev = tl.zeros((BD, BN), dtype=tl.float32)
        for tt in range(0, n):
            k = tt + rev * (n - 1 - 2 * tt)
            t = tl.load(tbl_ptr + (j * R + r) * LMAX + k)
            dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                          mask=md, other=0.0).to(tl.float32)
            ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                         mask=md, other=0.0).to(tl.float32)
            Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                         mask=mn, other=0.0).to(tl.float32)
            Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                         mask=mn, other=0.0).to(tl.float32)
            da = dlt[:, None]
            if ROT:
                if FAST:
                    gate = tl.where(is_rot, tl.exp(da * Ar) * _fast_cos(da * Ai), Tk)
                else:
                    gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
            else:
                gate = tl.where(is_rot, tl.exp(da * Ar), Tk)
            dbu = da * Bv[None, :] * ut[:, None]
            tok = 0.5 * dbu + 0.5 * gate * dbu_prev
            h = gate * h + tok
            dbu_prev = dbu
            yt = tl.sum(h * Cv[None, :], axis=1)
            tl.store(y_ptr + rev * s_yr + b * s_yb + t * s_yl + offs_d * s_yd, yt, mask=md)

    @triton.jit
    def _ray_infer3_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, y_ptr, tbl_ptr, len_ptr,
                           D, N, NR, R, LMAX, W,
                           s_db, s_dl, s_dd,
                           s_ub, s_ul, s_ud,
                           s_bb, s_bl, s_bn,
                           s_cb, s_cl, s_cn,
                           s_ad, s_an,
                           s_yr, s_yb, s_yl, s_yd,
                           BD: tl.constexpr, BN: tl.constexpr, FAST: tl.constexpr, ROT: tl.constexpr,
                           HALF: tl.constexpr):
        # _ray_infer_kernel's scans with fewer operations per state step (same grid, inputs and output; not
        # bitwise). With half_t = 0.5 delta_t u_t B_t, the old step h = g h + half_t + g half_{t-1} is
        # h = g (h + half_{t-1}) + half_t; 0.5 delta u is one vector per channel, and log2(e) is folded into A
        # once per program, so g = exp2(delta A2). HALF: the state, half_t and the C contraction in fp16 (the
        # gate is computed in fp32).
        b = tl.program_id(0)
        g = tl.program_id(1)
        p2 = tl.program_id(2)
        r = p2 // 2
        rev = p2 % 2
        j = (g * BD) // W
        n = tl.load(len_ptr + j * R + r)
        offs_d = g * BD + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        A2 = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32) * 1.4426950408889634
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)

        if HALF:
            h = tl.zeros((BD, BN), dtype=tl.float16)
            hp = tl.zeros((BD, BN), dtype=tl.float16)
        else:
            h = tl.zeros((BD, BN), dtype=tl.float32)
            hp = tl.zeros((BD, BN), dtype=tl.float32)
        for tt in range(0, n):
            k = tt + rev * (n - 1 - 2 * tt)
            t = tl.load(tbl_ptr + (j * R + r) * LMAX + k)
            dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                          mask=md, other=0.0).to(tl.float32)
            ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                         mask=md, other=0.0).to(tl.float32)
            Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                         mask=mn, other=0.0).to(tl.float32)
            Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                         mask=mn, other=0.0).to(tl.float32)
            da = dlt[:, None]
            if ROT:
                if FAST:
                    gate = tl.where(is_rot, tl.exp2(da * A2) * _fast_cos(da * Ai), Tk)
                else:
                    gate = tl.where(is_rot, tl.exp2(da * A2) * tl.cos(da * Ai), Tk)
            else:
                gate = tl.where(is_rot, tl.exp2(da * A2), Tk)
            hu = (0.5 * dlt) * ut
            if HALF:
                hf = hu.to(tl.float16)[:, None] * Bv.to(tl.float16)[None, :]
                h = gate.to(tl.float16) * (h + hp) + hf
                hp = hf
                yt = tl.sum(h * Cv.to(tl.float16)[None, :], axis=1).to(tl.float32)
            else:
                hf = hu[:, None] * Bv[None, :]
                h = gate * (h + hp) + hf
                hp = hf
                yt = tl.sum(h * Cv[None, :], axis=1)
            tl.store(y_ptr + rev * s_yr + b * s_yb + t * s_yl + offs_d * s_yd, yt, mask=md)

    @triton.jit
    def _ray_infer2_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, tbl_ptr, len_ptr, z_ptr, Dp_ptr,
                           y_ptr,
                           D, N, NR, R, LT, W, C0,
                           s_db, s_dl, s_dd,
                           s_ub, s_ul, s_ud,
                           s_bb, s_bl, s_bn,
                           s_cb, s_cl, s_cn,
                           s_ad, s_an,
                           s_zb, s_zl, s_zd,
                           s_yb, s_yl, s_yd,
                           LM: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr, FAST: tl.constexpr,
                           ROT: tl.constexpr, FUSED: tl.constexpr):
        # _ray_infer_kernel's recurrence step for step, with both directions of one ray in one program, the LM
        # steps unrolled and y held in registers until a single store at the end: no load waits behind a store
        # (the old kernel stores every step, so each step's loads were issued only after the previous step).
        # Channels C0 + program_id(1) * BD ... lie in group j = (the first of them) // W; program_id(2) = ray r
        # of group j, squares tbl[j, r, :len[j, r]] (row stride LT), len <= LM. Steps past len come after every
        # real step in both directions and are never stored.
        # FUSED = 0: y (B, L, D) fp32 = forward + reversed scan (_ray_infer_kernel's y[0] + y[1], bit for bit).
        # FUSED = 1: y bf16 = ((forward + reversed) + u*D) * (z / (exp(-z) + 1)): grouped_mamba's epilogue as
        # torch.compile's fused kernel computes it (silu in fp32).
        b = tl.program_id(0)
        g = tl.program_id(1)
        r = tl.program_id(2)
        c_lo = C0 + g * BD
        j = c_lo // W
        n = tl.load(len_ptr + j * R + r)
        if n > 0:
            offs_d = c_lo + tl.arange(0, BD)
            offs_n = tl.arange(0, BN)
            md = offs_d < D
            mn = offs_n < N
            mdn = md[:, None] & mn[None, :]
            is_rot = (offs_n < NR)[None, :] & mdn

            ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
            Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
            Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
            Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
            tb = tbl_ptr + (j * R + r) * LT
            cols = tl.arange(0, LM)
            acc = tl.zeros((BD, LM), dtype=tl.float32)
            for it in tl.static_range(2):
                h = tl.zeros((BD, BN), dtype=tl.float32)
                dbu_prev = tl.zeros((BD, BN), dtype=tl.float32)
                for tt in tl.static_range(LM):
                    ok = tt < n
                    if it == 0:
                        k = tt
                    else:
                        k = n - 1 - tt
                    t = tl.load(tb + k, mask=ok, other=0)
                    dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                                  mask=md & ok, other=0.0).to(tl.float32)
                    ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                                 mask=md & ok, other=0.0).to(tl.float32)
                    Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                                 mask=mn & ok, other=0.0).to(tl.float32)
                    Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                                 mask=mn & ok, other=0.0).to(tl.float32)
                    da = dlt[:, None]
                    if ROT:
                        if FAST:
                            gate = tl.where(is_rot, tl.exp(da * Ar) * _fast_cos(da * Ai), Tk)
                        else:
                            gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
                    else:
                        gate = tl.where(is_rot, tl.exp(da * Ar), Tk)
                    dbu = da * Bv[None, :] * ut[:, None]
                    tok = 0.5 * dbu + 0.5 * gate * dbu_prev
                    h = gate * h + tok
                    dbu_prev = dbu
                    yt = tl.sum(h * Cv[None, :], axis=1)
                    sel = (cols == k)[None, :]
                    if it == 0:
                        acc = tl.where(sel, yt[:, None], acc)
                    else:
                        acc = tl.where(sel, acc + yt[:, None], acc)
            sq = tl.load(tb + cols, mask=cols < n, other=0)
            mo = md[:, None] & (cols < n)[None, :]
            if FUSED:
                u2 = tl.load(u_ptr + b * s_ub + sq[None, :] * s_ul + offs_d[:, None] * s_ud,
                             mask=mo, other=0.0).to(tl.float32)
                zf = tl.load(z_ptr + b * s_zb + sq[None, :] * s_zl + offs_d[:, None] * s_zd,
                             mask=mo, other=0.0).to(tl.float32)
                Dd = tl.load(Dp_ptr + offs_d, mask=md, other=0.0)
                tmp4 = u2 * Dd[:, None]
                tmp6 = acc + tmp4
                tmp12 = -zf
                tmp13 = libdevice.exp(tmp12)
                tmp15 = tmp13 + 1.0
                tmp16 = (zf / tmp15)
                tmp19 = tmp6 * tmp16
                tl.store(y_ptr + b * s_yb + sq[None, :] * s_yl + offs_d[:, None] * s_yd, tmp19.to(tl.bfloat16),
                         mask=mo)
            else:
                tl.store(y_ptr + b * s_yb + sq[None, :] * s_yl + offs_d[:, None] * s_yd, acc, mask=mo)


    @triton.jit
    def _ray_bwd_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, dy_ptr, tbl_ptr, len_ptr,
                        hscr_ptr, dd_ptr, du_ptr, dBp_ptr, dCp_ptr, dAr_ptr, dAi_ptr, dTk_ptr,
                        B, D, N, NR, R, LMAX, W, NG,
                        s_db, s_dl, s_dd,
                        s_ub, s_ul, s_ud,
                        s_bb, s_bl, s_bn,
                        s_cb, s_cl, s_cn,
                        s_ad, s_an,
                        s_yr, s_yb, s_yl, s_yd,
                        s_pr, s_pg, s_pb, s_pl, s_pn,
                        s_ar, s_ab,
                        BD: tl.constexpr, BN: tl.constexpr):
        # The analytic gradient of _ray_infer_kernel's scans (ROT, not FAST).
        # Program (batch b, channel block g, direction rev) loops over every ray of g's group j: the forward
        # recurrence from a zero state into the scratch h (<= LMAX steps), then _bwd_kernel's reverse pass line for
        # line (one chunk = the whole ray, h0 = dBu0 = 0). dy, dd, du (2, B, L, D) by direction; dB / dC partials
        # (2, NG, B, L, N) by direction and channel block (each (rev, g, b, square) is written once: a group's rays
        # cover every square once); eigenvalue partials (2, B, D, N), accumulated over the group's rays here.
        b = tl.program_id(0)
        g = tl.program_id(1)
        rev = tl.program_id(2)
        j = (g * BD) // W
        offs_d = g * BD + tl.arange(0, BD)
        offs_l = tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn
        is_trk = (offs_n >= NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)

        dAr_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dAi_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dTk_acc = tl.zeros((BD, BN), dtype=tl.float32)
        sbase = ((rev * B + b) * NG + g) * (LMAX * BD * BN)
        sp_in = offs_l[:, None] * BN + offs_n[None, :]

        for r in range(0, R):
            n = tl.load(len_ptr + j * R + r)
            rowp = tbl_ptr + (j * R + r) * LMAX
            # forward recompute along the ray -> scratch h[tt]
            hr = tl.zeros((BD, BN), dtype=tl.float32)
            dr = tl.zeros((BD, BN), dtype=tl.float32)
            for tt in range(0, n):
                k = tt + rev * (n - 1 - 2 * tt)
                t = tl.load(rowp + k)
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=md, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=md, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn, other=0.0).to(tl.float32)
                da = dlt[:, None]
                gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
                dbu = da * Bv[None, :] * ut[:, None]
                tok = 0.5 * dbu + 0.5 * gate * dr
                hr = gate * hr + tok
                dr = dbu
                tl.store(hscr_ptr + sbase + tt * (BD * BN) + sp_in, hr, mask=mdn)
            tl.debug_barrier()

            # reverse pass along the ray
            prev_q = tl.zeros((BD, BN), dtype=tl.float32)
            prev_gate = tl.zeros((BD, BN), dtype=tl.float32)
            for tt2 in range(0, n):
                tt = n - 1 - tt2
                k = tt + rev * (n - 1 - 2 * tt)
                t = tl.load(rowp + k)
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=md, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=md, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn, other=0.0).to(tl.float32)
                Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                             mask=mn, other=0.0).to(tl.float32)
                yp = rev * s_yr + b * s_yb + t * s_yl + offs_d * s_yd
                dyt = tl.load(dy_ptr + yp, mask=md, other=0.0).to(tl.float32)
                da = dlt[:, None]
                e = tl.exp(da * Ar)
                cc = tl.cos(da * Ai)
                ss = tl.sin(da * Ai)
                gate = tl.where(is_rot, e * cc, Tk)

                # h[t] and h[t-1] (zero before the ray's first square)
                h_t = tl.load(hscr_ptr + sbase + tt * (BD * BN) + sp_in, mask=mdn, other=0.0)
                h_prev = tl.load(hscr_ptr + sbase + (tt - 1) * (BD * BN) + sp_in, mask=mdn & (tt > 0), other=0.0)
                # dBu at the ray's previous square (zero before its first)
                km = (tt - 1) + rev * (n - 1 - 2 * (tt - 1))
                tm = tl.load(rowp + km, mask=tt > 0, other=0)
                dl_m = tl.load(delta_ptr + b * s_db + tm * s_dl + offs_d * s_dd,
                               mask=md & (tt > 0), other=0.0).to(tl.float32)
                u_m = tl.load(u_ptr + b * s_ub + tm * s_ul + offs_d * s_ud,
                              mask=md & (tt > 0), other=0.0).to(tl.float32)
                B_m = tl.load(Bc_ptr + b * s_bb + tm * s_bl + offs_n * s_bn,
                              mask=mn & (tt > 0), other=0.0).to(tl.float32)
                dbu_m1 = dl_m[:, None] * B_m[None, :] * u_m[:, None]

                # backward linear scan:  q[t] = dy[t]*C[t] + gates[t+1]*q[t+1]
                q = dyt[:, None] * Cv[None, :] + prev_gate * prev_q

                pp = rev * s_pr + g * s_pg + b * s_pb + t * s_pl + offs_n * s_pn
                pcv = tl.sum(dyt[:, None] * h_t, axis=0)
                tl.store(dCp_ptr + pp, pcv, mask=mn)

                dgate = q * h_prev + 0.5 * q * dbu_m1
                ddbu = 0.5 * q + 0.5 * prev_gate * prev_q

                dAr_acc += tl.where(is_rot, dgate * da * e * cc, 0.0)
                dAi_acc += tl.where(is_rot, -dgate * da * e * ss, 0.0)
                dTk_acc += tl.where(is_trk, dgate, 0.0)

                ddl = tl.sum(tl.where(is_rot, dgate * (Ar * e * cc - Ai * e * ss), 0.0), axis=1)
                sB = tl.sum(ddbu * Bv[None, :], axis=1)
                ddl += sB * ut
                dut = sB * dlt
                tl.store(dd_ptr + yp, ddl, mask=md)
                tl.store(du_ptr + yp, dut, mask=md)

                pbv = tl.sum(ddbu * (dlt * ut)[:, None], axis=0)
                tl.store(dBp_ptr + pp, pbv, mask=mn)

                prev_q = q
                prev_gate = gate
            tl.debug_barrier()

        bp = rev * s_ar + b * s_ab + ap
        tl.store(dAr_ptr + bp, dAr_acc, mask=mdn)
        tl.store(dAi_ptr + bp, dAi_acc, mask=mdn)
        tl.store(dTk_ptr + bp, dTk_acc, mask=mdn)

    @triton.jit
    def _ray_bwd2_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, dy_ptr, tbl_ptr, len_ptr,
                         dd_ptr, du_ptr, dBp_ptr, dCp_ptr, dAr_ptr, dAi_ptr, dTk_ptr,
                         D, N, NR, R, LT, W, C0, S,
                         s_db, s_dl, s_dd,
                         s_ub, s_ul, s_ud,
                         s_bb, s_bl, s_bn,
                         s_cb, s_cl, s_cn,
                         s_ad, s_an,
                         s_yr, s_yb, s_yl, s_yd,
                         s_or, s_ob, s_ol, s_od,
                         s_pr, s_pg, s_pb, s_pl, s_pn,
                         s_ar, s_ab,
                         LM: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr):
        # _ray_bwd_kernel's arithmetic step for step, with the steps of each ray unrolled (LM >= its length), the
        # forward states kept in registers (H[tt] = h after step tt) instead of a global scratch, and each ray's
        # outputs gathered in registers and stored once at the ray's end, so a ray's loads are not held behind its
        # stores. Program (batch b, channel block program_id(1) of the run starting at channel C0, direction rev)
        # walks the S rays of its group in order, as the old kernel does, so the eigenvalue sums keep its order.
        # dy (2, B, L, D) by direction (s_yr = 0: one dy for both); dd, du (2, B, L, D); dB / dC partials
        # (2, NG, B, L, N) at the global channel block c // BD; eigenvalue partials (2, B, D, N).
        b = tl.program_id(0)
        g = tl.program_id(1)
        rev = tl.program_id(2)
        c_lo = C0 + g * BD
        j = c_lo // W
        gg = c_lo // BD
        offs_d = c_lo + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn
        is_trk = (offs_n >= NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)

        dAr_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dAi_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dTk_acc = tl.zeros((BD, BN), dtype=tl.float32)
        steps = tl.arange(0, LM)

        for r in range(0, S):
            n = tl.load(len_ptr + j * R + r)
            rowp = tbl_ptr + (j * R + r) * LT
            # forward recompute along the ray, its states into H
            H = tl.zeros((LM, BD, BN), dtype=tl.float32)
            hr = tl.zeros((BD, BN), dtype=tl.float32)
            dr = tl.zeros((BD, BN), dtype=tl.float32)
            for tt in tl.static_range(LM):
                ok = tt < n
                k = tt + rev * (n - 1 - 2 * tt)
                t = tl.load(rowp + k, mask=ok, other=0)
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=md & ok, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=md & ok, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn & ok, other=0.0).to(tl.float32)
                da = dlt[:, None]
                gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
                dbu = da * Bv[None, :] * ut[:, None]
                tok = 0.5 * dbu + 0.5 * gate * dr
                hr = gate * hr + tok
                dr = dbu
                H = tl.where((steps == tt)[:, None, None], hr[None, :, :], H)

            # reverse pass along the ray; outputs by position along the ray (column / row k)
            prev_q = tl.zeros((BD, BN), dtype=tl.float32)
            prev_gate = tl.zeros((BD, BN), dtype=tl.float32)
            ddo = tl.zeros((BD, LM), dtype=tl.float32)
            duo = tl.zeros((BD, LM), dtype=tl.float32)
            dBo = tl.zeros((LM, BN), dtype=tl.float32)
            dCo = tl.zeros((LM, BN), dtype=tl.float32)
            for tt2 in tl.static_range(LM):
                ok = tt2 < n
                tt = n - 1 - tt2
                k = tt + rev * (n - 1 - 2 * tt)
                t = tl.load(rowp + k, mask=ok, other=0)
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=md & ok, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=md & ok, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn & ok, other=0.0).to(tl.float32)
                Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                             mask=mn & ok, other=0.0).to(tl.float32)
                dyt = tl.load(dy_ptr + rev * s_yr + b * s_yb + t * s_yl + offs_d * s_yd,
                              mask=md & ok, other=0.0).to(tl.float32)
                da = dlt[:, None]
                e = tl.exp(da * Ar)
                cc = tl.cos(da * Ai)
                ss = tl.sin(da * Ai)
                gate = tl.where(is_rot, e * cc, Tk)

                # h[t] and h[t-1] (zero before the ray's first square)
                h_t = tl.sum(tl.where((steps == tt)[:, None, None], H, 0.0), axis=0)
                h_prev = tl.sum(tl.where((steps == tt - 1)[:, None, None], H, 0.0), axis=0)
                # dBu at the ray's previous square (zero before its first)
                okm = ok & (tt > 0)
                km = (tt - 1) + rev * (n - 1 - 2 * (tt - 1))
                tm = tl.load(rowp + km, mask=okm, other=0)
                dl_m = tl.load(delta_ptr + b * s_db + tm * s_dl + offs_d * s_dd,
                               mask=md & okm, other=0.0).to(tl.float32)
                u_m = tl.load(u_ptr + b * s_ub + tm * s_ul + offs_d * s_ud,
                              mask=md & okm, other=0.0).to(tl.float32)
                B_m = tl.load(Bc_ptr + b * s_bb + tm * s_bl + offs_n * s_bn,
                              mask=mn & okm, other=0.0).to(tl.float32)
                dbu_m1 = dl_m[:, None] * B_m[None, :] * u_m[:, None]

                # backward linear scan:  q[t] = dy[t]*C[t] + gates[t+1]*q[t+1]
                q = dyt[:, None] * Cv[None, :] + prev_gate * prev_q

                pcv = tl.sum(dyt[:, None] * h_t, axis=0)

                dgate = q * h_prev + 0.5 * q * dbu_m1
                ddbu = 0.5 * q + 0.5 * prev_gate * prev_q

                dAr_acc = tl.where(ok, dAr_acc + tl.where(is_rot, dgate * da * e * cc, 0.0), dAr_acc)
                dAi_acc = tl.where(ok, dAi_acc + tl.where(is_rot, -dgate * da * e * ss, 0.0), dAi_acc)
                dTk_acc = tl.where(ok, dTk_acc + tl.where(is_trk, dgate, 0.0), dTk_acc)

                ddl = tl.sum(tl.where(is_rot, dgate * (Ar * e * cc - Ai * e * ss), 0.0), axis=1)
                sB = tl.sum(ddbu * Bv[None, :], axis=1)
                ddl += sB * ut
                dut = sB * dlt

                pbv = tl.sum(ddbu * (dlt * ut)[:, None], axis=0)

                sel = steps == k
                ddo = tl.where(sel[None, :], ddl[:, None], ddo)
                duo = tl.where(sel[None, :], dut[:, None], duo)
                dCo = tl.where(sel[:, None], pcv[None, :], dCo)
                dBo = tl.where(sel[:, None], pbv[None, :], dBo)

                prev_q = q
                prev_gate = gate

            okk = steps < n
            sq = tl.load(rowp + steps, mask=okk, other=0)
            mo = md[:, None] & okk[None, :]
            op = rev * s_or + b * s_ob + sq[None, :] * s_ol + offs_d[:, None] * s_od
            tl.store(dd_ptr + op, ddo, mask=mo)
            tl.store(du_ptr + op, duo, mask=mo)
            mp = okk[:, None] & mn[None, :]
            pp = rev * s_pr + gg * s_pg + b * s_pb + sq[:, None] * s_pl + offs_n[None, :] * s_pn
            tl.store(dCp_ptr + pp, dCo, mask=mp)
            tl.store(dBp_ptr + pp, dBo, mask=mp)

        bp = rev * s_ar + b * s_ab + ap
        tl.store(dAr_ptr + bp, dAr_acc, mask=mdn)
        tl.store(dAi_ptr + bp, dAi_acc, mask=mdn)
        tl.store(dTk_ptr + bp, dTk_acc, mask=mdn)


    @triton.jit
    def _ray_infer_reset_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, y_ptr, tbl_ptr, len_ptr,
                                occ_ptr, rc_ptr,
                          D, N, NR, R, LMAX, W,
                          s_db, s_dl, s_dd,
                          s_ub, s_ul, s_ud,
                          s_bb, s_bl, s_bn,
                          s_cb, s_cl, s_cn,
                          s_ad, s_an,
                          s_yr, s_yb, s_yl, s_yd,
                          s_ob, s_ol,
                          BD: tl.constexpr, BN: tl.constexpr, FAST: tl.constexpr, ROT: tl.constexpr):
        # _ray_infer_kernel with a hard reset: the gate is multiplied by 1 - occ[b, square] * rc[channel]
        # (occ 1 on occupied squares, rc 1 on reset channels), so a reset channel's state holds only the
        # occupied square's own input after it. Otherwise identical to _ray_infer_kernel.
        b = tl.program_id(0)
        g = tl.program_id(1)
        p2 = tl.program_id(2)
        r = p2 // 2
        rev = p2 % 2
        j = (g * BD) // W
        n = tl.load(len_ptr + j * R + r)
        offs_d = g * BD + tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        rcv = tl.load(rc_ptr + offs_d, mask=md, other=0.0).to(tl.float32)

        h = tl.zeros((BD, BN), dtype=tl.float32)
        dbu_prev = tl.zeros((BD, BN), dtype=tl.float32)
        for tt in range(0, n):
            k = tt + rev * (n - 1 - 2 * tt)
            t = tl.load(tbl_ptr + (j * R + r) * LMAX + k)
            dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                          mask=md, other=0.0).to(tl.float32)
            ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                         mask=md, other=0.0).to(tl.float32)
            Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                         mask=mn, other=0.0).to(tl.float32)
            Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                         mask=mn, other=0.0).to(tl.float32)
            da = dlt[:, None]
            if ROT:
                if FAST:
                    gate = tl.where(is_rot, tl.exp(da * Ar) * _fast_cos(da * Ai), Tk)
                else:
                    gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
            else:
                gate = tl.where(is_rot, tl.exp(da * Ar), Tk)
            oc = tl.load(occ_ptr + b * s_ob + t * s_ol).to(tl.float32)
            gate = gate * (1.0 - oc * rcv)[:, None]
            dbu = da * Bv[None, :] * ut[:, None]
            tok = 0.5 * dbu + 0.5 * gate * dbu_prev
            h = gate * h + tok
            dbu_prev = dbu
            yt = tl.sum(h * Cv[None, :], axis=1)
            tl.store(y_ptr + rev * s_yr + b * s_yb + t * s_yl + offs_d * s_yd, yt, mask=md)


    @triton.jit
    def _ray_bwd_reset_kernel(delta_ptr, u_ptr, Bc_ptr, Cc_ptr, Ar_ptr, Ai_ptr, Tk_ptr, dy_ptr, tbl_ptr, len_ptr,
                              occ_ptr, rc_ptr,
                        hscr_ptr, dd_ptr, du_ptr, dBp_ptr, dCp_ptr, dAr_ptr, dAi_ptr, dTk_ptr,
                        B, D, N, NR, R, LMAX, W, NG,
                        s_db, s_dl, s_dd,
                        s_ub, s_ul, s_ud,
                        s_bb, s_bl, s_bn,
                        s_cb, s_cl, s_cn,
                        s_ad, s_an,
                        s_yr, s_yb, s_yl, s_yd,
                        s_pr, s_pg, s_pb, s_pl, s_pn,
                        s_ar, s_ab,
                        s_ob, s_ol,
                        BD: tl.constexpr, BN: tl.constexpr):
        # _ray_bwd_kernel for _ray_infer_reset_kernel: the forward recompute uses the reset gate; the reverse
        # pass carries the reset gate and scales dgate by the same factor before the eigenvalue / delta
        # gradients. Otherwise identical to _ray_bwd_kernel.
        b = tl.program_id(0)
        g = tl.program_id(1)
        rev = tl.program_id(2)
        j = (g * BD) // W
        offs_d = g * BD + tl.arange(0, BD)
        offs_l = tl.arange(0, BD)
        offs_n = tl.arange(0, BN)
        md = offs_d < D
        mn = offs_n < N
        mdn = md[:, None] & mn[None, :]
        is_rot = (offs_n < NR)[None, :] & mdn
        is_trk = (offs_n >= NR)[None, :] & mdn

        ap = offs_d[:, None] * s_ad + offs_n[None, :] * s_an
        Ar = tl.load(Ar_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Ai = tl.load(Ai_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        Tk = tl.load(Tk_ptr + ap, mask=mdn, other=0.0).to(tl.float32)
        rcv = tl.load(rc_ptr + offs_d, mask=md, other=0.0).to(tl.float32)

        dAr_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dAi_acc = tl.zeros((BD, BN), dtype=tl.float32)
        dTk_acc = tl.zeros((BD, BN), dtype=tl.float32)
        sbase = ((rev * B + b) * NG + g) * (LMAX * BD * BN)
        sp_in = offs_l[:, None] * BN + offs_n[None, :]

        for r in range(0, R):
            n = tl.load(len_ptr + j * R + r)
            rowp = tbl_ptr + (j * R + r) * LMAX
            # forward recompute along the ray -> scratch h[tt]
            hr = tl.zeros((BD, BN), dtype=tl.float32)
            dr = tl.zeros((BD, BN), dtype=tl.float32)
            for tt in range(0, n):
                k = tt + rev * (n - 1 - 2 * tt)
                t = tl.load(rowp + k)
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=md, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=md, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn, other=0.0).to(tl.float32)
                da = dlt[:, None]
                gate = tl.where(is_rot, tl.exp(da * Ar) * tl.cos(da * Ai), Tk)
                gate = gate * (1.0 - tl.load(occ_ptr + b * s_ob + t * s_ol).to(tl.float32) * rcv)[:, None]
                dbu = da * Bv[None, :] * ut[:, None]
                tok = 0.5 * dbu + 0.5 * gate * dr
                hr = gate * hr + tok
                dr = dbu
                tl.store(hscr_ptr + sbase + tt * (BD * BN) + sp_in, hr, mask=mdn)
            tl.debug_barrier()

            # reverse pass along the ray
            prev_q = tl.zeros((BD, BN), dtype=tl.float32)
            prev_gate = tl.zeros((BD, BN), dtype=tl.float32)
            for tt2 in range(0, n):
                tt = n - 1 - tt2
                k = tt + rev * (n - 1 - 2 * tt)
                t = tl.load(rowp + k)
                dlt = tl.load(delta_ptr + b * s_db + t * s_dl + offs_d * s_dd,
                              mask=md, other=0.0).to(tl.float32)
                ut = tl.load(u_ptr + b * s_ub + t * s_ul + offs_d * s_ud,
                             mask=md, other=0.0).to(tl.float32)
                Bv = tl.load(Bc_ptr + b * s_bb + t * s_bl + offs_n * s_bn,
                             mask=mn, other=0.0).to(tl.float32)
                Cv = tl.load(Cc_ptr + b * s_cb + t * s_cl + offs_n * s_cn,
                             mask=mn, other=0.0).to(tl.float32)
                yp = rev * s_yr + b * s_yb + t * s_yl + offs_d * s_yd
                dyt = tl.load(dy_ptr + yp, mask=md, other=0.0).to(tl.float32)
                da = dlt[:, None]
                e = tl.exp(da * Ar)
                cc = tl.cos(da * Ai)
                ss = tl.sin(da * Ai)
                gate = tl.where(is_rot, e * cc, Tk)
                kp2 = (1.0 - tl.load(occ_ptr + b * s_ob + t * s_ol).to(tl.float32) * rcv)[:, None]
                gate = gate * kp2

                # h[t] and h[t-1] (zero before the ray's first square)
                h_t = tl.load(hscr_ptr + sbase + tt * (BD * BN) + sp_in, mask=mdn, other=0.0)
                h_prev = tl.load(hscr_ptr + sbase + (tt - 1) * (BD * BN) + sp_in, mask=mdn & (tt > 0), other=0.0)
                # dBu at the ray's previous square (zero before its first)
                km = (tt - 1) + rev * (n - 1 - 2 * (tt - 1))
                tm = tl.load(rowp + km, mask=tt > 0, other=0)
                dl_m = tl.load(delta_ptr + b * s_db + tm * s_dl + offs_d * s_dd,
                               mask=md & (tt > 0), other=0.0).to(tl.float32)
                u_m = tl.load(u_ptr + b * s_ub + tm * s_ul + offs_d * s_ud,
                              mask=md & (tt > 0), other=0.0).to(tl.float32)
                B_m = tl.load(Bc_ptr + b * s_bb + tm * s_bl + offs_n * s_bn,
                              mask=mn & (tt > 0), other=0.0).to(tl.float32)
                dbu_m1 = dl_m[:, None] * B_m[None, :] * u_m[:, None]

                # backward linear scan:  q[t] = dy[t]*C[t] + gates[t+1]*q[t+1]
                q = dyt[:, None] * Cv[None, :] + prev_gate * prev_q

                pp = rev * s_pr + g * s_pg + b * s_pb + t * s_pl + offs_n * s_pn
                pcv = tl.sum(dyt[:, None] * h_t, axis=0)
                tl.store(dCp_ptr + pp, pcv, mask=mn)

                dgate = (q * h_prev + 0.5 * q * dbu_m1) * kp2
                ddbu = 0.5 * q + 0.5 * prev_gate * prev_q

                dAr_acc += tl.where(is_rot, dgate * da * e * cc, 0.0)
                dAi_acc += tl.where(is_rot, -dgate * da * e * ss, 0.0)
                dTk_acc += tl.where(is_trk, dgate, 0.0)

                ddl = tl.sum(tl.where(is_rot, dgate * (Ar * e * cc - Ai * e * ss), 0.0), axis=1)
                sB = tl.sum(ddbu * Bv[None, :], axis=1)
                ddl += sB * ut
                dut = sB * dlt
                tl.store(dd_ptr + yp, ddl, mask=md)
                tl.store(du_ptr + yp, dut, mask=md)

                pbv = tl.sum(ddbu * (dlt * ut)[:, None], axis=0)
                tl.store(dBp_ptr + pp, pbv, mask=mn)

                prev_q = q
                prev_gate = gate
            tl.debug_barrier()

        bp = rev * s_ar + b * s_ab + ap
        tl.store(dAr_ptr + bp, dAr_acc, mask=mdn)
        tl.store(dAi_ptr + bp, dAi_acc, mask=mdn)
        tl.store(dTk_ptr + bp, dTk_acc, mask=mdn)


@torch.no_grad()
def triton_scan_bidir_infer(delta, u, B_contracted, C_contracted, A_real, A_imag, track,
                            n_rot, n_state, fast=False, bd=None, warps=None, rot=True):
    """Inference only: both directions of the bidirectional block's scan in one launch.

    Returns y (2, B, L, D) fp32 without the u*D skip: y[0] = triton_trapezoidal_scan(inputs),
    y[1] = flip(triton_trapezoidal_scan(flip(inputs))), with the same order of operations
    (scan_bench.py checks it on the GPU). rot=False drops the rotation factor, which is only valid
    when A_imag is exactly zero or None; the caller checks (mamba INFER_SCAN "norot")."""
    d_inner = u.shape[-1]
    dev = u.device
    if A_real is not None:
        Ar_p = F.pad(A_real, (0, n_state - A_real.shape[-1]))
        Ai_p = (F.pad(A_imag, (0, n_state - A_imag.shape[-1]))
                if A_imag is not None else torch.zeros(d_inner, n_state, device=dev))
    else:
        Ar_p = torch.zeros(d_inner, n_state, device=dev)
        Ai_p = torch.zeros(d_inner, n_state, device=dev)
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(d_inner, n_state, device=dev))
    B, L, D = u.shape
    N = B_contracted.shape[-1]
    delta = delta.contiguous()
    u = u.contiguous()
    Bc = B_contracted.contiguous()
    Cc = C_contracted.contiguous()
    Ar_c = Ar_p.detach().to(torch.float32).contiguous()
    Ai_c = Ai_p.detach().to(torch.float32).contiguous()
    Tk_c = Tk_p.detach().to(torch.float32).contiguous()
    y = torch.empty(2, B, L, D, device=dev, dtype=torch.float32)
    BD = bd or SCAN_BD
    BN = triton.next_power_of_2(max(N, 2))
    grid = (B, triton.cdiv(D, BD), 2)
    _infer_kernel[grid](
        delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y,
        L, D, N, n_rot,
        *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
        *Ar_c.stride(), *y.stride(),
        BD=BD, BN=BN, FAST=bool(fast), ROT=bool(rot), num_warps=warps or SCAN_WARPS, num_stages=SCAN_STAGES,
    )
    return y


@torch.no_grad()
def triton_scan_bidir_fused_infer(delta, u, B_contracted, C_contracted, A_real, track, n_rot, n_state, z, Dp,
                                  bd=None, warps=None):
    """Inference only, A_imag exactly 0 (the caller checks; INFER_SCAN "norotf").

    Both directions of triton_scan_bidir_infer plus the block's epilogue in one launch. Returns out (B, L, D)
    bf16 = (((y0 + u*D) + (y1 + u*D)) - u*D) * silu(z), with silu in fp32 as torch.compile's fused kernel
    computes it. z may be a strided view (the gate half of in_proj's output)."""
    d_inner = u.shape[-1]
    dev = u.device
    Ar_p = (F.pad(A_real, (0, n_state - A_real.shape[-1])) if A_real is not None
            else torch.zeros(d_inner, n_state, device=dev))
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(d_inner, n_state, device=dev))
    B, L, D = u.shape
    N = B_contracted.shape[-1]
    delta = delta.contiguous()
    u = u.contiguous()
    Bc = B_contracted.contiguous()
    Cc = C_contracted.contiguous()
    Ar_c = Ar_p.detach().to(torch.float32).contiguous()
    Tk_c = Tk_p.detach().to(torch.float32).contiguous()
    Dc = Dp.detach().to(torch.float32).contiguous()
    ys = torch.empty(B, L, D, device=dev, dtype=torch.float32)
    out = torch.empty(B, L, D, device=dev, dtype=torch.bfloat16)
    BD = bd or SCAN_BD
    BN = triton.next_power_of_2(max(N, 2))
    grid = (B, triton.cdiv(D, BD))
    _infer_fused_kernel[grid](
        delta, u, Bc, Cc, Ar_c, Tk_c, z, Dc, ys, out,
        L, D, N, n_rot,
        *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
        *Ar_c.stride(), *z.stride(), *ys.stride(), *out.stride(),
        BD=BD, BN=BN, num_warps=warps or SCAN_WARPS, num_stages=SCAN_STAGES,
    )
    return out


@torch.no_grad()
def triton_scan_rays_infer(delta, u, B_contracted, C_contracted, A_real, A_imag, track,
                           n_rot, n_state, tbl, lens, fast=False, bd=None, warps=None, rot=True, keep=None,
                           step=None):
    """Inference only: grouped_mamba's bidirectional ray scans in one launch.

    tbl (G, R, LMAX) int32 square indices, lens (G, R) int32: channel group j = channels [j W, (j+1) W),
    W = D / G, scans each of its rays tbl[j, r, :lens[j, r]] as its own sequence from a zero state, both
    directions. Every group's rays must cover each square exactly once (ray_layout checks it), so every
    output entry is written. -> y (2, B, L, D) fp32 without the u*D skip, at the natural square positions:
    y[0] the forward scans, y[1] the reversed ones (= grouped_mamba's flip(scan(flip))).
    keep: None, or (occ (B, L), rc (D,)) to run the hard-reset kernel _ray_infer_reset_kernel.
    step: the state step without keep, None = RAY_STEP ("" = _ray_infer_kernel; "7" / "h" = _ray_infer3_kernel)."""
    B, L, D = u.shape
    G, R, LMAX = tbl.shape
    W = D // G
    assert W * G == D, (D, G)
    BD = bd or SCAN_BD
    while W % BD:
        BD //= 2
    assert BD >= 8, f"channel group width {W} needs a block of >= 8 channels"
    dev = u.device
    if A_real is not None:
        Ar_p = F.pad(A_real, (0, n_state - A_real.shape[-1]))
        Ai_p = (F.pad(A_imag, (0, n_state - A_imag.shape[-1]))
                if A_imag is not None else torch.zeros(D, n_state, device=dev))
    else:
        Ar_p = torch.zeros(D, n_state, device=dev)
        Ai_p = torch.zeros(D, n_state, device=dev)
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(D, n_state, device=dev))
    N = B_contracted.shape[-1]
    delta = delta.contiguous()
    u = u.contiguous()
    Bc = B_contracted.contiguous()
    Cc = C_contracted.contiguous()
    Ar_c = Ar_p.detach().to(torch.float32).contiguous()
    Ai_c = Ai_p.detach().to(torch.float32).contiguous()
    Tk_c = Tk_p.detach().to(torch.float32).contiguous()
    tbl = tbl.to(device=dev, dtype=torch.int32).contiguous()
    lens = lens.to(device=dev, dtype=torch.int32).contiguous()
    y = torch.empty(2, B, L, D, device=dev, dtype=torch.float32)
    BN = triton.next_power_of_2(max(N, 2))
    grid = (B, triton.cdiv(D, BD), 2 * R)
    if keep is not None:
        occ = keep[0].to(device=dev, dtype=torch.float32).contiguous()
        rc = keep[1].to(device=dev, dtype=torch.float32).contiguous()
        _ray_infer_reset_kernel[grid](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y, tbl, lens, occ, rc,
            D, N, n_rot, R, LMAX, W,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *y.stride(), *occ.stride(),
            BD=BD, BN=BN, FAST=bool(fast), ROT=bool(rot), num_warps=warps or SCAN_WARPS, num_stages=SCAN_STAGES,
        )
        return y
    mode = RAY_STEP if step is None else step
    if mode not in ("", "7", "h"):
        raise ValueError(f"ray scan step {mode!r}: expected '', '7' or 'h'")
    if mode:
        _ray_infer3_kernel[grid](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y, tbl, lens,
            D, N, n_rot, R, LMAX, W,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *y.stride(),
            BD=BD, BN=BN, FAST=bool(fast), ROT=bool(rot), HALF=(mode == "h"), num_warps=warps or SCAN_WARPS,
            num_stages=SCAN_STAGES,
        )
        return y
    _ray_infer_kernel[grid](
        delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y, tbl, lens,
        D, N, n_rot, R, LMAX, W,
        *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
        *Ar_c.stride(), *y.stride(),
        BD=BD, BN=BN, FAST=bool(fast), ROT=bool(rot), num_warps=warps or SCAN_WARPS, num_stages=SCAN_STAGES,
    )
    return y


def triton_scan_rays_infer2(delta, u, B_contracted, C_contracted, A_real, A_imag, track, n_rot, n_state, tbl, lens,
                            runs, fast=False, rot=True, z=None, Dp=None, bd=None, warps=None):
    """Inference only: triton_scan_rays_infer's scans with _ray_infer2_kernel (both directions of a ray in one
    program, the steps unrolled), one launch per run of consecutive channel groups with the same ray count and
    longest ray: runs = [(c0, c1, S, Lr)] (model.ray_runs; Python ints, constants under torch.compile).

    -> y (B, L, D) fp32 = triton_scan_rays_infer's y[0] + y[1], bit for bit. With z and Dp (the block's gate half
    and D): y bf16 = ((y[0] + y[1]) + u*D) * silu(z), silu in fp32 as torch.compile's fused epilogue computes it.
    z may be a strided view (the gate half of in_proj's output)."""
    B, L, D = u.shape
    G, R, LT = tbl.shape
    W = D // G
    assert W * G == D, (D, G)
    BD = bd or RAY2_BD
    while W % BD:
        BD //= 2
    assert BD >= 8, f"channel group width {W} needs a block of >= 8 channels"
    dev = u.device
    if A_real is not None:
        Ar_p = F.pad(A_real, (0, n_state - A_real.shape[-1]))
        Ai_p = (F.pad(A_imag, (0, n_state - A_imag.shape[-1]))
                if A_imag is not None else torch.zeros(D, n_state, device=dev))
    else:
        Ar_p = torch.zeros(D, n_state, device=dev)
        Ai_p = torch.zeros(D, n_state, device=dev)
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(D, n_state, device=dev))
    N = B_contracted.shape[-1]
    delta = delta.contiguous()
    u = u.contiguous()
    Bc = B_contracted.contiguous()
    Cc = C_contracted.contiguous()
    Ar_c = Ar_p.detach().to(torch.float32).contiguous()
    Ai_c = Ai_p.detach().to(torch.float32).contiguous()
    Tk_c = Tk_p.detach().to(torch.float32).contiguous()
    tbl = tbl.to(device=dev, dtype=torch.int32).contiguous()
    lens = lens.to(device=dev, dtype=torch.int32).contiguous()
    Dc = Dp.detach().to(torch.float32).contiguous() if z is not None else None
    return _ray2_forward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, runs, n_rot, fast, rot, z, Dc, BD,
                         warps or RAY2_WARPS)


def _ray2_forward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, runs, n_rot, fast, rot, z, Dc, BD, warps):
    """_ray_infer2_kernel over the runs, on prepared inputs (contiguous; eigenvalue tensors fp32, padded to
    n_state; int32 tables) -> y (B, L, D): fp32 y[0] + y[1], or with z / Dc the bf16 fused epilogue."""
    B, L, D = u.shape
    G, R, LT = tbl.shape
    W = D // G
    N = Bc.shape[-1]
    fused = z is not None
    zz, Dz = (z, Dc) if fused else (u, Ar_c)      # not read when not fused
    y = torch.empty(B, L, D, device=u.device, dtype=torch.bfloat16 if fused else torch.float32)
    BN = triton.next_power_of_2(max(N, 2))
    for c0, c1, S, Lr in runs:
        assert c0 % W == 0 and c1 % W == 0 and S <= R and Lr <= LT, (c0, c1, S, Lr, W, R, LT)
        _ray_infer2_kernel[(B, (c1 - c0) // BD, S)](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, zz, Dz, y,
            D, N, n_rot, R, LT, W, c0,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *zz.stride(), *y.stride(),
            LM=triton.next_power_of_2(Lr), BD=BD, BN=BN, FAST=bool(fast), ROT=bool(rot), FUSED=fused,
            num_warps=warps, num_stages=1,
        )
    return y


def _ray_block(W):
    BD = SCAN_BD
    while W % BD:
        BD //= 2
    assert BD >= 8, f"channel group width {W} needs a block of >= 8 channels"
    return BD


class _RayScanFn(torch.autograd.Function):
    """grouped_mamba's bidirectional ray scans -> y (2, B, L, D) fp32.

    No u*D skip; y[0] forward, y[1] reversed, at the natural square positions. Forward = _ray_infer_kernel (exact,
    with rotation); backward = _ray_bwd_kernel (analytic, recomputing each ray's states). Inputs as
    _TrapezoidalScanFn's (eigenvalue tensors padded to n_state) plus the ray tables (model.ray_tables)."""

    @staticmethod
    def forward(ctx, delta, u, Bc, Cc, Ar_p, Ai_p, Tk_p, tbl, lens, n_rot):
        B, L, D = u.shape
        G, R, LMAX = tbl.shape
        W = D // G
        assert W * G == D, (D, G)
        BD = _ray_block(W)
        N = Bc.shape[-1]
        delta = delta.contiguous()
        u = u.contiguous()
        Bc = Bc.contiguous()
        Cc = Cc.contiguous()
        Ar_c = Ar_p.detach().to(torch.float32).contiguous()
        Ai_c = Ai_p.detach().to(torch.float32).contiguous()
        Tk_c = Tk_p.detach().to(torch.float32).contiguous()
        tbl = tbl.to(device=u.device, dtype=torch.int32).contiguous()
        lens = lens.to(device=u.device, dtype=torch.int32).contiguous()
        y = torch.empty(2, B, L, D, device=u.device, dtype=torch.float32)
        BN = triton.next_power_of_2(max(N, 2))
        _ray_infer_kernel[(B, triton.cdiv(D, BD), 2 * R)](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y, tbl, lens,
            D, N, n_rot, R, LMAX, W,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *y.stride(),
            BD=BD, BN=BN, FAST=False, ROT=True, num_warps=SCAN_WARPS, num_stages=SCAN_STAGES,
        )
        ctx.save_for_backward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens)
        ctx.n_rot = n_rot
        ctx.in_dtypes = (delta.dtype, u.dtype, Bc.dtype, Cc.dtype, Ar_p.dtype, Ai_p.dtype, Tk_p.dtype)
        return y

    @staticmethod
    def backward(ctx, dy):
        delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens = ctx.saved_tensors
        B, L, D = u.shape
        G, R, LMAX = tbl.shape
        W = D // G
        BD = _ray_block(W)
        N = Bc.shape[-1]
        BN = triton.next_power_of_2(max(N, 2))
        NG = triton.cdiv(D, BD)
        dev = u.device
        dy = dy.contiguous()
        # every entry below is written by exactly one program (no zero fill needed)
        dd = torch.empty_like(dy)
        du = torch.empty_like(dy)
        dBp = torch.empty(2, NG, B, L, N, device=dev, dtype=torch.float32)
        dCp = torch.empty(2, NG, B, L, N, device=dev, dtype=torch.float32)
        dArp = torch.empty(2, B, *Ar_c.shape, device=dev, dtype=torch.float32)
        dAip = torch.empty(2, B, *Ai_c.shape, device=dev, dtype=torch.float32)
        dTkp = torch.empty(2, B, *Tk_c.shape, device=dev, dtype=torch.float32)
        hscr = torch.empty(2, B, NG, LMAX, BD, BN, device=dev, dtype=torch.float32)
        _ray_bwd_kernel[(B, NG, 2)](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, dy, tbl, lens,
            hscr, dd, du, dBp, dCp, dArp, dAip, dTkp,
            B, D, N, ctx.n_rot, R, LMAX, W, NG,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *dy.stride(), *dBp.stride(), dArp.stride(0), dArp.stride(1),
            BD=BD, BN=BN, num_warps=SCAN_WARPS, num_stages=SCAN_STAGES,
        )
        td, tu, tb, tc, tar, tai, ttk = ctx.in_dtypes
        return (dd.sum(0).to(td), du.sum(0).to(tu), dBp.sum((0, 1)).to(tb), dCp.sum((0, 1)).to(tc),
                dArp.sum((0, 1)).to(tar), dAip.sum((0, 1)).to(tai), dTkp.sum((0, 1)).to(ttk), None, None, None)



class _RayScan2Fn(torch.autograd.Function):
    """_RayScanFn with the K1 / K2 kernels -> y (B, L, D) fp32 = _RayScanFn's y[0] + y[1] (no u*D skip).

    Forward = _ray_infer2_kernel (exact, with rotation; the same bits as _ray_infer_kernel's y[0] + y[1]); backward =
    _ray_bwd2_kernel (_ray_bwd_kernel's arithmetic, states in registers; dy is the same for both directions). One
    launch per run of groups (model.ray_runs). Launch configs: CM_RAY2_BD / CM_RAY2_WARPS forward,
    CM_RAY2_BWD_BD / CM_RAY2_BWD_WARPS backward (default: the old backward's block and SCAN_WARPS)."""

    @staticmethod
    def forward(ctx, delta, u, Bc, Cc, Ar_p, Ai_p, Tk_p, tbl, lens, n_rot, runs):
        D = u.shape[-1]
        G = tbl.shape[0]
        W = D // G
        assert W * G == D, (D, G)
        BD = RAY2_BD
        while W % BD:
            BD //= 2
        delta = delta.contiguous()
        u = u.contiguous()
        Bc = Bc.contiguous()
        Cc = Cc.contiguous()
        Ar_c = Ar_p.detach().to(torch.float32).contiguous()
        Ai_c = Ai_p.detach().to(torch.float32).contiguous()
        Tk_c = Tk_p.detach().to(torch.float32).contiguous()
        tbl = tbl.to(device=u.device, dtype=torch.int32).contiguous()
        lens = lens.to(device=u.device, dtype=torch.int32).contiguous()
        y = _ray2_forward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, runs, n_rot, False, True, None, None, BD,
                          RAY2_WARPS)
        ctx.save_for_backward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens)
        ctx.n_rot, ctx.runs = n_rot, runs
        ctx.in_dtypes = (delta.dtype, u.dtype, Bc.dtype, Cc.dtype, Ar_p.dtype, Ai_p.dtype, Tk_p.dtype)
        return y

    @staticmethod
    def backward(ctx, dy):
        delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens = ctx.saved_tensors
        dd, du, dBp, dCp, dArp, dAip, dTkp = _ray2_backward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, ctx.runs,
                                                            ctx.n_rot, dy.contiguous(), 0)
        td, tu, tb, tc, tar, tai, ttk = ctx.in_dtypes
        return (dd.sum(0).to(td), du.sum(0).to(tu), dBp.sum((0, 1)).to(tb), dCp.sum((0, 1)).to(tc),
                dArp.sum((0, 1)).to(tar), dAip.sum((0, 1)).to(tai), dTkp.sum((0, 1)).to(ttk),
                None, None, None, None)


RAY2_BWD_BD = int(os.environ.get("CM_RAY2_BWD_BD", "0"))        # 0 = _ray_block(W), the old backward's block
RAY2_BWD_WARPS = int(os.environ.get("CM_RAY2_BWD_WARPS", "0"))  # 0 = SCAN_WARPS


def _ray2_backward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, runs, n_rot, dy, s_yr, bd=None, warps=None):
    """_ray_bwd2_kernel over the runs -> the old backward's partials: dd, du (2, B, L, D), dB / dC (2, NG, B, L, N),
    eigenvalue partials (2, B, D, N). dy (B, L, D) with s_yr = 0 (one gradient for both directions), or
    (2, B, L, D) with s_yr = dy.stride(0)."""
    B, L, D = u.shape
    G, R, LT = tbl.shape
    W = D // G
    BD = bd or RAY2_BWD_BD or _ray_block(W)
    while W % BD:
        BD //= 2
    assert BD >= 8, f"channel group width {W} needs a block of >= 8 channels"
    N = Bc.shape[-1]
    BN = triton.next_power_of_2(max(N, 2))
    NG = triton.cdiv(D, BD)
    dev = u.device
    # every entry below is written by exactly one program (no zero fill needed)
    dd = torch.empty(2, B, L, D, device=dev, dtype=torch.float32)
    du = torch.empty(2, B, L, D, device=dev, dtype=torch.float32)
    dBp = torch.empty(2, NG, B, L, N, device=dev, dtype=torch.float32)
    dCp = torch.empty(2, NG, B, L, N, device=dev, dtype=torch.float32)
    dArp = torch.empty(2, B, *Ar_c.shape, device=dev, dtype=torch.float32)
    dAip = torch.empty(2, B, *Ai_c.shape, device=dev, dtype=torch.float32)
    dTkp = torch.empty(2, B, *Tk_c.shape, device=dev, dtype=torch.float32)
    sy = dy.stride()[-3:]
    for c0, c1, S, Lr in runs:
        assert c0 % W == 0 and c1 % W == 0 and S <= R and Lr <= LT, (c0, c1, S, Lr, W, R, LT)
        _ray_bwd2_kernel[(B, (c1 - c0) // BD, 2)](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, dy, tbl, lens,
            dd, du, dBp, dCp, dArp, dAip, dTkp,
            D, N, n_rot, R, LT, W, c0, S,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), s_yr, *sy, *dd.stride(), *dBp.stride(), dArp.stride(0), dArp.stride(1),
            LM=triton.next_power_of_2(Lr), BD=BD, BN=BN, num_warps=warps or RAY2_BWD_WARPS or SCAN_WARPS,
            num_stages=1,
        )
    return dd, du, dBp, dCp, dArp, dAip, dTkp


class _RayScanResetFn(torch.autograd.Function):
    """_RayScanFn with the hard-reset kernels and two more inputs, occ (B, L) and rc (D,) (no gradient).

    Same output as _RayScanFn: y (2, B, L, D) fp32 without the u*D skip. Forward = _ray_infer_reset_kernel;
    backward = _ray_bwd_reset_kernel (analytic, recomputing each ray's states with the reset gate)."""

    @staticmethod
    def forward(ctx, delta, u, Bc, Cc, Ar_p, Ai_p, Tk_p, tbl, lens, n_rot, occ, rc):
        B, L, D = u.shape
        G, R, LMAX = tbl.shape
        W = D // G
        assert W * G == D, (D, G)
        BD = _ray_block(W)
        N = Bc.shape[-1]
        delta = delta.contiguous()
        u = u.contiguous()
        Bc = Bc.contiguous()
        Cc = Cc.contiguous()
        Ar_c = Ar_p.detach().to(torch.float32).contiguous()
        Ai_c = Ai_p.detach().to(torch.float32).contiguous()
        Tk_c = Tk_p.detach().to(torch.float32).contiguous()
        tbl = tbl.to(device=u.device, dtype=torch.int32).contiguous()
        lens = lens.to(device=u.device, dtype=torch.int32).contiguous()
        occ = occ.to(device=u.device, dtype=torch.float32).contiguous()
        rc = rc.to(device=u.device, dtype=torch.float32).contiguous()
        y = torch.empty(2, B, L, D, device=u.device, dtype=torch.float32)
        BN = triton.next_power_of_2(max(N, 2))
        _ray_infer_reset_kernel[(B, triton.cdiv(D, BD), 2 * R)](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y, tbl, lens, occ, rc,
            D, N, n_rot, R, LMAX, W,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *y.stride(), *occ.stride(),
            BD=BD, BN=BN, FAST=False, ROT=True, num_warps=SCAN_WARPS, num_stages=SCAN_STAGES,
        )
        ctx.save_for_backward(delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, occ, rc)
        ctx.n_rot = n_rot
        ctx.in_dtypes = (delta.dtype, u.dtype, Bc.dtype, Cc.dtype, Ar_p.dtype, Ai_p.dtype, Tk_p.dtype)
        return y

    @staticmethod
    def backward(ctx, dy):
        delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, tbl, lens, occ, rc = ctx.saved_tensors
        B, L, D = u.shape
        G, R, LMAX = tbl.shape
        W = D // G
        BD = _ray_block(W)
        N = Bc.shape[-1]
        BN = triton.next_power_of_2(max(N, 2))
        NG = triton.cdiv(D, BD)
        dev = u.device
        dy = dy.contiguous()
        # every entry below is written by exactly one program (no zero fill needed)
        dd = torch.empty_like(dy)
        du = torch.empty_like(dy)
        dBp = torch.empty(2, NG, B, L, N, device=dev, dtype=torch.float32)
        dCp = torch.empty(2, NG, B, L, N, device=dev, dtype=torch.float32)
        dArp = torch.empty(2, B, *Ar_c.shape, device=dev, dtype=torch.float32)
        dAip = torch.empty(2, B, *Ai_c.shape, device=dev, dtype=torch.float32)
        dTkp = torch.empty(2, B, *Tk_c.shape, device=dev, dtype=torch.float32)
        hscr = torch.empty(2, B, NG, LMAX, BD, BN, device=dev, dtype=torch.float32)
        _ray_bwd_reset_kernel[(B, NG, 2)](
            delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, dy, tbl, lens, occ, rc,
            hscr, dd, du, dBp, dCp, dArp, dAip, dTkp,
            B, D, N, ctx.n_rot, R, LMAX, W, NG,
            *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
            *Ar_c.stride(), *dy.stride(), *dBp.stride(), dArp.stride(0), dArp.stride(1), *occ.stride(),
            BD=BD, BN=BN, num_warps=SCAN_WARPS, num_stages=SCAN_STAGES,
        )
        td, tu, tb, tc, tar, tai, ttk = ctx.in_dtypes
        return (dd.sum(0).to(td), du.sum(0).to(tu), dBp.sum((0, 1)).to(tb), dCp.sum((0, 1)).to(tc),
                dArp.sum((0, 1)).to(tar), dAip.sum((0, 1)).to(tai), dTkp.sum((0, 1)).to(ttk), None, None, None, None, None)


def triton_scan_rays_train(delta, u, B_contracted, C_contracted, A_real, A_imag, track, n_rot, n_state, tbl, lens,
                           keep=None):
    """triton_scan_rays_infer's output (exact, with rotation) with an analytic backward, for training.

    Used by gm/model.py when CM_RAY_TRAIN=1. Returns y (2, B, L, D) fp32 without the u*D skip. keep: None, or
    (occ (B, L), rc (D,)) for the hard-reset version (_RayScanResetFn)."""
    D = u.shape[-1]
    dev = u.device
    if A_real is not None:
        Ar_p = F.pad(A_real, (0, n_state - A_real.shape[-1]))
        Ai_p = (F.pad(A_imag, (0, n_state - A_imag.shape[-1]))
                if A_imag is not None else torch.zeros(D, n_state, device=dev))
    else:
        Ar_p = torch.zeros(D, n_state, device=dev)
        Ai_p = torch.zeros(D, n_state, device=dev)
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(D, n_state, device=dev))
    if keep is not None:
        return _RayScanResetFn.apply(delta, u, B_contracted, C_contracted, Ar_p, Ai_p, Tk_p, tbl, lens, n_rot,
                                     keep[0], keep[1])
    return _RayScanFn.apply(delta, u, B_contracted, C_contracted, Ar_p, Ai_p, Tk_p, tbl, lens, n_rot)


def triton_scan_rays_train2(delta, u, B_contracted, C_contracted, A_real, A_imag, track, n_rot, n_state, tbl, lens,
                            runs):
    """triton_scan_rays_train's scans with the K1 / K2 kernels (_RayScan2Fn) -> y (B, L, D) fp32 = its y[0] + y[1].
    runs as triton_scan_rays_infer2's. Used by gm/model.py when CM_RAY_TRAIN2=1."""
    D = u.shape[-1]
    dev = u.device
    if A_real is not None:
        Ar_p = F.pad(A_real, (0, n_state - A_real.shape[-1]))
        Ai_p = (F.pad(A_imag, (0, n_state - A_imag.shape[-1]))
                if A_imag is not None else torch.zeros(D, n_state, device=dev))
    else:
        Ar_p = torch.zeros(D, n_state, device=dev)
        Ai_p = torch.zeros(D, n_state, device=dev)
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(D, n_state, device=dev))
    return _RayScan2Fn.apply(delta, u, B_contracted, C_contracted, Ar_p, Ai_p, Tk_p, tbl, lens, n_rot, runs)


@torch.no_grad()
def triton_scan_with_state(delta, u, B_contracted, C_contracted,
                           A_real, A_imag, track, n_rot, n_state):
    """Inference-only fused scan that also returns the kernel's chunk-boundary state checkpoints.

    The caller can rebuild the exact final recurrent state by reference-scanning only the last
    chunk (<= CHUNK tokens) instead of the whole sequence, which keeps MARS anchor re-priming fast.

    Returns: y (B,L,D) fp32 without the u*D skip (caller adds it),
             h0, dbu0 (B,D,N) fp32 = state at position `s_last`,
             s_last = start index of the final chunk.
    """
    d_inner = u.shape[-1]
    dev = u.device
    if A_real is not None:
        Ar_p = F.pad(A_real, (0, n_state - A_real.shape[-1]))
        Ai_p = (F.pad(A_imag, (0, n_state - A_imag.shape[-1]))
                if A_imag is not None else torch.zeros(d_inner, n_state, device=dev))
    else:
        Ar_p = torch.zeros(d_inner, n_state, device=dev)
        Ai_p = torch.zeros(d_inner, n_state, device=dev)
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(d_inner, n_state, device=dev))

    B, L, D = u.shape
    N = B_contracted.shape[-1]
    delta = delta.contiguous()
    u = u.contiguous()
    Bc = B_contracted.contiguous()
    Cc = C_contracted.contiguous()
    Ar_c = Ar_p.detach().to(torch.float32).contiguous()
    Ai_c = Ai_p.detach().to(torch.float32).contiguous()
    Tk_c = Tk_p.detach().to(torch.float32).contiguous()

    nch = (L + CHUNK - 1) // CHUNK
    y = torch.empty(B, L, D, device=dev, dtype=torch.float32)
    hck = torch.empty(B, nch, D, N, device=dev, dtype=torch.float32)
    dck = torch.empty(B, nch, D, N, device=dev, dtype=torch.float32)
    BD = SCAN_BD
    BN = triton.next_power_of_2(max(N, 2))
    grid = (B, triton.cdiv(D, BD))
    _fwd_kernel[grid](
        delta, u, Bc, Cc, Ar_c, Ai_c, Tk_c, y, hck, dck,
        L, D, N, n_rot,
        *delta.stride(), *u.stride(), *Bc.stride(), *Cc.stride(),
        *Ar_c.stride(), *y.stride(), *hck.stride(),
        CH=CHUNK, BD=BD, BN=BN, num_warps=SCAN_WARPS, num_stages=SCAN_STAGES,
    )
    s_last = (nch - 1) * CHUNK
    # hck[:, ci] / dck[:, ci] = state stored at the start of chunk ci
    return y, hck[:, -1], dck[:, -1], s_last


def triton_trapezoidal_scan(delta, u, B_contracted, C_contracted,
                            A_real, A_imag, track, n_rot, n_state):
    """Drop-in for the chunk loop in _selective_scan_trapezoidal.

    Returns y without the u*D skip term (the caller adds it). Pads the per-group
    eigenvalue tensors to the full state dim so one kernel covers rot+track channels.
    """
    d_inner = u.shape[-1]
    dev = u.device
    if A_real is not None:
        Ar_p = F.pad(A_real, (0, n_state - A_real.shape[-1]))
        Ai_p = (F.pad(A_imag, (0, n_state - A_imag.shape[-1]))
                if A_imag is not None else torch.zeros(d_inner, n_state, device=dev))
    else:
        Ar_p = torch.zeros(d_inner, n_state, device=dev)
        Ai_p = torch.zeros(d_inner, n_state, device=dev)
    Tk_p = (F.pad(track, (n_rot, 0))
            if track is not None else torch.zeros(d_inner, n_state, device=dev))
    return _TrapezoidalScanFn.apply(delta, u, B_contracted, C_contracted,
                                    Ar_p, Ai_p, Tk_p, n_rot)


def verify(device="cuda", thorough=True, verbose=True, phase_init=0.0):
    """Compare the Triton path with the reference PyTorch path (forward and all gradients) across shapes.

    Run on the training GPU before enabling --triton. Raises AssertionError on any mismatch.
    phase_init > 0 starts the rotation phases off zero, so the A_imag terms and their gradients
    are exercised (at phase 0 they are all 0).
    """
    assert HAS_TRITON, "triton/CUDA not available"
    import mamba as M
    from mamba import Mamba, MambaConfig

    torch.manual_seed(0)
    vocab = 500
    cfgs = [dict(d_model=32, n_layer=2, d_state=12, n_track_state=4, mimo_p=2),
            dict(d_model=48, n_layer=2, d_state=16, n_track_state=0, mimo_p=2)]
    if thorough:
        cfgs.append(dict(d_model=512, n_layer=2, d_state=64, n_track_state=16, mimo_p=4))
    lens = (1, 31, 32, 33, 70, 107, 160) if thorough else (33, 70)

    for kw in cfgs:
        for bidir in (False, True):
            # The reference uses the scan-checkpointed path: bit-identical to the
            # raw chunk path and memory-bounded, so the big config fits on an 8 GB card.
            ref = Mamba(MambaConfig(vocab_size=vocab, bidirectional=bidir,
                                    scan_checkpoint=True, use_triton_scan=False,
                                    phase_init=phase_init, **kw)).to(device)
            tri = Mamba(MambaConfig(vocab_size=vocab, bidirectional=bidir,
                                    scan_checkpoint=False, use_triton_scan=True,
                                    phase_init=phase_init, **kw)).to(device)
            tri.load_state_dict(ref.state_dict())
            for L in lens:
                ids = torch.randint(0, vocab, (3, L), device=device)
                ref.train(); tri.train()
                yr = ref(ids); yt = tri(ids)
                fd = (yr - yt).abs().max().item()
                assert fd < 2e-3, f"forward mismatch {fd:.2e} cfg={kw} L={L} bidir={bidir}"
                yr.pow(2).mean().backward()
                yt.pow(2).mean().backward()
                gd = 0.0
                for pr, pt in zip(ref.parameters(), tri.parameters()):
                    if pr.grad is not None and pt.grad is not None:
                        denom = pr.grad.abs().max().clamp(min=1.0)
                        gd = max(gd, ((pr.grad - pt.grad).abs().max() / denom).item())
                assert gd < 2e-3, f"grad mismatch {gd:.2e} cfg={kw} L={L} bidir={bidir}"
                if phase_init:
                    # the phase gradients are ~1e-7 (second order in delta), far under the clamp(min=1)
                    # scale above: check them relative to their own size
                    gp = 0.0
                    for (nm, pr), pt in zip(ref.named_parameters(), tri.parameters()):
                        if "A_phase" in nm and pr.grad is not None:
                            if pr.grad.abs().max() < 1e-20:              # L = 1: exactly 0 (no carried state)
                                assert pt.grad.abs().max() < 1e-12, f"A_phase grad {pt.grad.abs().max():.1e} != 0 L={L}"
                                continue
                            gp = max(gp, ((pr.grad - pt.grad).abs().max() / pr.grad.abs().max()).item())
                    assert gp < 1e-2, f"A_phase grad mismatch {gp:.2e} (relative) cfg={kw} L={L} bidir={bidir}"
                # State/prime path (MARS anchor re-priming): the triton+tail
                # reconstruction must match the reference (y, h, dBu_last).
                with torch.no_grad():
                    xs = torch.randn(2, L, kw["d_model"], device=device)
                    mr = ref.layers[0]["mixer"]
                    mt = tri.layers[0]["mixer"]
                    yr2, (hr, dr) = mr.forward_with_state(xs)
                    yt2, (ht, dt) = mt.forward_with_state(xs)
                    sd = max((yr2 - yt2).abs().max().item(),
                             (hr - ht).abs().max().item(),
                             (dr - dt).abs().max().item())
                assert sd < 2e-3, f"prime/state mismatch {sd:.2e} cfg={kw} L={L}"
                if verbose:
                    print(f"  ok cfg(d={kw['d_model']},N={kw['d_state']},"
                          f"trk={kw['n_track_state']}) L={L} bidir={int(bidir)} "
                          f"| fwd {fd:.1e} grad {gd:.1e} state {sd:.1e}")
                # Free this case's graphs/grads before the next one piles on.
                del yr, yt
                ref.zero_grad(set_to_none=True)
                tri.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            del ref, tri
            torch.cuda.empty_cache()
    if verbose:
        print("TRITON SCAN VERIFIED: forward + gradients match the reference path.")
    return True


def _bench_config(B=256, L=107, d_inner=1024, N=32, n_rot=16, iters=20):
    """Time fwd+bwd of one scan call at real training shapes. Returns ms/iter."""
    import time
    torch.manual_seed(0)
    dev = "cuda"
    # bf16 inputs, as autocast training feeds the kernel; it upcasts to fp32 internally
    bf = torch.bfloat16
    delta = torch.rand(B, L, d_inner, device=dev, dtype=bf, requires_grad=True)
    u = torch.randn(B, L, d_inner, device=dev, dtype=bf, requires_grad=True)
    Bc = torch.randn(B, L, N, device=dev, dtype=bf, requires_grad=True)
    Cc = torch.randn(B, L, N, device=dev, dtype=bf, requires_grad=True)
    Ar = (-torch.rand(d_inner, n_rot, device=dev)).requires_grad_()
    Ai = torch.randn(d_inner, n_rot, device=dev, requires_grad=True)
    Tk = torch.randn(d_inner, N - n_rot, device=dev, requires_grad=True)

    def run():
        y = triton_trapezoidal_scan(delta, u, Bc, Cc, Ar, Ai, Tk, n_rot, N)
        y.pow(2).mean().backward()
        for t in (delta, u, Bc, Cc, Ar, Ai, Tk):
            t.grad = None

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        run()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def bench_sweep(batch=256):
    """Sweep the launch config at real training shapes and re-verify under the fastest one.

    Prints a ranked table; every config computes the same math. Run on the training GPU:
        python3 triton_scan.py bench
    """
    assert HAS_TRITON, "triton/CUDA not available"
    global SCAN_BD, SCAN_WARPS, CHUNK, SCAN_STAGES
    rows = []
    print(f"bench: B={batch} L=107 d_inner=1024 N=32 bf16-in (fwd+bwd per scan call)")
    # sweep around BD=16 / warps=4, plus the pipelining depth (num_stages)
    for bd in (8, 16, 32):
        for w in (2, 4):
            for ch in (8, 16, 32):
                for st in (1, 2, 3, 5):
                    SCAN_BD, SCAN_WARPS, CHUNK, SCAN_STAGES = bd, w, ch, st
                    try:
                        ms = _bench_config(B=batch)
                        rows.append((ms, bd, w, ch, st))
                        print(f"  BD={bd:<3} warps={w} CHUNK={ch:<3} stages={st} "
                              f"-> {ms:7.2f} ms")
                    except Exception as e:
                        print(f"  BD={bd:<3} warps={w} CHUNK={ch:<3} stages={st} "
                              f"-> FAILED ({type(e).__name__})")
    rows.sort()
    ms, bd, w, ch, st = rows[0]
    print("\n  BEST:", f"BD={bd} warps={w} CHUNK={ch} stages={st} at {ms:.2f} ms")
    SCAN_BD, SCAN_WARPS, CHUNK, SCAN_STAGES = bd, w, ch, st
    print("  re-verifying correctness under the winning config...")
    verify(thorough=True, verbose=False)
    print("  VERIFIED. Launch training with:")
    print(f"    CM_SCAN_BD={bd} CM_SCAN_WARPS={w} CM_SCAN_CHUNK={ch} "
          f"CM_SCAN_STAGES={st} python3 train.py ...")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        bench_sweep()
    else:
        verify()

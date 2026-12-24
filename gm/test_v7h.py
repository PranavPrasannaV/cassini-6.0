"""Tests for V7 H (gm/V7_PLAN.md, 2026-10-26): true MIMO in grouped_mamba (mimo_mix with mimo_p P > 1): channel d's state reads
the input through B~_d = sum_p mimo_s[d, p] B_p and is read out through C~_d = sum_q mimo_c[d, q] C_q (model._grouped_bc, P x P
per-group scans).

    python test_v7h.py          # CPU: 1-4 below
    python test_v7h.py --gpu    # CUDA: the fused per-group ray op == the reference (outputs, gradients); compiled train steps
    python test_v7h.py --gpu --quick   # CUDA: the equality checks only (GPU 1)

1. mimo_mix at init (mimo_s = mimo_c = 1) == the summed mimo_p model with the same weights (outputs; the shared weights'
   gradients): the anchor, mimo_mix starts as the network it replaces
2. random mimo_s / mimo_c == an explicit fp64 recurrence with a per-channel B~ / C~ (rank P), along every ray, both
   directions, alone and with bc_groups 8 / rope_pairs / n_track (outputs; gradients incl. mimo_s, mimo_c, x_proj, rope_omega)
3. MambaGM with mimo_mix: finite outputs, every gradient finite, mimo_s / mimo_c gradients nonzero
4. guards: mimo_mix with mimo_p 1, or without a ray scan mode, refused
"""
import os, sys, time

import torch
import torch.nn.functional as F
import torch._dynamo  # noqa: F401  (at the top, as in test_rays.py)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M  # noqa: E402
from mamba import MambaConfig, Mamba3Block  # noqa: E402


def rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def xk_groups(d_inner):
    fam = M.ray_families()
    spec = [fam[n] for n in M.LINE_FAMILIES + M.KNIGHT_FAMILIES]
    w = d_inner // len(spec)
    return [(j * w, (j + 1) * w, *M.ray_layout(r)) for j, r in enumerate(spec)]


def block(P=2, mix=True, G=1, K=0, T=0, d=64, n=16, dev="cpu", seed=1, rand_mix=True):
    torch.manual_seed(seed)
    cfg = MambaConfig(d_model=d, n_layer=4, d_state=n, expand=1, mimo_p=P, bidirectional=True, n_track_state=T,
                      vocab_size=8, use_triton_scan=dev == "cuda", bc_groups=G, rope_pairs=K, mimo_mix=mix)
    b = Mamba3Block(cfg)
    with torch.no_grad():
        b.A_log_mag.add_(torch.empty_like(b.A_log_mag).uniform_(-0.7, 0.3))
        b.D.uniform_(0.5, 1.5)
        b.dt_proj.bias.uniform_(-2, 0)
        for p in (b.in_proj.weight, b.x_proj.weight, b.out_proj.weight):
            p.normal_(0, 0.2)
        b.x_proj.bias.normal_(0, 0.2)
        if K:
            b.rope_proj.weight.normal_(0, 0.3)
            b.rope_proj.bias.uniform_(-1, 1)
            b.rope_omega.mul_(torch.empty_like(b.rope_omega).uniform_(0.6, 1.4))
        if T:
            b.track_theta.normal_(0, 1.0)
        if mix and rand_mix:
            b.mimo_s.normal_(0, 1.0)
            b.mimo_c.normal_(0, 1.0)
    return b.to(dev)


def explicit(b, x, groups):
    """grouped_mamba's output by the definition, fp64: per-channel B~ / C~ (rank P mixes), complex pairs for the rotated
    states, real decay / tracking states, ray by ray, both directions."""
    cfg = b.config
    K, T, Pn = cfg.rope_pairs, cfg.n_track_state, cfg.mimo_p
    xb, z = b.in_proj(x).chunk(2, -1)
    xb = F.silu(xb)
    delta, Bm, Cm = b._ssm_proj(xb)                                   # (B, L, [G,] N, P)
    Bm, Cm = Bm.double(), Cm.double()
    s = b.mimo_s.double() if cfg.mimo_mix else torch.ones(cfg.d_inner, Pn, dtype=torch.float64)
    c = b.mimo_c.double() if cfg.mimo_mix else torch.ones(cfg.d_inner, Pn, dtype=torch.float64)
    Ar = b._compute_A()[0].double()
    trk = torch.tanh(b.track_theta.double()) if T else None
    if K:
        pair = (Ar[:, 0:2 * K:2] + Ar[:, 1:2 * K:2]) / 2
        step = F.softplus(b.rope_proj(xb).double())
        om = b.rope_omega.double()
    u, dl = xb.double(), delta.double()
    Bn = u.shape[0]
    ys = []
    for j, (c0, c1, idx, S, Lr, where) in enumerate(groups):
        gs = j if cfg.bc_groups > 1 else 0
        bj = Bm[:, :, j] if cfg.bc_groups > 1 else Bm                 # (B, 64, N, P)
        cj = Cm[:, :, j] if cfg.bc_groups > 1 else Cm
        bt = torch.einsum("blnp,dp->bldn", bj, s[c0:c1])               # (B, 64, W, N): channel d's own B~
        ct = torch.einsum("blnp,dp->bldn", cj, c[c0:c1])
        acc = [0.0] * 64
        lay = idx.view(S, Lr)
        for r in range(S):
            ray = [int(q) for q in lay[r] if q < 64]
            for fwd in (True, False):
                hr = hc = pr = pc = None
                prev = None
                for sq in (ray if fwd else ray[::-1]):
                    d = dl[:, sq, c0:c1].unsqueeze(-1)
                    uu = u[:, sq, c0:c1].unsqueeze(-1)
                    g = torch.exp(d * Ar[c0:c1, 2 * K:].unsqueeze(0))
                    if T:
                        g = torch.cat([g, trk[c0:c1].unsqueeze(0).expand(Bn, -1, -1)], -1)
                    dbu = d * bt[:, sq, :, 2 * K:] * uu
                    hr = 0.5 * dbu if hr is None else g * hr + 0.5 * dbu + 0.5 * g * pr
                    pr = dbu
                    yv = (ct[:, sq, :, 2 * K:] * hr).sum(-1)
                    if K:
                        if fwd:
                            th = step[:, sq, gs]
                        else:
                            th = -step[:, prev, gs] if prev is not None else torch.zeros_like(step[:, sq, gs])
                        rot = torch.exp(1j * (th.unsqueeze(-1) * om[gs]))
                        gc = torch.exp(d * pair[c0:c1].unsqueeze(0)) * rot.unsqueeze(1)
                        bz = torch.complex(bt[:, sq, :, 0:2 * K:2], bt[:, sq, :, 1:2 * K:2])
                        dbc = d * bz * uu
                        hc = 0.5 * dbc if hc is None else gc * hc + 0.5 * dbc + 0.5 * gc * pc
                        pc = dbc
                        cz = torch.complex(ct[:, sq, :, 0:2 * K:2], ct[:, sq, :, 1:2 * K:2])
                        yv = yv + (cz.conj() * hc).real.sum(-1)
                    acc[sq] = acc[sq] + yv
                    prev = sq
        ys.append(torch.stack(acc, 1))
    y = torch.cat(ys, -1) + u * b.D.double()
    return b.out_proj(y * F.silu(z.double()))


def check_anchor():
    worst = gw = 0.0
    for P, G, K in ((2, 1, 0), (4, 8, 3)):
        bm = block(P=P, mix=True, G=G, K=K, rand_mix=False).double()
        bs = block(P=P, mix=False, G=G, K=K).double()
        with torch.no_grad():
            sd = {k: v for k, v in bm.state_dict().items() if not k.startswith("mimo_")}
            bs.load_state_dict(sd)
        g = xk_groups(bm.config.d_inner)
        torch.manual_seed(2)
        x = torch.randn(3, 64, 64, dtype=torch.float64)
        y1, y2 = M.grouped_mamba(bm, x, g), M.grouped_mamba(bs, x, g)
        w = torch.randn_like(y1)
        (y1 * w).sum().backward(); (y2 * w).sum().backward()
        worst = max(worst, rel(y1, y2))
        p2 = dict(bs.named_parameters())
        gw = max(gw, max(rel(p.grad, p2[k].grad) for k, p in bm.named_parameters() if not k.startswith("mimo_")
                         and p.grad is not None))
    assert worst < 1e-6 and gw < 1e-5, (worst, gw)
    print(f"1. mimo_mix at init == the summed mimo_p model (P 2; P 4 with bc_groups 8 and rope): output {worst:.1e}, "
          f"gradients {gw:.1e}, relative")


def check_explicit():
    worst_y = worst_g = 0.0
    for P, G, K, T in ((2, 1, 0, 0), (2, 8, 0, 0), (3, 1, 4, 0), (2, 8, 3, 2)):
        b = block(P=P, G=G, K=K, T=T).double()
        g = xk_groups(b.config.d_inner)
        torch.manual_seed(3)
        x = torch.randn(2, 64, 64, dtype=torch.float64, requires_grad=True)
        y = M.grouped_mamba(b, x, g)
        ye = explicit(b, x, g)
        params = [x, b.mimo_s, b.mimo_c, b.x_proj.weight, b.A_log_mag, b.in_proj.weight]
        if K:
            params += [b.rope_omega, b.rope_proj.weight]
        if T:
            params.append(b.track_theta)
        w = torch.randn_like(y)
        g1 = torch.autograd.grad((y * w).sum(), params)
        g2 = torch.autograd.grad((ye * w).sum(), params)
        ry, rg = rel(y, ye), max(rel(p, q) for p, q in zip(g1, g2))
        print(f"   P {P} G {G} K {K} T {T}: output {ry:.1e}, gradients {rg:.1e}")
        worst_y, worst_g = max(worst_y, ry), max(worst_g, rg)
    assert worst_y < 2e-5 and worst_g < 2e-4, (worst_y, worst_g)
    print(f"2. mimo_mix == the explicit fp64 per-channel rank-P recurrence, both directions (output {worst_y:.1e}, "
          f"gradients {worst_g:.1e}, relative)")


def check_model():
    base = dict(d_model=64, n_layer=2, d_state=16, expand=1, mimo_p=2, mlp_mult=1.0, d_head=32, scan_mode="xknight")
    torch.manual_seed(0)
    m0 = M.MambaGM(M.GMConfig(**base))
    torch.manual_seed(0)
    m = M.MambaGM(M.GMConfig(**base, mimo_mix=True))
    g = torch.Generator().manual_seed(1)
    pieces = torch.randint(0, 13, (3, 64), generator=g); glob = torch.rand(3, 15, generator=g)
    ep = torch.full((3,), 64)
    out = m(pieces, glob, ep)
    with torch.no_grad():
        out0 = m0(pieces, glob, ep)
    r0 = max(rel(a, b) for a, b in zip(out, out0))
    assert all(torch.isfinite(t).all() for t in out) and r0 < 1e-5, r0
    sum(t.float().pow(2).mean() for t in out).backward()
    bad = [k for k, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, bad
    zero = [k for k, p in m.named_parameters() if k.endswith(("mimo_s", "mimo_c"))
            and (p.grad is None or float(p.grad.abs().max()) == 0.0)]
    assert not zero, zero
    blk = m.layers[0].mamba
    assert float((blk.mimo_s - 1).abs().max()) == 0.0 and float((blk.mimo_c - 1).abs().max()) == 0.0
    n0, n1 = sum(p.numel() for p in m0.parameters()), sum(p.numel() for p in m.parameters())
    print(f"3. MambaGM mimo_p 2 + mimo_mix: == the summed model at init (rel {r0:.1e}), finite gradients, mimo_s / mimo_c "
          f"learn; parameters {n0:,} -> {n1:,}")


def check_guards():
    base = dict(d_model=64, n_layer=2, d_state=16, expand=1, mlp_mult=1.0, d_head=32)
    for kw in (dict(scan_mode="xknight", mimo_p=1, mimo_mix=True), dict(scan_mode="seq", mimo_p=2, mimo_mix=True)):
        try:
            M.MambaGM(M.GMConfig(**base, **kw))
        except AssertionError:
            continue
        raise AssertionError(f"accepted {kw}")
    print("4. guards refuse mimo_mix with mimo_p 1 and without a ray scan mode")


def gpu(speed=True):
    dev = "cuda"
    ok = True
    for P, G, K, T in ((2, 1, 0, 0), (2, 8, 0, 0), (2, 8, 4, 2), (4, 1, 0, 0)):
        b = block(P=P, G=G, K=K, T=T, d=128, dev=dev)
        g = xk_groups(b.config.d_inner)
        rt = tuple(t.to(dev) for t in M.ray_tables([(idx, S, Lr) for _, _, idx, S, Lr, _ in g]))
        g = [(c0, c1, idx.to(dev), S, Lr, wh.to(dev)) for c0, c1, idx, S, Lr, wh in g]
        torch.manual_seed(7)
        x = torch.randn(64, 64, 128, device=dev, requires_grad=True)
        outs = {}
        for arm, tri, fused in (("fused", True, True), ("grouped", True, False), ("ref", False, False)):
            b.config.use_triton_scan = tri
            M.RAY_TRAIN = fused
            y = M.grouped_mamba(b, x, g, rt=rt)
            if arm == "fused":
                w = torch.randn_like(y)
            outs[arm] = (y.detach(), torch.autograd.grad((y * w).sum(), [x] + list(b.parameters()), allow_unused=True))
        M.RAY_TRAIN = False
        b.config.use_triton_scan = True
        yf, gf = outs["fused"]
        row = {}
        for ref in ("grouped", "ref"):
            yr, gr = outs[ref]
            row[ref] = (rel(yf, yr), max(rel(p, q) for p, q in zip(gf, gr) if p is not None and q is not None))
        ok = ok and all(v[0] < 1e-4 and v[1] < 1e-3 for v in row.values())
        print(f"GPU 1. P {P} G {G} K {K} T {T}: fused vs grouped Triton {row['grouped'][0]:.1e} / {row['grouped'][1]:.1e}, "
              f"vs reference {row['ref'][0]:.1e} / {row['ref'][1]:.1e} (output / gradients, relative)", flush=True)
    print(f"GPU 1. {'OK' if ok else 'FAIL'}", flush=True)
    if not speed:
        return ok
    M.RAY_TRAIN = True
    base = dict(d_model=512, n_layer=12, d_state=16, expand=1, mlp_mult=1.0, use_triton_scan=True, scan_mode="xknight")
    sp = {}
    for arm, kw in (("ctrl", dict(mimo_p=1)), ("sum2", dict(mimo_p=2)), ("mimo2", dict(mimo_p=2, mimo_mix=True)),
                    ("mimo2_g8", dict(mimo_p=2, mimo_mix=True, bc_groups=8))):
        m = opt = fwd = None
        try:
            torch.manual_seed(5)
            m = M.MambaGM(M.GMConfig(**base, **kw)).to(dev)
            opt = torch.optim.AdamW(m.parameters(), 1e-4)
            torch._dynamo.reset()
            fwd = torch.compile(m)
            pieces = torch.randint(0, 13, (512, 64), device=dev); glob = torch.rand(512, 15, device=dev)
            ep = torch.full((512,), 64, device=dev)
            losses = []
            for i in range(12):
                if i == 6:
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pol, q, v = fwd(pieces, glob, ep)
                    loss = pol.float().logsumexp(-1).mean() + v.float().mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(float(loss))
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 6
            sp[arm] = 512 / dt
            fin = all(t == t and abs(t) < 1e9 for t in losses)
            ok = ok and fin
            print(f"GPU 2. {arm:8s} compiled train step {dt * 1e3:7.1f} ms ({512 / dt:,.0f} pos/s, "
                  f"{sp[arm] / sp.get('ctrl', sp[arm]):.2f}x ctrl), loss {losses[0]:.4f} -> {losses[-1]:.4f}"
                  f"{'' if fin else ' NOT FINITE'}", flush=True)
        except Exception as e:
            ok = False
            print(f"GPU 2. {arm} FAILED: {type(e).__name__}: {str(e)[:400]}", flush=True)
        del m, opt, fwd
        torch.cuda.empty_cache()
    M.RAY_TRAIN = False
    print("GPU", "ALL OK" if ok else "FAIL", flush=True)
    return ok


def main():
    if "--gpu" in sys.argv:
        sys.exit(0 if gpu(speed="--quick" not in sys.argv) else 1)
    check_anchor()
    check_explicit()
    check_model()
    check_guards()
    print("ALL OK")


if __name__ == "__main__":
    main()

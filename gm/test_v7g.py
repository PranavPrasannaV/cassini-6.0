"""Tests for V7 G (gm/V7_PLAN.md, 2026-10-26): grouped_mamba with one B/C set per scan channel group (bc_groups), Mamba-3's
complex state as data-dependent RoPE on B/C (rope_pairs) and tracking states (n_track); model._grouped_bc.

    python test_v7g.py          # CPU: 1-4 below
    python test_v7g.py --gpu    # CUDA: the fused per-group ray op == the reference (outputs, gradients); compiled train steps
    python test_v7g.py --gpu --quick   # CUDA: the equality checks only (GPU 1)

1. bc_groups 8 whose eight B/C row blocks all equal bc_groups 1's == bc_groups 1: outputs, the shared weights' gradients, and
   bc_groups 1's B/C row gradients == the sum of the eight blocks' (the chain rule through the copies)
2. rope_pairs == an explicit fp64 complex recurrence along every ray of every group, both directions: pair k of the first
   2K states is the complex state h = h_re + i h_im with b = B_2k + i B_2k+1, y += Re(conj(c) h), decay exp(delta x the pair's
   mean A) times the step rotation exp(+i w s_t) forwards and exp(-i w s_t+1) backwards (s = softplus(rope_proj(x)) of the
   square entered / left); outputs and gradients (x, rope_omega, rope_proj, x_proj, A_log_mag, track_theta), for bc_groups
   1 and 8, n_track 0 and 2; and the same recurrence with w = 0 differs (the rotation is live)
3. MambaGM with bc_groups 8, rope_pairs 4, n_track 2: finite outputs, every gradient finite, the new parameters' nonzero
4. GMConfig guards: bc_groups not 1 / the group count, rope_pairs without a ray scan mode or with phase_init, all refused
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


def block(G=1, K=0, T=0, d=64, n=16, dev="cpu", seed=1, RB=0.0):
    torch.manual_seed(seed)
    cfg = MambaConfig(d_model=d, n_layer=4, d_state=n, expand=1, mimo_p=1, bidirectional=True, n_track_state=T,
                      vocab_size=8, use_triton_scan=dev == "cuda", bc_groups=G, rope_pairs=K, rope_bound=RB)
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
    return b.to(dev)


def explicit(b, x, groups, omega_zero=False):
    """grouped_mamba's output by the definition: complex pairs + real decay / tracking states, ray by ray, fp64."""
    cfg = b.config
    K, T = cfg.rope_pairs, cfg.n_track_state
    xb, z = b.in_proj(x).chunk(2, -1)
    xb = F.silu(xb)
    delta, Bm, Cm = b._ssm_proj(xb)
    Bc, Cc = Bm.sum(-1).double(), Cm.sum(-1).double()
    Ar = b._compute_A()[0].double()                                   # (D, n_rot)
    trk = torch.tanh(b.track_theta.double()) if T else None
    if K:
        pair = (Ar[:, 0:2 * K:2] + Ar[:, 1:2 * K:2]) / 2               # (D, K)
        zr = b.rope_proj(xb).double()                                 # (B, 64, bc_groups)
        step = cfg.rope_bound / (1.0 + torch.exp(-zr)) if cfg.rope_bound else F.softplus(zr)
        om = b.rope_omega.double() * (0.0 if omega_zero else 1.0)
    u, dl = xb.double(), delta.double()
    Bn = u.shape[0]
    ys = []
    for j, (c0, c1, idx, S, Lr, where) in enumerate(groups):
        gs = j if cfg.bc_groups > 1 else 0
        bj = Bc[:, :, j] if cfg.bc_groups > 1 else Bc
        cj = Cc[:, :, j] if cfg.bc_groups > 1 else Cc
        acc = [0.0] * 64
        lay = idx.view(S, Lr)
        for r in range(S):
            ray = [int(s) for s in lay[r] if s < 64]
            for fwd in (True, False):
                hr = hc = pr = pc = None
                prev = None
                for sq in (ray if fwd else ray[::-1]):
                    d = dl[:, sq, c0:c1].unsqueeze(-1)                  # (B, W, 1)
                    uu = u[:, sq, c0:c1].unsqueeze(-1)
                    g = torch.exp(d * Ar[c0:c1, 2 * K:].unsqueeze(0))
                    if T:
                        g = torch.cat([g, trk[c0:c1].unsqueeze(0).expand(Bn, -1, -1)], -1)
                    dbu = d * bj[:, sq, 2 * K:].unsqueeze(1) * uu
                    hr = 0.5 * dbu if hr is None else g * hr + 0.5 * dbu + 0.5 * g * pr
                    pr = dbu
                    yv = (cj[:, sq, 2 * K:].unsqueeze(1) * hr).sum(-1)
                    if K:
                        if fwd:
                            th = step[:, sq, gs]
                        else:
                            th = -step[:, prev, gs] if prev is not None else torch.zeros_like(step[:, sq, gs])
                        rot = torch.exp(1j * (th.unsqueeze(-1) * om[gs]))                     # (B, K)
                        gc = torch.exp(d * pair[c0:c1].unsqueeze(0)) * rot.unsqueeze(1)        # (B, W, K)
                        bz = torch.complex(bj[:, sq, 0:2 * K:2], bj[:, sq, 1:2 * K:2]).unsqueeze(1)
                        dbc = d * bz * uu
                        hc = 0.5 * dbc if hc is None else gc * hc + 0.5 * dbc + 0.5 * gc * pc
                        pc = dbc
                        cz = torch.complex(cj[:, sq, 0:2 * K:2], cj[:, sq, 1:2 * K:2]).unsqueeze(1)
                        yv = yv + (cz.conj() * hc).real.sum(-1)
                    acc[sq] = acc[sq] + yv
                    prev = sq
        ys.append(torch.stack(acc, 1))
    y = torch.cat(ys, -1) + u * b.D.double()
    return b.out_proj(y * F.silu(z.double()))


def check_bc_groups():
    b1 = block(G=1).double()
    b8 = block(G=8).double()
    n, dt = b1.config.d_state, b1.config.dt_rank
    with torch.no_grad():
        for (k, p1), (_, p8) in zip(b1.named_parameters(), b8.named_parameters()):
            if k.startswith("x_proj."):
                w = p1.data
                p8.copy_(torch.cat([w[:dt], w[dt:dt + n].repeat(8, *([1] * (w.dim() - 1))),
                                    w[dt + n:].repeat(8, *([1] * (w.dim() - 1)))], 0))
            else:
                p8.copy_(p1)
    g = xk_groups(b1.config.d_inner)
    torch.manual_seed(2)
    x = torch.randn(3, 64, 64, dtype=torch.float64)
    y1, y8 = M.grouped_mamba(b1, x, g), M.grouped_mamba(b8, x, g)
    w = torch.randn_like(y1)
    (y1 * w).sum().backward(); (y8 * w).sum().backward()
    gw = 0.0
    for (k, p1), (_, p8) in zip(b1.named_parameters(), b8.named_parameters()):
        if k.startswith("x_proj."):
            q = p8.grad
            q = torch.cat([q[:dt], q[dt:dt + 8 * n].view(8, n, *q.shape[1:]).sum(0),
                           q[dt + 8 * n:].view(8, n, *q.shape[1:]).sum(0)], 0)
            gw = max(gw, rel(q, p1.grad))
        elif p1.grad is not None:
            gw = max(gw, rel(p8.grad, p1.grad))
    ry = rel(y8, y1)
    assert ry < 1e-6 and gw < 1e-6, (ry, gw)
    print(f"1. bc_groups 8 with equal row blocks == bc_groups 1 (output {ry:.1e}, gradients {gw:.1e}, relative)")


def check_rope():
    worst_y = worst_g = 0.0
    live = 1.0
    for G, K, T, RB in ((1, 4, 0, 0.0), (8, 4, 0, 0.0), (8, 3, 2, 0.0), (1, 7, 2, 0.0), (1, 4, 0, 2.0), (8, 4, 2, 2.0)):
        b = block(G=G, K=K, T=T, RB=RB).double()
        g = xk_groups(b.config.d_inner)
        torch.manual_seed(3)
        x = torch.randn(2, 64, 64, dtype=torch.float64, requires_grad=True)
        y = M.grouped_mamba(b, x, g)
        ye = explicit(b, x, g)
        params = [x, b.rope_omega, b.rope_proj.weight, b.rope_proj.bias, b.x_proj.weight, b.A_log_mag, b.in_proj.weight]
        if T:
            params.append(b.track_theta)
        w = torch.randn_like(y)
        g1 = torch.autograd.grad((y * w).sum(), params)
        g2 = torch.autograd.grad((ye * w).sum(), params)
        ry = rel(y, ye)
        rg = max(rel(p, q) for p, q in zip(g1, g2))
        with torch.no_grad():
            live = min(live, rel(explicit(b, x, g, omega_zero=True), ye))
        print(f"   G {G} K {K} T {T} rope_bound {RB}: output {ry:.1e}, gradients {rg:.1e}; w = 0 differs by {live:.1e}")
        worst_y, worst_g = max(worst_y, ry), max(worst_g, rg)
    assert worst_y < 2e-5 and worst_g < 2e-4 and live > 1e-2, (worst_y, worst_g, live)
    print(f"2. rope_pairs == the explicit fp64 complex recurrence, both directions (output {worst_y:.1e}, "
          f"gradients {worst_g:.1e}, relative; the block's recurrence and rotation run in fp32)")


def check_model():
    base = dict(d_model=64, n_layer=2, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0, d_head=32, scan_mode="xknight")
    torch.manual_seed(0)
    m0 = M.MambaGM(M.GMConfig(**base))
    torch.manual_seed(0)
    m = M.MambaGM(M.GMConfig(**base, bc_groups=8, rope_pairs=4, n_track=2))
    g = torch.Generator().manual_seed(1)
    pieces = torch.randint(0, 13, (3, 64), generator=g); glob = torch.rand(3, 15, generator=g)
    ep = torch.full((3,), 64)
    out = m(pieces, glob, ep)
    assert all(torch.isfinite(t).all() for t in out)
    sum(t.float().pow(2).mean() for t in out).backward()
    names = {k for k, _ in m.named_parameters()}
    assert any(k.endswith("rope_omega") for k in names) and any(k.endswith("track_theta") for k in names)
    bad = [k for k, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, bad
    zero = [k for k, p in m.named_parameters() if k.rsplit(".", 2)[-2:][0] in ("rope_proj",) or
            k.endswith(("rope_omega", "track_theta"))]
    zero = [k for k in zero if dict(m.named_parameters())[k].grad is None or
            float(dict(m.named_parameters())[k].grad.abs().max()) == 0.0]
    assert not zero, zero
    blk = m.layers[0].mamba
    assert float(blk.rope_proj.weight.abs().max()) == 0.0 and abs(float(F.softplus(blk.rope_proj.bias)[0]) - 1.0) < 1e-6
    torch.manual_seed(0)
    mb = M.MambaGM(M.GMConfig(**base, rope_pairs=4, rope_bound=2.0))
    bb = mb.layers[0].mamba
    assert float(bb.rope_proj.bias.abs().max()) == 0.0, "rope_bound 2: bias 0 (2 sigmoid(0) = 1)"
    with torch.no_grad():
        bb.rope_proj.weight.normal_(0, 30.0)                          # a huge learned step: the bound must hold
    caps = []
    h = bb.rope_proj.register_forward_hook(lambda mod, i, o: caps.append(o.detach()))
    mb(pieces, glob, ep)
    h.remove()
    st = 2.0 * torch.sigmoid(caps[0])
    assert float(st.max()) <= 2.0 and float(st.min()) >= 0.0 and float(caps[0].abs().max()) > 10.0
    n0, n1 = sum(p.numel() for p in m0.parameters()), sum(p.numel() for p in m.parameters())
    print(f"3. MambaGM bc_groups 8 + rope_pairs 4 + n_track 2: finite outputs and gradients, rope / track parameters "
          f"learn (nonzero gradients); rope step 1 at init; parameters {n0:,} -> {n1:,}")


def check_guards():
    base = dict(d_model=64, n_layer=2, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0, d_head=32)
    for kw in (dict(scan_mode="xknight", bc_groups=3), dict(scan_mode="seq", rope_pairs=2),
               dict(scan_mode="xknight", rope_pairs=2, phase_init=0.5), dict(scan_mode="xknight", rope_pairs=9),
               dict(scan_mode="xknight", rope_bound=2.0), dict(scan_mode="xknight", rope_pairs=2, rope_bound=0.5)):
        try:
            M.MambaGM(M.GMConfig(**base, **kw))
        except AssertionError:
            continue
        raise AssertionError(f"accepted {kw}")
    print("4. GMConfig guards refuse bc_groups 3, rope without a ray scan mode, rope with phase_init, too many pairs, "
          "rope_bound without rope_pairs or <= 1")


def gpu(speed=True):
    dev = "cuda"
    worst = {}
    for G, K, T, RB in ((8, 0, 0, 0.0), (1, 4, 0, 0.0), (8, 4, 0, 0.0), (8, 4, 2, 0.0), (1, 0, 4, 0.0), (1, 4, 0, 2.0)):
        b = block(G=G, K=K, T=T, d=128, dev=dev, RB=RB)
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
        worst[(G, K, T, RB)] = row
        print(f"GPU 1. G {G} K {K} T {T} rope_bound {RB}: fused vs grouped Triton {row['grouped'][0]:.1e} / {row['grouped'][1]:.1e}, "
              f"vs reference {row['ref'][0]:.1e} / {row['ref'][1]:.1e} (output / gradients, relative)", flush=True)
    ok = all(r[k][0] < 1e-4 and r[k][1] < 1e-3 for r in worst.values() for k in r)
    print(f"GPU 1. {'OK' if ok else 'FAIL'}", flush=True)
    if not speed:
        return ok
    # compiled train steps at the screen's size (d512 L12 xknight, batch 512, bf16 autocast, CM_RAY_TRAIN as --ray-train)
    M.RAY_TRAIN = True
    base = dict(d_model=512, n_layer=12, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0, use_triton_scan=True,
                scan_mode="xknight")
    speed = {}
    for arm, kw in (("ctrl", {}), ("bcg", dict(bc_groups=8)), ("rot", dict(rope_pairs=4)),
                    ("rotb", dict(rope_pairs=4, rope_bound=2.0)), ("trk", dict(n_track=4)),
                    ("bcb", dict(bc_bias=True)), ("all", dict(bc_groups=8, rope_pairs=4, n_track=4))):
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
            speed[arm] = 512 / dt
            fin = all(map(lambda t: t == t and abs(t) < 1e9, losses))
            ok = ok and fin
            print(f"GPU 2. {arm:5s} compiled train step {dt * 1e3:7.1f} ms ({512 / dt:,.0f} pos/s, "
                  f"{speed[arm] / speed.get('ctrl', speed[arm]):.2f}x ctrl), loss {losses[0]:.4f} -> {losses[-1]:.4f}"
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
    check_bc_groups()
    check_rope()
    check_model()
    check_guards()
    print("ALL OK")


if __name__ == "__main__":
    main()

"""test_v7hy.py: the V7 hybrid features (V7_PLAN 2026-10-27, round V7Y), HP (par_layers) and HB (los_bias).

    python test_v7hy.py          # CPU: templates == brute force; HB starts as the plain model; HP's block, groups, init;
                                 # gradients reach every new parameter; guards
    python test_v7hy.py --gpu [--quick]  # CUDA (--quick: part 1 only): HP's parallel block, fused ray op == grouped Triton == reference at its widths;
                                 # compiled bf16 train steps (d512 L12, batch 512) and batch-64 inference latency of the
                                 # V7Y arms (attention control, HE, HP, HB, the Mamba control)
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import model as M  # noqa: E402

BASE = dict(d_model=64, n_layer=4, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0, d_head=32, scan_mode="xknight",
            attn_layers="all", attn_heads=4)


def rel(a, b):
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-30))


def boards(n, seed):
    g = torch.Generator().manual_seed(seed)
    p = torch.randint(1, 13, (n, 64), generator=g)
    dens = torch.rand(n, 1, generator=g) * 0.9 + 0.05            # 5% .. 95% of the squares occupied
    return torch.where(torch.rand(n, 64, generator=g) < dens, p, torch.zeros_like(p))


def brute(pieces):
    """The templates by walking each ray in Python."""
    B = pieces.shape[0]
    T = torch.zeros(B, M.LOS_K, 64, 64)
    for b in range(B):
        occ = pieces[b].tolist()
        for i in range(64):
            for d, (df, dr) in enumerate(M.LOS_DIRS):
                f, r = i % 8 + df, i // 8 + dr
                blocked = False
                while 0 <= f < 8 and 0 <= r < 8 and not blocked:
                    j = 8 * r + f
                    T[b, d, i, j] = 1.0
                    if occ[j]:
                        T[b, 8 + d, i, j] = 1.0
                        blocked = True
                    f, r = f + df, r + dr
    return T


def check_templates():
    tbl = M.los_table()
    E = M.los_onehot(tbl)
    for seed in (1, 2, 3):
        p = boards(6, seed)
        got = M.los_templates(p, tbl, E)
        want = brute(p)
        assert torch.equal(got, want), (seed, (got - want).abs().sum())
    empty = M.los_templates(torch.zeros(1, 64, dtype=torch.long), tbl, E)[0]
    # empty board: a rook / bishop sees 14 / 7..13 squares; total visible pairs = 8 directions' ray pairs; no hits
    assert int(empty[8:].sum()) == 0 and int(empty[:8].sum()) == sum(int((tbl[i, d] < 64).sum()) for i in range(64)
                                                                        for d in range(8))
    full = M.los_templates(torch.ones(1, 64, dtype=torch.long), tbl, E)[0]
    assert torch.equal(full[:8], full[8:]) and int(full[:8].sum()) == sum(int((tbl[i, d] < 64).any()) for i in range(64)
                                                                           for d in range(8))
    print("1. line-of-sight templates == brute-force ray walk (18 random boards, densities 5-95%), empty and full boards")


def model(**kw):
    torch.manual_seed(0)
    return M.MambaGM(M.GMConfig(**{**BASE, **kw}))


def run(m, seed=1, n=4):
    p = boards(n, seed); g = torch.Generator().manual_seed(seed + 10)
    return m(p, torch.rand(n, 15, generator=g), torch.full((n,), 64), extras=True)


def loss(o):
    return sum(t.float().pow(2).mean() for t in o.values() if torch.is_tensor(t) and t.is_floating_point())


def check_hb():
    a, b = model(), model(los_bias=True)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {f"layers.{i}.attn.los_w" for i in range(4)}, set(sb) ^ set(sa)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    oa, ob = run(a), run(b)
    assert all(torch.allclose(oa[k], ob[k], atol=1e-6) for k in oa), "zero-init HB must start as the plain model"
    loss(ob).backward()
    gw = [b.layers[i].attn.los_w.grad for i in range(4)]
    assert all(g is not None and g.abs().sum() > 0 and torch.isfinite(g).all() for g in gw)
    with torch.no_grad():                          # a non-zero weight moves the logits of exactly the template pairs
        b.layers[0].attn.los_w[0, 3] = 5.0
    oc = run(b)
    assert not torch.allclose(oc["pol"], ob["pol"])
    print("2. HB: same parameters + los_w (zero), starts == the plain model, los_w gets finite non-zero gradients, "
          "a set weight changes the outputs")


def check_hp():
    m = model(par_layers="2,3", par_width=32)
    for i, layer in enumerate(m.layers):
        if i in (2, 3):
            pm = layer.pmamba
            assert pm is not None and pm.config.d_inner == 32, i
            assert layer.groups[-1][1] == 32 and len(layer.groups) == 8, layer.groups
            assert pm.in_proj.in_features == 64 and pm.out_proj.out_features == 64
        else:
            assert layer.pmamba is None
    o = run(m)
    loss(o).backward()
    for i in (2, 3):
        gs = [(n, p.grad) for n, p in m.layers[i].pmamba.named_parameters()]
        assert all(g is not None and torch.isfinite(g).all() for _, g in gs), [n for n, g in gs if g is None]
        assert sum(float(g.abs().sum()) for _, g in gs) > 0
    # the branch adds exactly the grouped scan of the layer's normed, FiLMed input
    layer = m.layers[2]
    x = torch.randn(3, 64, 64)
    h = layer.norm1(x)
    s, b = layer.film(h.mean(1, keepdim=True)).chunk(2, dim=-1)
    h = h * (1 + s) + b
    want = layer.attn(h, layer._agen[0]) + M.grouped_mamba(
        layer.pmamba, h, [(c0, c1, getattr(layer, f"g_idx{j}"), S, Lr, getattr(layer, f"g_where{j}"))
                          for j, (c0, c1, S, Lr) in enumerate(layer.groups)], rt=(layer.ray_tbl, layer.ray_len))
    want = x + want
    want = want + layer.mlp(layer.norm2(want))
    assert torch.allclose(layer(x, m.agen), want, atol=1e-6)
    print("3. HP: parallel blocks only on par_layers, d_inner = par_width, 8 xknight groups at that width, "
          "layer == attention + the grouped scan, finite non-zero gradients")


def check_guards():
    for kw in (dict(par_layers="1", attn_layers="2,3"), dict(par_layers="1", scan_mode="seq"),
               dict(los_bias=True, attn_layers="")):
        try:
            model(**kw)
        except AssertionError:
            continue
        raise SystemExit(f"guard missing for {kw}")
    print("4. guards refuse par_layers on a non-attention layer or without a ray scan mode, los_bias without attention")


def gpu(speed=True):
    dev = "cuda"
    ok = True
    for w in (128, 256):                       # HP's widths: xknight groups of w / 8 channels
        m = M.MambaGM(M.GMConfig(d_model=512, n_layer=2, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0,
                                 scan_mode="xknight", attn_layers="all", attn_heads=16, par_layers="0,1", par_width=w,
                                 use_triton_scan=True)).to(dev)
        layer = m.layers[1]
        g = [(c0, c1, getattr(layer, f"g_idx{j}"), S, Lr, getattr(layer, f"g_where{j}"))
             for j, (c0, c1, S, Lr) in enumerate(layer.groups)]
        torch.manual_seed(7)
        x = torch.randn(64, 64, 512, device=dev, requires_grad=True)
        outs = {}
        for arm, tri, fused in (("fused", True, True), ("grouped", True, False), ("ref", False, False)):
            layer.pmamba.config.use_triton_scan = tri
            M.RAY_TRAIN = fused
            y = M.grouped_mamba(layer.pmamba, x, g, rt=(layer.ray_tbl, layer.ray_len))
            if arm == "fused":
                wt = torch.randn_like(y)
            outs[arm] = (y.detach(), torch.autograd.grad((y * wt).sum(), [x] + list(layer.pmamba.parameters())))
        M.RAY_TRAIN = False
        layer.pmamba.config.use_triton_scan = True
        yf, gf = outs["fused"]
        for ref in ("grouped", "ref"):
            yr, gr = outs[ref]
            e = (rel(yf, yr), max(rel(p, q) for p, q in zip(gf, gr)))
            ok = ok and e[0] < 1e-4 and e[1] < 1e-3
            print(f"GPU 1. HP width {w}: fused vs {ref} {e[0]:.1e} / {e[1]:.1e} (output / gradients, relative)", flush=True)
        # the ray inference kernel (the engine's path) on the branch
        import mamba as MB
        with torch.no_grad():
            y0 = M.grouped_mamba(layer.pmamba, x, g, rt=(layer.ray_tbl, layer.ray_len))
            old = MB.INFER_SCAN
            MB.INFER_SCAN = "1"
            try:
                y1 = M.grouped_mamba(layer.pmamba, x, g, rt=(layer.ray_tbl, layer.ray_len))
            finally:
                MB.INFER_SCAN = old
        e = rel(y1, y0)
        ok = ok and e < 1e-4
        print(f"GPU 1. HP width {w}: ray inference kernel vs training path {e:.1e} (output, relative)", flush=True)
        del m, layer, x, outs
        torch.cuda.empty_cache()
    print(f"GPU 1. {'OK' if ok else 'FAIL'}", flush=True)
    if not speed:
        return ok
    M.RAY_TRAIN = True
    base = dict(d_model=512, n_layer=12, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0, use_triton_scan=True,
                scan_mode="xknight")
    A = dict(attn_layers="all", attn_heads=16)
    arms = (("attn", A), ("he", dict(attn_layers=",".join(map(str, range(1, 12))), attn_heads=16)),
            ("hp", dict(A, par_layers="6,7,8,9,10,11")), ("hb", dict(A, los_bias=True)), ("mamba", {}))
    sp, lat = {}, {}
    for arm, kw in arms:
        m = opt = fwd = None
        try:
            torch.manual_seed(5)
            m = M.MambaGM(M.GMConfig(**base, **kw)).to(dev)
            opt = torch.optim.AdamW(m.parameters(), 1e-4)
            torch._dynamo.reset()
            fwd = torch.compile(m)
            pieces = boards(512, 3).to(dev); glob = torch.rand(512, 15, device=dev)
            ep = torch.full((512,), 64, device=dev)
            losses = []
            for i in range(12):
                if i == 6:
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pol, q, v = fwd(pieces, glob, ep)
                    ls = pol.float().logsumexp(-1).mean() + v.float().mean()
                opt.zero_grad(); ls.backward(); opt.step()
                losses.append(float(ls))
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 6
            sp[arm] = 512 / dt
            fin = all(t == t and abs(t) < 1e9 for t in losses)
            ok = ok and fin
            # batch-64 inference, eager, bf16 autocast, no grad (the engine runs it as a CUDA graph, compile off)
            m.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p64, g64, e64 = pieces[:64], glob[:64], ep[:64]
                for _ in range(5):
                    m(p64, g64, e64)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                for _ in range(20):
                    m(p64, g64, e64)
                torch.cuda.synchronize()
            lat[arm] = (time.perf_counter() - t1) / 20 * 1e3
            print(f"GPU 2. {arm:5s} compiled train step {dt * 1e3:7.1f} ms ({sp[arm]:,.0f} pos/s, "
                  f"{sp[arm] / sp.get('attn', sp[arm]):.2f}x attn), eager b64 forward {lat[arm]:.2f} ms "
                  f"({lat[arm] / lat.get('attn', lat[arm]):.2f}x attn), loss {losses[0]:.4f} -> {losses[-1]:.4f}"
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
    check_templates()
    check_hb()
    check_hp()
    check_guards()
    print("ALL OK")


if __name__ == "__main__":
    main()

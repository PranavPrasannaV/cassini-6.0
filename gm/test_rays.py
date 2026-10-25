"""Tests for the ray-split scans in model.py (scan_mode).

    python test_rays.py [OLD_MODEL_PY]     # CPU: all checks (OLD_MODEL_PY = a model.py without scan_mode)
    python test_rays.py --gpu              # CUDA: Triton path == reference path, speed per mode
    python test_rays.py --gpu-train        # CUDA: CM_RAY_TRAIN's fused ray op == grouped (bits, grads), speed

1. every family covers the 64 squares once, steps by its vector, rays are maximal; the line
   families concatenated are scan_orders()
2. the grouped machinery with whole-order layouts == Mamba3Block on the permuted board
   (also split into channel groups)
3. ray mode == the block run on each ray alone (output and gradients): an exact reset
4. a change on one square moves only the outputs on its ray
5. MambaGM in every mode: same parameter count, finite outputs and gradients; scan_mode "seq"
   == OLD_MODEL_PY (same weights, same outputs, bit for bit)
"""
import importlib.util, os, sys, time

import torch
import torch._dynamo  # at the top: an `import torch...` inside a function makes `torch` local there

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M  # noqa: E402
from mamba import MambaConfig, Mamba3Block  # noqa: E402

VEC = {"rank": [(1, 0)], "file": [(0, 1)], "diag": [(1, 1)], "anti": [(-1, 1)],
       "n+1+2": [(1, 2)], "n+2+1": [(2, 1)], "n-1+2": [(-1, 2)], "n-2+1": [(-2, 1)]}


def block(d=64, n=8, track=0, dev="cpu"):
    torch.manual_seed(1)
    cfg = MambaConfig(d_model=d, n_layer=4, d_state=n, expand=1, mimo_p=2, bidirectional=True,
                      n_track_state=track, vocab_size=8, use_triton_scan=dev == "cuda")
    b = Mamba3Block(cfg).to(dev)
    with torch.no_grad():
        b.A_phase.uniform_(-1.0, 1.0)
        b.D.uniform_(0.5, 1.5)
        b.dt_proj.bias.uniform_(-2, 0)
        for p in (b.in_proj.weight, b.x_proj.weight, b.out_proj.weight):
            p.normal_(0, 0.2)
    return b


def rel(a, b):
    """max |a - b| relative to max |b|"""
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def groups(spec, d_inner):
    w = d_inner // len(spec)
    return [(j * w, (j + 1) * w, *M.ray_layout(r)) for j, r in enumerate(spec)]


def check_families():
    fam, orders = M.ray_families(), M.scan_orders()
    for name, rays in fam.items():
        sq = sorted(s for r in rays for s in r)
        assert sq == list(range(64)), name
        (df, dr), = VEC[name]
        for r in rays:
            for a, b in zip(r, r[1:]):
                assert (b % 8 - a % 8, b // 8 - a // 8) == (df, dr), (name, r)
            f0, r0 = r[0] % 8 - df, r[0] // 8 - dr
            f1, r1 = r[-1] % 8 + df, r[-1] // 8 + dr
            assert not (0 <= f0 < 8 and 0 <= r0 < 8) and not (0 <= f1 < 8 and 0 <= r1 < 8), (name, r)
    for k, n in enumerate(M.LINE_FAMILIES):
        assert sum(fam[n], []) == orders[k], n
    lens = {n: sorted(len(r) for r in fam[n]) for n in fam}
    print("1. families: 64 squares each, exact vectors, maximal rays; line families concatenated "
          "= scan_orders(); rays per family:", {n: len(fam[n]) for n in fam})
    return lens


def check_machinery(b):
    torch.manual_seed(2)
    x = torch.randn(3, 64, b.config.d_model, dtype=torch.float64)
    b = b.double()
    D = b.config.d_inner
    worst = 0.0
    for o in M.scan_orders():
        ref = b(x[:, o])[:, torch.argsort(torch.tensor(o))]
        for k in (1, 2, 4):
            got = M.grouped_mamba(b, x, groups([[o]] * k, D))
            worst = max(worst, rel(got, ref))
    assert worst < 1e-6, worst
    print(f"2. whole-order layouts == Mamba3Block on the permuted board, 1/2/4 channel groups "
          f"(max relative diff {worst:.1e}; the block's recurrence runs in fp32)")
    return b


def check_rays(b):
    torch.manual_seed(3)
    fam = M.ray_families()
    D = b.config.d_inner
    worst = gworst = 0.0
    for name, rays in fam.items():
        x = torch.randn(2, 64, b.config.d_model, dtype=torch.float64, requires_grad=True)
        got = M.grouped_mamba(b, x, groups([rays], D))
        ref = torch.zeros_like(got)
        for r in rays:
            ref[:, r] = b(x[:, r])
        worst = max(worst, rel(got, ref))
        w = torch.randn_like(got)
        g1 = torch.autograd.grad((got * w).sum(), [x] + list(b.parameters()))
        g2 = torch.autograd.grad((ref * w).sum(), [x] + list(b.parameters()))
        gworst = max(gworst, max(rel(p, q) for p, q in zip(g1, g2)))
    assert worst < 1e-6 and gworst < 1e-5, (worst, gworst)
    print(f"3. ray mode == the block on each ray alone, all 8 families (output {worst:.1e}, "
          f"gradients {gworst:.1e}, relative): the state resets exactly at every ray end, both directions")

    x = torch.randn(1, 64, b.config.d_model, dtype=torch.float64)
    for name in ("diag", "n+1+2"):
        rays = fam[name]
        base = M.grouped_mamba(b, x, groups([rays], D))
        for s in (0, 27, 63):
            x2 = x.clone(); x2[0, s] += 1.0
            moved = (M.grouped_mamba(b, x2, groups([rays], D)) - base).abs().amax(-1)[0] > 0
            ray = next(r for r in rays if s in r)
            assert set(torch.nonzero(moved).squeeze(1).tolist()) == set(ray), (name, s)
    print("4. a change on one square moves exactly the outputs on its own ray (diag, knight)")


def check_models(old_path):
    cfg = dict(d_model=64, n_layer=4, d_state=8, expand=2, mimo_p=2, d_head=16)
    torch.manual_seed(4)
    pieces = torch.randint(0, 13, (3, 64)); glob = torch.rand(3, 15); ep = torch.full((3,), 64)
    counts = {}
    for mode in M.SCAN_MODES:
        torch.manual_seed(5)
        m = M.MambaGM(M.GMConfig(**cfg, scan_mode=mode))
        counts[mode] = sum(p.numel() for p in m.parameters())
        pol, q, v = m(pieces, glob, ep)
        (pol.float().logsumexp(-1).sum() + v.sum()).backward()
        assert all(torch.isfinite(t).all() for t in (pol, q, v))
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        if mode == "seq":
            seq_out = (pol, q, v)
        else:
            assert (pol - seq_out[0]).abs().max() > 0, f"{mode} gives the seq network"
    assert len(set(counts.values())) == 1, counts
    print(f"5a. MambaGM in {len(M.SCAN_MODES)} modes: {counts['seq']} parameters each, finite "
          "outputs and gradients, every mode a different function")
    if old_path:
        spec = importlib.util.spec_from_file_location("model_old", old_path)
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        torch.manual_seed(5)
        mo = old.MambaGM(old.GMConfig(**cfg))
        torch.manual_seed(5)
        mn = M.MambaGM(M.GMConfig(**cfg))
        assert mo.state_dict().keys() == mn.state_dict().keys()
        assert all(torch.equal(a, b) for a, b in zip(mo.state_dict().values(), mn.state_dict().values()))
        mo.eval(); mn.eval()
        with torch.no_grad():
            for x, y in zip(mo(pieces, glob, ep), mn(pieces, glob, ep)):
                assert torch.equal(x, y)
        print("5b. scan_mode seq == model.py before E1: same init, same state_dict keys, outputs "
              "identical bit for bit")


def gpu():
    dev = "cuda"
    b = block(d=128, n=16, dev=dev)
    fam = M.ray_families()
    torch.manual_seed(6)
    D = b.config.d_inner
    worst = gw = 0.0
    for spec in ([fam["rank"]], [fam["diag"]], [fam[n] for n in M.LINE_FAMILIES + M.KNIGHT_FAMILIES],
                 [[o] for o in M.scan_orders()]):
        x = torch.randn(64, 64, 128, device=dev, requires_grad=True)
        g = groups(spec, D)
        b.config.use_triton_scan = True
        y1 = M.grouped_mamba(b, x, g); w = torch.randn_like(y1)
        g1 = torch.autograd.grad((y1 * w).sum(), [x] + list(b.parameters()))
        b.config.use_triton_scan = False
        y2 = M.grouped_mamba(b, x, g)
        g2 = torch.autograd.grad((y2 * w).sum(), [x] + list(b.parameters()))
        worst = max(worst, float((y1 - y2).abs().max() / y2.abs().max()))
        gw = max(gw, max(float((p - q).abs().max() / q.abs().max().clamp_min(1e-6)) for p, q in zip(g1, g2)))
    b.config.use_triton_scan = True
    assert worst < 1e-4 and gw < 1e-3, (worst, gw)
    print(f"GPU 1. Triton grouped scan == reference (relative: output {worst:.1e}, gradients {gw:.1e})")
    for mode in M.SCAN_MODES:
        m = M.MambaGM(M.GMConfig(d_model=512, n_layer=12, d_state=16, expand=1, use_triton_scan=True,
                                 scan_mode=mode)).to(dev)
        opt = torch.optim.AdamW(m.parameters(), 1e-4)
        pieces = torch.randint(0, 13, (512, 64), device=dev); glob = torch.rand(512, 15, device=dev)
        ep = torch.full((512,), 64, device=dev)
        for i in range(8):
            if i == 3:
                torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pol, q, v = m(pieces, glob, ep)
                loss = pol.float().logsumexp(-1).mean() + v.float().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 5
        print(f"GPU 2. {mode:8s} d512 L12 batch 512 train step {dt * 1e3:7.1f} ms ({512 / dt:,.0f} pos/s, eager)")
    print("GPU ALL OK")


def gpu_train(sd=None, cfg0=None):
    """Check the CM_RAY_TRAIN fused ray training op against grouped_mamba's own Triton path (and the torch
    reference) on blocks with rotation and track lanes, then MambaGM loss and gradients with it on vs off, then
    train-step speed. Returns a dict of the measurements (probe_mn.py's raytrain part stores it)."""
    dev = "cuda"
    res = {"block": [], "model": {}, "speed": {}}
    fam = M.ray_families()
    specs = {"rank": [fam["rank"]], "diag": [fam["diag"]], "xrays": [fam[n] for n in M.LINE_FAMILIES],
             "xknight": [fam[n] for n in M.LINE_FAMILIES + M.KNIGHT_FAMILIES]}
    worst_y = worst_g = 0.0
    for track in (0, 4):
        b = block(d=128, n=16, track=track, dev=dev)
        D = b.config.d_inner
        for name, spec in specs.items():
            g = groups(spec, D)
            rt = M.ray_tables([(idx, S, Lr) for _, _, idx, S, Lr, _ in g])
            torch.manual_seed(7)
            x = torch.randn(64, 64, 128, device=dev, requires_grad=True)
            outs = {}
            for arm, tri, fused in (("fused", True, True), ("grouped", True, False), ("ref", False, False)):
                b.config.use_triton_scan = tri
                M.RAY_TRAIN = fused
                y = M.grouped_mamba(b, x, g, rt=rt)
                if arm == "fused":
                    w = torch.randn_like(y)
                gr = torch.autograd.grad((y * w).sum(), [x] + list(b.parameters()), allow_unused=True)
                outs[arm] = (y.detach(), gr)
            M.RAY_TRAIN = False
            b.config.use_triton_scan = True
            yf, gf = outs["fused"]
            row = {"spec": name, "track": track}
            for ref in ("grouped", "ref"):
                yr, gref = outs[ref]
                row[f"y_bitwise_{ref}"] = float((yf == yr).float().mean())
                row[f"y_rel_{ref}"] = float((yf - yr).abs().max() / yr.abs().max())
                rels = [float((p - q).abs().max() / q.abs().max().clamp_min(1e-6))
                        for p, q in zip(gf, gref) if p is not None and q is not None]
                row[f"g_rel_{ref}"] = max(rels)
            worst_y = max(worst_y, row["y_rel_grouped"])
            worst_g = max(worst_g, row["g_rel_grouped"])
            res["block"].append(row)
            print("raytrain block", row, flush=True)
    res["worst_y_rel"], res["worst_g_rel"] = worst_y, worst_g
    ok = worst_y < 1e-6 and worst_g < 1e-4
    print(f"GPU T1. fused ray training op vs grouped Triton: output rel {worst_y:.1e}, gradients rel {worst_g:.1e}"
          f" -> {'OK' if ok else 'FAIL'}", flush=True)
    # MambaGM: the same weights in xknight mode, CM_RAY_TRAIN on vs off: loss bits and gradient agreement
    torch.manual_seed(3)
    if cfg0 is not None:     # the checkpoint's own architecture, its weights in xknight mode (same parameters)
        m = M.MambaGM(M.GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False,
                                    "scan_mode": "xknight"})).to(dev)
        print("model weights:", m.load_state_dict(sd), flush=True)
    else:
        m = M.MambaGM(M.GMConfig(d_model=512, n_layer=12, d_state=16, expand=1, use_triton_scan=True,
                                 scan_mode="xknight")).to(dev)
    pieces = torch.randint(0, 13, (128, 64), device=dev); glob = torch.rand(128, 15, device=dev)
    ep = torch.full((128,), 64, device=dev)
    lg = {}
    for fused in (True, False):
        M.RAY_TRAIN = fused
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pol, q, v = m(pieces, glob, ep)
            loss = pol.float().logsumexp(-1).mean() + v.float().mean() + q.float().square().mean()
        loss.backward()
        lg[fused] = (float(loss), {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None})
    M.RAY_TRAIN = False
    gr = [float((lg[True][1][k] - g0).abs().max() / g0.abs().max().clamp_min(1e-6)) for k, g0 in lg[False][1].items()]
    res["model"] = {"loss_fused": lg[True][0], "loss_grouped": lg[False][0], "loss_equal": lg[True][0] == lg[False][0],
                    "grad_rel_max": max(gr), "grad_rel_median": sorted(gr)[len(gr) // 2], "n_grads": len(gr)}
    print("GPU T2. MambaGM xknight", res["model"], flush=True)
    del m
    torch.cuda.empty_cache()
    # train-step speed: seq vs xknight grouped vs xknight fused, at a small size and the evaluator's size
    for tag, kw, bs in (("d512L12", dict(d_model=512, n_layer=12, d_state=16, expand=1), 512),
                        ("d768L16", dict(d_model=768, n_layer=16, d_state=16, expand=1), 256)):
        for mode, fused in (("seq", False), ("xrays", True), ("xknight", False), ("xknight", True)):
            for comp in (False, True):   # train.py compiles the model unless --no-compile
                M.RAY_TRAIN = fused
                key = f"{tag} {mode}{' fused' if fused else ''}{' compiled' if comp else ''}"
                m = opt = fwd = None
                try:
                    torch.manual_seed(5)
                    m = M.MambaGM(M.GMConfig(**kw, use_triton_scan=True, scan_mode=mode)).to(dev)
                    opt = torch.optim.AdamW(m.parameters(), 1e-4)
                    if comp:
                        torch._dynamo.reset()
                        fwd = torch.compile(m)
                    else:
                        fwd = m
                    pieces = torch.randint(0, 13, (bs, 64), device=dev); glob = torch.rand(bs, 15, device=dev)
                    ep = torch.full((bs,), 64, device=dev)
                    losses = []
                    for i in range(10):
                        if i == 4:
                            torch.cuda.synchronize(); t0 = time.perf_counter()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pol, q, v = fwd(pieces, glob, ep)
                            loss = pol.float().logsumexp(-1).mean() + v.float().mean()
                        opt.zero_grad(); loss.backward(); opt.step()
                        losses.append(float(loss))
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) / 6
                    res["speed"][key] = round(dt * 1e3, 2)
                    res.setdefault("losses", {})[key] = [round(x, 6) for x in losses]
                    print(f"GPU T3. {key:33s} batch {bs} train step {dt * 1e3:7.1f} ms ({bs / dt:,.0f} pos/s) "
                          f"loss {losses[0]:.5f} -> {losses[-1]:.5f}", flush=True)
                except Exception as e:
                    res["speed"][key] = f"failed: {type(e).__name__}: {str(e)[:300]}"
                    print("GPU T3.", key, res["speed"][key], flush=True)
                del m, opt, fwd
                torch.cuda.empty_cache()
    M.RAY_TRAIN = False
    print("GPU TRAIN", "OK" if ok else "FAIL", flush=True)
    res["ok"] = ok
    return res


def main():
    if "--gpu-train" in sys.argv:
        gpu_train()
        return
    if "--gpu" in sys.argv:
        gpu()
        return
    check_families()
    b = check_machinery(block())
    check_rays(b)
    b2 = block(track=2).double()
    check_rays(b2)
    check_models(sys.argv[1] if len(sys.argv) > 1 else "")
    print("ALL OK")


if __name__ == "__main__":
    main()

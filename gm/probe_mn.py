"""Probes of the evaluator's inference scan modes on one GPU. Each part in --parts fills one section of the JSON.

norot     is the norot kernel bit-identical to exact (it only drops a cos(0) = 1 factor), and does torch.compile
          change that (the zero-phase check is data-dependent Python)?
            1. kernel: triton_scan_bidir_infer on the real model's first-layer inputs, rot=True vs
               rot=False (and fast): bitwise share, max |diff|
            2. eager network (no compile) on 512 positions: exact vs norot vs fast, every output
            3. compiled network (the engine's torch.compile default): the same comparison
cost      forward time per batch of each scan mode at the evaluator's size (the checkpoint's config, random
          weights; scan_mode swapped), batch 16 / 64, eager and compiled
rays      the fused ray inference kernel vs grouped_mamba, with the checkpoint's weights in each scan mode
batch, prof, tune, det, wdiff, wsel, fused, featcost, raytrain: see the part_* functions
    python probe_mn.py --ckpt EV.pt --out probe.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
sys.path.insert(0, os.path.join(HERE, "data"))
sys.path.insert(0, HERE)                 # gm first: engine/ has its own model.py
import mamba as MB  # noqa: E402


def positions(n, seed=0):
    import chess
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(int(rng.integers(4, 80))):
            ms = list(b.legal_moves)
            if not ms or b.is_game_over():
                break
            b.push(ms[int(rng.integers(len(ms)))])
        if not b.is_game_over():
            out.append(b)
    return out


def inputs(boards, dev):
    from chessbench_map import board_key
    from loader import decode_board
    keys = torch.from_numpy(np.stack([np.frombuffer(board_key(b.fen()), np.uint8) for b in boards])).to(dev)
    return decode_board(keys)


def run(model, x, bs=64):
    outs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, x[0].shape[0], bs):
            o = model(*(t[i:i + bs] for t in x))
            outs.append([t.float().clone() for t in o])
    return [torch.cat([o[k] for o in outs]) for k in range(len(outs[0]))]


def cmp(a, b):
    """share of bitwise-equal entries and max |diff| per output (policy, q, value logits)."""
    return [{"bitwise": round(float((u == v).float().mean()), 6), "max_abs": float((u - v).abs().max())}
            for u, v in zip(a, b)]


def part_norot(model, x, res):
    import torch._dynamo                 # at the top: a later `import torch...` would make torch local here
    import triton_scan as T
    cap = {}
    orig = T.triton_scan_bidir_infer

    def spy(*a, **k):
        if "args" not in cap:
            cap["args"], cap["kw"] = [t.clone() if torch.is_tensor(t) else t for t in a], dict(k)
        return orig(*a, **k)
    T.triton_scan_bidir_infer = spy
    MB.INFER_SCAN = "exact"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(*(t[:64] for t in x))
    T.triton_scan_bidir_infer = orig
    a, kw = cap["args"], cap["kw"]
    Ai = a[5]
    r = {"A_imag_all_zero": bool(Ai is None or (Ai == 0).all())}
    ye = orig(*a, **{**kw, "fast": False, "rot": True})
    yn = orig(*a, **{**kw, "fast": False, "rot": False})
    yf = orig(*a, **{**kw, "fast": True, "rot": True})
    r["kernel_norot_vs_exact"] = cmp([ye], [yn])[0]
    r["kernel_fast_vs_exact"] = cmp([ye], [yf])[0]
    r["kernel_exact_repeat"] = cmp([ye], [orig(*a, **{**kw, "fast": False, "rot": True})])[0]
    print("kernel:", r, flush=True)
    outs = {}
    for mode in ("exact", "norot", "fast", ""):
        MB.INFER_SCAN = mode
        outs[mode or "today"] = run(model, x)
    r["eager"] = {m: cmp(outs["exact"], outs[m]) for m in ("norot", "fast", "today")}
    print("eager vs exact:", r["eager"], flush=True)
    comp = {}
    # exact2 = a second compile of the same code, the control for compile-to-compile differences
    for mode in ("exact", "exact2", "norot", "fast", "today"):
        MB.INFER_SCAN = {"exact2": "exact", "today": ""}.get(mode, mode)
        torch._dynamo.reset()
        cm = torch.compile(model, mode="default", dynamic=False)
        run(cm, x)
        comp[mode] = run(cm, x)
        try:
            torch._dynamo.reset()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ex = torch._dynamo.explain(model)(*(t[:64] for t in x))
            r.setdefault("graph_breaks", {})[mode] = int(ex.graph_break_count)
        except Exception as e:
            r.setdefault("graph_breaks", {})[mode] = f"explain failed: {type(e).__name__}"
    r["compiled"] = {m: cmp(comp["exact"], comp[m]) for m in ("exact2", "norot", "fast", "today")}
    r["compiled_vs_eager_exact"] = cmp(outs["exact"], comp["exact"])
    print("compiled vs exact:", r["compiled"], "graph breaks", r.get("graph_breaks"), flush=True)
    MB.INFER_SCAN = ""
    res["norot"] = r


def timeit(fn, n=30):
    torch.cuda.synchronize()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def part_cost(cfg0, x, res, modes):
    from model import GMConfig, MambaGM
    import torch._dynamo
    r = {}
    for mode in modes:
        cfg = GMConfig(**{**cfg0, "scan_mode": mode, "use_triton_scan": True, "grad_checkpoint": False})
        torch.manual_seed(0)
        m = MambaGM(cfg).cuda().eval()
        rr = {}
        for bs in (16, 64):
            xb = [t[:bs] for t in x]

            def f(mm=m):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return mm(*xb)
            for im in (("", "exact", "norot") if mode == "seq" else ("",)):
                MB.INFER_SCAN = im
                rr[f"eager_b{bs}{'_' + im if im else ''}"] = round(timeit(f), 3)
            MB.INFER_SCAN = ""
            try:
                torch._dynamo.reset()
                cm = torch.compile(m, mode="default", dynamic=False)
                rr[f"compiled_b{bs}"] = round(timeit(lambda: f(cm)), 3)
                if mode == "seq":
                    for im in ("exact", "norot"):
                        MB.INFER_SCAN = im
                        torch._dynamo.reset()
                        cm = torch.compile(m, mode="default", dynamic=False)
                        rr[f"compiled_b{bs}_{im}"] = round(timeit(lambda: f(cm)), 3)
                    MB.INFER_SCAN = ""
            except Exception as e:
                rr[f"compiled_b{bs}"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        r[mode] = rr
        print(mode, rr, flush=True)
        del m
        torch.cuda.empty_cache()
    base = r["seq"]
    r["ratio_vs_seq"] = {md: {k: (round(v / base[k], 3) if isinstance(v, float) and isinstance(base.get(k), float) else None)
                              for k, v in r[md].items()} for md in modes}
    res["cost"] = r


def part_rays(cfg0, sd, x, res, modes):
    """Each scan mode built at the evaluator's size with the checkpoint's weights (every mode has the same
    parameters), INFER_SCAN "" (seq: the default scan; ray modes: grouped_mamba, two training-kernel launches per
    group) vs "exact" / "norot" / "fast" (seq: triton_scan_bidir_infer; ray modes: the fused ray kernel). Bitwise
    share and max |diff| of every output against "", then forward ms eager (b16, b64) and compiled (b64)."""
    from model import GMConfig, MambaGM
    import torch._dynamo
    r = {}
    for mode in modes:
        cfg = GMConfig(**{**cfg0, "scan_mode": mode, "use_triton_scan": True, "grad_checkpoint": False})
        m = MambaGM(cfg)
        m.load_state_dict(sd)
        m = m.cuda().eval()
        rr, outs = {}, {}
        for im in ("", "exact", "norot", "fast"):
            MB.INFER_SCAN = im
            outs[im or "base"] = run(m, x)
        for im in ("exact", "norot", "fast"):
            rr[f"{im}_vs_base"] = cmp(outs["base"], outs[im])
        rr["norot_vs_exact"] = cmp(outs["exact"], outs["norot"])
        for bs in (16, 64):
            xb = [t[:bs] for t in x]

            def f(mm=m, xb=xb):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return mm(*xb)
            for im in ("", "exact", "norot"):
                MB.INFER_SCAN = im
                rr[f"eager_b{bs}_{im or 'base'}"] = round(timeit(f), 3)
                if bs == 64:
                    try:
                        torch._dynamo.reset()
                        cm = torch.compile(m, mode="default", dynamic=False)
                        rr[f"compiled_b{bs}_{im or 'base'}"] = round(timeit(lambda: f(cm)), 3)
                    except Exception as e:
                        rr[f"compiled_b{bs}_{im or 'base'}"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        MB.INFER_SCAN = ""
        r[mode] = rr
        print(mode, rr, flush=True)
        del m
        torch.cuda.empty_cache()
    best = {}
    for mode in modes:
        ts = [v for k, v in r[mode].items() if k.startswith("compiled_b64") and isinstance(v, float)]
        best[mode] = min(ts) if ts else None
    if best.get("seq"):
        r["fastest_compiled_b64_vs_seq"] = {md: (round(best[md] / best["seq"], 3) if best[md] else None) for md in modes}
    print("fastest compiled b64 vs seq:", r.get("fastest_compiled_b64_vs_seq"), flush=True)
    res["rays"] = r


def part_batch(cfg0, sd, x, res):
    """The engine's path (checkpoint weights, seq, norot primed, compiled) per batch size: ms and positions/s."""
    from model import GMConfig, MambaGM
    import torch._dynamo
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    r = {}
    for bs in (32, 64, 128, 256):
        xb = [t[:bs] for t in x]

        def f(mm, xb=xb):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return mm(*xb)
        try:
            torch._dynamo.reset()
            cm = torch.compile(m, mode="default", dynamic=False)
            ms = timeit(lambda: f(cm), n=50)
            r[f"b{bs}"] = {"ms": round(ms, 3), "pos_per_s": round(bs / ms * 1000, 1)}
        except Exception as e:
            r[f"b{bs}"] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        print("batch", bs, r[f"b{bs}"], flush=True)
    MB.INFER_SCAN = ""
    b64 = r.get("b64", {}).get("pos_per_s") if isinstance(r.get("b64"), dict) else None
    if b64:
        r["vs_b64"] = {k: round(v["pos_per_s"] / b64, 3) for k, v in r.items() if isinstance(v, dict) and "pos_per_s" in v}
    print("throughput vs b64:", r.get("vs_b64"), flush=True)
    res["batch"] = r


def part_prof(cfg0, sd, x, res, bs=64):
    """The engine's path (seq, norot, compiled, b64): CUDA kernel time by name and by class."""
    from model import GMConfig, MambaGM
    import torch._dynamo
    from torch.profiler import profile, ProfilerActivity
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    torch._dynamo.reset()
    cm = torch.compile(m, mode="default", dynamic=False)
    xb = [t[:bs] for t in x]

    def f():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return cm(*xb)
    ms = timeit(f, n=50)
    # analytic GEMM FLOPs per position: every nn.Linear in the model, applied to each token it sees
    lin = [mm for mm in m.modules() if isinstance(mm, torch.nn.Linear)]
    macs_tok = sum(mm.in_features * mm.out_features for mm in lin)
    n = 20
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            f()
        torch.cuda.synchronize()
    rows = []
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None)
        if t is None:
            t = getattr(e, "cuda_time_total", 0)
        if t and e.key:
            rows.append((e.key, t / n / 1000.0, e.count // n))
    rows.sort(key=lambda r: -r[1])

    def cls(k):
        kl = k.lower()
        if any(w in kl for w in ("gemm", "cutlass", "sm80_xmma", "ampere_bf16", "cublas", "matmul", "_mm_")):
            return "gemm"
        if "scan" in kl:
            return "scan"
        if kl.startswith("triton_"):
            return "triton_fused"
        return "other"
    by = {}
    for k, t, c in rows:
        by.setdefault(cls(k), [0.0, 0])
        by[cls(k)][0] += t
        by[cls(k)][1] += c
    tot = sum(t for _, t, _ in rows)
    r = {"bs": bs, "forward_ms": round(ms, 3), "kernel_ms_per_forward": round(tot, 3),
         "kernels_per_forward": sum(c for _, _, c in rows),
         "by_class": {k: {"ms": round(v[0], 3), "share": round(v[0] / tot, 3), "launches": v[1]} for k, v in by.items()},
         "top": [{"kernel": k[:160], "ms": round(t, 4), "launches": c} for k, t, c in rows[:30]],
         "linear_macs_per_token": macs_tok, "linears": len(lin)}
    gf = 2 * macs_tok * 64 * bs / 1e9           # 64 square tokens per position (heads see fewer: an upper bound)
    r["gemm_gflop_per_forward_upper"] = round(gf, 2)
    r["achieved_tflops_gemm_only"] = round(gf / max(by.get("gemm", [1e-9])[0], 1e-9), 1)
    r["achieved_tflops_whole_forward"] = round(gf / ms, 1)
    MB.INFER_SCAN = ""
    print("prof", json.dumps({k: v for k, v in r.items() if k != "top"}), flush=True)
    for row in r["top"][:15]:
        print("  ", row, flush=True)
    res["prof"] = r


def part_tune(cfg0, sd, x, res, bs=64):
    """norot scan launch configs (bitwise vs the default, kernel ms), the best through the compiled forward, and the
    inductor code + kernel profile of the default compiled forward."""
    import glob, tempfile
    from model import GMConfig, MambaGM
    import torch._dynamo
    import torch._inductor.config as IC
    from torch.profiler import profile, ProfilerActivity
    import triton_scan as T
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    xb = [t[:bs] for t in x]
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES)
    r = {"default": list(d0)}

    def kprof(fn, n):
        """CUDA kernel device ms per call of fn, by kernel name."""
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
        out = {}
        for e in prof.key_averages():
            t = getattr(e, "device_time_total", None)
            if t is None:
                t = getattr(e, "cuda_time_total", 0)
            if t and e.key:
                out[e.key] = (t / n / 1000.0, e.count // n)
        return out

    def fwd(cm):
        def f():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return cm(*xb)
        return f

    # the compiled forward's code and profile first, in a fresh inductor cache so the default compile writes its
    # own code
    code_dir = tempfile.mkdtemp(prefix="ind_tune_")
    old_dir, old_fx = os.environ.get("TORCHINDUCTOR_CACHE_DIR"), getattr(IC, "fx_graph_cache", None)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = code_dir
    if old_fx is not None:
        IC.fx_graph_cache = False
    torch._dynamo.reset()
    cm = torch.compile(m, mode="default", dynamic=False)
    out0 = run(cm, x)
    r["forward_default_ms"] = round(timeit(fwd(cm), n=50), 3)
    kp = kprof(fwd(cm), 20)
    r["kernels"] = [{"kernel": k[:160], "ms": round(t, 4), "launches": c}
                    for k, (t, c) in sorted(kp.items(), key=lambda kv: -kv[1][0])[:60]]
    code = {}
    for p in glob.glob(os.path.join(code_dir, "**", "*.py"), recursive=True):
        try:
            txt = open(p, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if "async_compile" in txt and "def call(" in txt:
            code[os.path.relpath(p, code_dir)] = txt
    r["code"] = code
    print("code files", {k: len(v) for k, v in code.items()}, flush=True)
    if old_dir is None:
        os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
    else:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = old_dir
    if old_fx is not None:
        IC.fx_graph_cache = old_fx
    del cm
    # the scan kernel's launch configs on the 16 layers' real inputs (eager forward, batch 64)
    caps = []
    orig = T.triton_scan_bidir_infer

    def spy(*a, **k):
        caps.append(([t.clone() if torch.is_tensor(t) else t for t in a], dict(k)))
        return orig(*a, **k)
    T.triton_scan_bidir_infer = spy
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m(*xb)
    T.triton_scan_bidir_infer = orig
    r["layers"] = len(caps)
    r["args"] = [[[list(t.shape), str(t.dtype), list(t.stride())] if torch.is_tensor(t) else t for t in caps[0][0]],
                 caps[0][1]]

    def call_all(bd, w, st):
        T.SCAN_STAGES = st
        return [orig(*a, **{**k, "bd": bd, "warps": w}) for a, k in caps]

    def ktime(bd, w, st, n=10):
        T.SCAN_STAGES = st
        fs = [(a, {**k, "bd": bd, "warps": w}) for a, k in caps]

        def f():
            for a, k in fs:
                orig(*a, **k)
        f(); f()
        return sum(t for kk, (t, _) in kprof(f, n).items() if "_infer_kernel" in kk)

    ref = call_all(*d0)
    rows = []
    for bd in (8, 16, 32, 64, 128):
        for w in (1, 2, 4, 8):
            for st in (1, 2, 3, 4):
                row = {"bd": bd, "warps": w, "stages": st}
                try:
                    ys = call_all(bd, w, st)
                    row["bitwise"] = all(torch.equal(u, v) for u, v in zip(ys, ref))
                    if not row["bitwise"]:
                        row["max_abs"] = max(float((u - v).abs().max()) for u, v in zip(ys, ref))
                    row["ms"] = round(ktime(bd, w, st), 4)
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                rows.append(row)
                print("tune", row, flush=True)
    T.SCAN_STAGES = d0[2]
    r["sweep"] = rows
    dflt = next((rw for rw in rows if (rw["bd"], rw["warps"], rw["stages"]) == d0), {})
    r["kernel_default_ms"] = dflt.get("ms")
    ok = sorted((rw for rw in rows if rw.get("bitwise") and "ms" in rw), key=lambda rw: rw["ms"])
    r["best_bitwise"] = ok[:6]
    # the fastest bit-identical configs (not the default) through the whole compiled forward
    r["forward"] = {}
    for rw in [rw for rw in ok if (rw["bd"], rw["warps"], rw["stages"]) != d0][:2]:
        key = f"bd{rw['bd']}_w{rw['warps']}_s{rw['stages']}"
        try:
            T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = rw["bd"], rw["warps"], rw["stages"]
            torch._dynamo.reset()
            cm = torch.compile(m, mode="default", dynamic=False)
            o = run(cm, x)
            r["forward"][key] = {"ms": round(timeit(fwd(cm), n=50), 3), "vs_default": cmp(out0, o)}
            del cm
        except Exception as e:
            r["forward"][key] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        print("forward", key, r["forward"][key], "default", r["forward_default_ms"], flush=True)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = d0
    MB.INFER_SCAN = ""
    print("tune default kernel", r["kernel_default_ms"], "best bitwise", r["best_bitwise"][:3], flush=True)
    res["tune"] = r


def part_det(cfg0, sd, x, res, bs=64, alt=(16, 1, 1)):
    """Compile-to-compile determinism of the engine's compiled forward (norot, b64), the alt scan config, and
    bf16 Linear weights cast once (W, WB) instead of on every forward."""
    import copy, tempfile
    from model import GMConfig, MambaGM
    import torch._dynamo
    import triton_scan as T
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    mw = copy.deepcopy(m)                   # bf16w: every nn.Linear weight and bias cast to bf16 once
    nw = 0
    for mod in mw.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if mod.bias is not None:
                mod.bias.data = mod.bias.data.to(torch.bfloat16)
            nw += 1
    MB.prime_rot(mw)
    xb = [t[:bs] for t in x]
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES)
    outs, ms = {}, {}
    for name, c, mm in (("eagerA", d0, m), ("eagerB", alt, m), ("eagerW", d0, mw)):
        T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = c
        outs[name] = run(mm, x)
    for name, c, fresh, mm in (("A", d0, False, m), ("B", alt, False, m), ("A2", d0, False, m), ("B2", alt, False, m),
                               ("W", d0, False, mw), ("WB", alt, False, mw),
                               ("Afresh", d0, True, m), ("Bfresh", alt, True, m)):
        T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = c
        old = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        if fresh:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix="ind_det_")
        try:
            torch._dynamo.reset()
            cm = torch.compile(mm, mode="default", dynamic=False)
            outs[name] = run(cm, x)

            def f(cm=cm):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return cm(*xb)
            ms[name] = round(timeit(f, n=50), 3)
            del cm
        except Exception as e:
            ms[name] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        finally:
            if fresh:
                if old is None:
                    os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
                else:
                    os.environ["TORCHINDUCTOR_CACHE_DIR"] = old
        print("det", name, c, ms[name], flush=True)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = d0
    MB.INFER_SCAN = ""
    pairs = (("eagerA", "eagerB"), ("A", "A2"), ("B", "B2"), ("A", "B"), ("A2", "B2"), ("A", "Afresh"),
             ("Afresh", "Bfresh"), ("B", "Bfresh"), ("eagerA", "A"), ("eagerA", "eagerW"), ("A", "W"), ("A2", "W"),
             ("B", "WB"), ("A", "WB"))
    r = {"default": list(d0), "alt": list(alt), "ms": ms, "bf16w_linears": nw,
         "cmp": {f"{a}_vs_{b}": cmp(outs[a], outs[b]) for a, b in pairs if a in outs and b in outs}}
    for k, v in r["cmp"].items():
        print("det", k, v, flush=True)
    res["det"] = r


def part_wdiff(cfg0, sd, x, res, bs=64):
    """bf16 Linear weights and/or biases under compile: which variant stays bitwise equal to the default compile,
    and each one's code."""
    import copy, glob, tempfile
    from model import GMConfig, MambaGM
    import torch._dynamo
    import torch._inductor.config as IC
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)

    def cast(w, b):
        mm = copy.deepcopy(m)
        for mod in mm.modules():
            if isinstance(mod, torch.nn.Linear):
                if w:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
                if b and mod.bias is not None:
                    mod.bias.data = mod.bias.data.to(torch.bfloat16)
        MB.prime_rot(mm)
        return mm
    arms = {"A": m, "A1": m, "W": cast(True, True), "Ww": cast(True, False), "Wb": cast(False, True)}
    xb = [t[:bs] for t in x]
    try:
        from torch._inductor.runtime.runtime_utils import cache_dir
        cdir = cache_dir()
    except Exception:
        import getpass
        cdir = os.environ.get("TORCHINDUCTOR_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "torchinductor_" + getpass.getuser())
    r = {"cache_dir": cdir, "ms": {}, "cmp": {}, "code": {}}
    outs = {}
    fx0 = getattr(IC, "fx_graph_cache", None)
    for name, mm in arms.items():
        if name != "A" and fx0 is not None:
            IC.fx_graph_cache = False
        t0 = time.time()
        try:
            torch._dynamo.reset()
            cm = torch.compile(mm, mode="default", dynamic=False)
            outs[name] = run(cm, x)

            def f(cm=cm):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return cm(*xb)
            r["ms"][name] = round(timeit(f, n=50), 3)
            del cm
        except Exception as e:
            r["ms"][name] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        if name != "A":
            got = {}
            for p in glob.glob(os.path.join(cdir, "**", "*.py"), recursive=True):
                try:
                    if os.path.getmtime(p) >= t0 - 1:
                        txt = open(p, encoding="utf-8", errors="replace").read()
                        if "async_compile" in txt and "def call(" in txt:
                            got[os.path.relpath(p, cdir)] = txt
                except OSError:
                    pass
            r["code"][name] = got
        if name in outs and "A" in outs:
            r["cmp"][f"A_vs_{name}"] = cmp(outs["A"], outs[name])
        print("wdiff", name, r["ms"][name], r["cmp"].get(f"A_vs_{name}"), "code files", len(r["code"].get(name, {})), flush=True)
    if fx0 is not None:
        IC.fx_graph_cache = fx0
    MB.INFER_SCAN = ""
    res["wdiff"] = r


def part_wsel(cfg0, sd, x, res, bs=64, alt=(16, 1, 1)):
    """model.bf16_linears (all Linears but dt_proj cast to bf16 once) under compile: bitwise vs the default compile?"""
    import copy
    from model import GMConfig, MambaGM, bf16_linears
    import torch._dynamo
    import triton_scan as T
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    ms_ = copy.deepcopy(m)
    r = {"cast_modules": bf16_linears(ms_), "ms": {}, "cmp": {}}
    MB.prime_rot(ms_)
    xb = [t[:bs] for t in x]
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES)
    outs = {"eagerA": run(m, x), "eagerS": run(ms_, x)}
    r["cmp"]["eagerA_vs_eagerS"] = cmp(outs["eagerA"], outs["eagerS"])
    for name, mm, c in (("A", m, d0), ("A1", m, d0), ("S", ms_, d0), ("SB", ms_, alt), ("S1", ms_, d0)):
        T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = c
        try:
            torch._dynamo.reset()
            cm = torch.compile(mm, mode="default", dynamic=False)
            outs[name] = run(cm, x)

            def f(cm=cm):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return cm(*xb)
            r["ms"][name] = round(timeit(f, n=50), 3)
            del cm
        except Exception as e:
            r["ms"][name] = f"failed: {type(e).__name__}: {str(e)[:200]}"
        if name != "A" and name in outs:
            r["cmp"][f"A_vs_{name}"] = cmp(outs["A"], outs[name])
        print("wsel", name, c, r["ms"][name], r["cmp"].get(f"A_vs_{name}"), flush=True)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = d0
    MB.INFER_SCAN = ""
    res["wsel"] = r


def part_fused(cfg0, sd, x, res, bs=64, conf=(16, 1, 1)):
    """INFER_SCAN norotf (fused scan epilogue) vs norot under compile, alone and with bf16_linears: bitwise + ms."""
    import copy
    from model import GMConfig, MambaGM, bf16_linears
    import torch._dynamo
    import triton_scan as T
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    msb = copy.deepcopy(m)
    bf16_linears(msb)
    MB.prime_rot(msb)
    xb = [t[:bs] for t in x]
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = conf
    r = {"conf": list(conf), "ms": {}, "cmp": {}}
    outs = {}
    for name, mm, mode in (("eagerA", m, "norot"), ("eagerF", m, "norotf")):
        MB.INFER_SCAN = mode
        outs[name] = run(mm, x)
    r["cmp"]["eagerA_vs_eagerF"] = cmp(outs["eagerA"], outs["eagerF"])
    for name, mm, mode in (("A", m, "norot"), ("A1", m, "norot"), ("F", m, "norotf"), ("S", msb, "norot"),
                           ("FS", msb, "norotf"), ("F1", m, "norotf")):
        MB.INFER_SCAN = mode
        try:
            torch._dynamo.reset()
            cm = torch.compile(mm, mode="default", dynamic=False)
            outs[name] = run(cm, x)

            def f(cm=cm):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return cm(*xb)
            r["ms"][name] = round(timeit(f, n=50), 3)
            del cm
        except Exception as e:
            r["ms"][name] = f"failed: {type(e).__name__}: {str(e)[:300]}"
        print("fused", name, mode, r["ms"][name], flush=True)
    for a_, b_ in (("A", "A1"), ("A", "F"), ("F", "F1"), ("A", "S"), ("S", "FS"), ("A", "FS")):
        if a_ in outs and b_ in outs:
            r["cmp"][f"{a_}_vs_{b_}"] = cmp(outs[a_], outs[b_])
            print("fused", f"{a_}_vs_{b_}", r["cmp"][f"{a_}_vs_{b_}"], flush=True)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = d0
    MB.INFER_SCAN = ""
    res["fused"] = r


def part_featcost(cfg0, x, res, conf=(16, 1, 1)):
    """Forward ms per evaluator feature set at the checkpoint's size, random weights, under the engine's settings
    (norot, scan conf, bf16_linears, compiled). Ratios vs plain seq."""
    from model import GMConfig, MambaGM, bf16_linears
    import torch._dynamo
    import triton_scan as T
    arms = {"seq": {}, "tactics": {"tactics": True}, "smolgen2": {"smolgen_every": 2}, "conv3": {"conv2d": 3},
            "qbins32": {"q_bins": 32}, "mlh": {"mlh": True}, "xknight": {"scan_mode": "xknight"},
            "xknight_tac_conv": {"scan_mode": "xknight", "tactics": True, "conv2d": 3},
            "full": {"scan_mode": "xknight", "tactics": True, "smolgen_every": 2, "conv2d": 3}}
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = conf
    MB.INFER_SCAN = "norot"
    r = {"conf": list(conf), "ms": {}}
    for name, kw in arms.items():
        rr = {}
        try:
            cfg = GMConfig(**{**cfg0, "scan_mode": "seq", "tactics": False, "smolgen_every": 0, "q_bins": 0,
                              "mlh": False, "conv2d": 0, **kw, "use_triton_scan": True, "grad_checkpoint": False})
            torch.manual_seed(0)
            m = MambaGM(cfg).cuda().eval()
            # random weights: give the zero-initialised branches (FiLM, smolgen out, tactics, conv) real values so
            # no kernel is skipped or folded away; A_phase stays 0 (the engine's nets have A_imag == 0: norot)
            with torch.no_grad():
                for pn, p in m.named_parameters():
                    if "A_phase" not in pn and not p.abs().sum():
                        p.normal_(0, 0.02)
            bf16_linears(m)
            MB.prime_rot(m)
            for bs in (16, 64):
                xb = [t[:bs] for t in x]
                torch._dynamo.reset()
                cm = torch.compile(m, mode="default", dynamic=False)

                def f(cm=cm):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        return cm(*xb)
                rr[f"compiled_b{bs}"] = round(timeit(f, n=50), 3)
                del cm
            rr["params_M"] = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
            del m
        except Exception as e:
            rr["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        torch.cuda.empty_cache()
        r["ms"][name] = rr
        print("featcost", name, rr, flush=True)
    base = r["ms"].get("seq", {})
    r["ratio_vs_seq"] = {n: {k: (round(v / base[k], 3) if isinstance(v, float) and isinstance(base.get(k), float) else None)
                             for k, v in rr.items() if k.startswith("compiled")} for n, rr in r["ms"].items()}
    print("featcost ratios", r["ratio_vs_seq"], flush=True)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = d0
    MB.INFER_SCAN = ""
    res["featcost"] = r


def part_ray2(cfg0, sd, x, res, bs=64):
    """K1 (2026-10-25): triton_scan_rays_infer2 (both directions of a ray in one program, the steps unrolled, one
    store) vs the ray inference kernel, on a ray scan mode checkpoint.
      1. kernel: every layer's real inputs (eager forward, norot, batch bs): y == y[0] + y[1] bitwise per launch
         config, kernel ms per forward (all layers); the old kernel at K0's config (32, 4, 3) and the engine's
         (16, 1, 1).
      2. the compiled forward (default, batch bs; norot, the engine's old-kernel config 16/1/1, with and without
         bf16_linears): old path vs CM_RAY_INFER2 "1" vs "f" at the fastest bitwise config: outputs on the 512
         positions vs the old path's, forward ms, kernel ms and the top kernels; eager old vs "1"."""
    import copy
    import torch._dynamo
    from torch.profiler import profile, ProfilerActivity
    import model as GM
    from model import GMConfig, MambaGM, bf16_linears, ray_runs
    import triton_scan as T
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    xb = [t[:bs] for t in x]
    lay = next(ly for ly in m.layers if getattr(ly, "groups", None))
    runs = ray_runs(list(lay.groups))
    r = {"runs": runs, "kernel": {}, "forward": {}, "cmp": {}}
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES, T.RAY2_BD, T.RAY2_WARPS)

    def kprof(fn, n, key):
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
        out = {}
        for e in prof.key_averages():
            t = getattr(e, "device_time_total", None)
            if t is None:
                t = getattr(e, "cuda_time_total", 0)
            if t and e.key:
                out[e.key] = (t / n / 1000.0, e.count // n)
        return out if key is None else sum(t for kk, (t, _) in out.items() if key in kk)

    # 1. kernel level, every layer's real inputs
    caps = []
    orig = T.triton_scan_rays_infer

    def spy(*a, **k):
        caps.append(([t.clone() if torch.is_tensor(t) else t for t in a], dict(k)))
        return orig(*a, **k)
    T.triton_scan_rays_infer = spy
    GM.RAY_INFER2 = ""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m(*xb)
    T.triton_scan_rays_infer = orig
    r["layers"] = len(caps)
    r["args"] = [[list(t.shape), str(t.dtype), list(t.stride())] if torch.is_tensor(t) else t for t in caps[0][0]]
    sums = []
    for a, k in caps:
        y = orig(*a, **k)
        sums.append(y[0] + y[1])

    def old_all(bd, w, st):
        T.SCAN_STAGES = st
        for a, k in caps:
            orig(*a, **{**k, "bd": bd, "warps": w})
    for conf in ((32, 4, 3), (16, 1, 1)):
        r["kernel"]["old_bd%d_w%d_s%d" % conf] = round(kprof(lambda: old_all(*conf), 20, "_ray_infer_kernel"), 4)
        print("ray2 old", conf, r["kernel"]["old_bd%d_w%d_s%d" % conf], flush=True)
    T.SCAN_STAGES = d0[2]
    rows = []
    for bd in (8, 16, 32, 64, 128):
        for w in (1, 2, 4, 8):
            row = {"bd": bd, "warps": w}
            try:
                ys = [T.triton_scan_rays_infer2(*a, runs, **k, bd=bd, warps=w) for a, k in caps]
                row["bitwise"] = all(torch.equal(u, v) for u, v in zip(ys, sums))
                if not row["bitwise"]:
                    row["max_abs"] = max(float((u - v).abs().max()) for u, v in zip(ys, sums))

                def f(bd=bd, w=w):
                    for a, k in caps:
                        T.triton_scan_rays_infer2(*a, runs, **k, bd=bd, warps=w)
                row["ms"] = round(kprof(f, 20, "_ray_infer2_kernel"), 4)
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            rows.append(row)
            print("ray2", row, flush=True)
    r["kernel"]["sweep"] = rows
    ok = sorted((rw for rw in rows if rw.get("bitwise") and "ms" in rw), key=lambda rw: rw["ms"])
    r["kernel"]["best_bitwise"] = ok[:4]
    best = (ok[0]["bd"], ok[0]["warps"]) if ok else (16, 1)
    r["best"] = list(best)
    del caps, sums

    # 2. the compiled forward
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = 16, 1, 1
    T.RAY2_BD, T.RAY2_WARPS = best
    msb = copy.deepcopy(m)
    bf16_linears(msb)
    MB.prime_rot(msb)
    outs = {}
    for name, mm, mode in (("old", m, ""), ("n1", m, "1"), ("f", m, "f"), ("oldS", msb, ""), ("fS", msb, "f")):
        GM.RAY_INFER2 = mode
        try:
            torch._dynamo.reset()
            cm = torch.compile(mm, mode="default", dynamic=False)
            outs[name] = run(cm, x)

            def f(cm=cm):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return cm(*xb)
            fr = {"ms": round(timeit(f, n=50), 3)}
            kp = kprof(f, 20, None)
            fr["kernel_ms"] = round(sum(t for t, _ in kp.values()), 3)
            fr["top"] = [[kk[:110], round(t, 4), c] for kk, (t, c) in sorted(kp.items(), key=lambda kv: -kv[1][0])[:10]]
            r["forward"][name] = fr
            del cm
        except Exception as e:
            r["forward"][name] = f"failed: {type(e).__name__}: {str(e)[:400]}"
        print("ray2 forward", name, mode, {kk: v for kk, v in r["forward"][name].items() if kk != "top"}
              if isinstance(r["forward"][name], dict) else r["forward"][name], flush=True)
    for a_, b_ in (("old", "n1"), ("old", "f"), ("oldS", "fS"), ("old", "fS")):
        if a_ in outs and b_ in outs:
            c = cmp(outs[a_], outs[b_])
            c.append({"policy_top1_agree": round(float((outs[a_][0].argmax(-1) == outs[b_][0].argmax(-1)).float().mean()), 6)})
            r["cmp"][f"{a_}_vs_{b_}"] = c
            print("ray2 cmp", f"{a_}_vs_{b_}", c, flush=True)
    GM.RAY_INFER2 = ""
    e0 = run(m, x)
    GM.RAY_INFER2 = "1"
    e1 = run(m, x)
    r["cmp"]["eager_old_vs_n1"] = cmp(e0, e1)
    print("ray2 cmp eager_old_vs_n1", r["cmp"]["eager_old_vs_n1"], flush=True)
    GM.RAY_INFER2 = ""
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES, T.RAY2_BD, T.RAY2_WARPS = d0
    MB.INFER_SCAN = ""
    res["ray2"] = r


def part_ray2t(cfg0, sd, x, res, bs=256):
    """K2 (2026-10-25): the training op triton_scan_rays_train2 (K1's forward, _ray_bwd2_kernel's backward) vs
    triton_scan_rays_train, on a ray scan mode checkpoint at the training batch per GPU (bs).
      1. kernel: every layer's real scan inputs (eager forward, grad on): y and the gradients of every input for a
         fixed random output gradient, bitwise share and max |diff| / max |old|; forward and backward kernel ms per
         step (all layers), the old op and the new one over backward block x warps.
      2. MambaGM, eager, bf16 autocast: loss and every parameter gradient, CM_RAY_TRAIN vs CM_RAY_TRAIN2.
      3. train step (torch.compile default as train.py, AdamW, bs): ms per step and pos/s, old vs new."""
    import torch._dynamo
    from torch.profiler import profile, ProfilerActivity
    import model as GM
    from model import GMConfig, MambaGM, ray_runs
    import triton_scan as T
    dev = "cuda"
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.to(dev).train()
    lay = next(ly for ly in m.layers if getattr(ly, "groups", None))
    runs = ray_runs(list(lay.groups))
    r = {"runs": runs, "bs": bs, "kernel": {}, "model": {}, "step": {}}
    d0 = (T.RAY2_BD, T.RAY2_WARPS, T.RAY2_BWD_BD, T.RAY2_BWD_WARPS)
    n_pos = x[0].shape[0]
    xb = [t[torch.arange(bs, device=t.device) % n_pos] for t in x]

    def kprof(fn, n):
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
        out = {}
        for e in prof.key_averages():
            t = getattr(e, "device_time_total", None)
            if t is None:
                t = getattr(e, "cuda_time_total", 0)
            if t and e.key:
                out[e.key] = (t / n / 1000.0, e.count // n)
        return out

    def ksum(kp, name):
        return round(sum(t for k, (t, _) in kp.items() if k.startswith(name) or ("::" not in k and name in k)), 4)

    # 1. kernel level
    caps = []
    orig = T.triton_scan_rays_train

    def spy(*a, **k):
        caps.append([t.detach().clone() if torch.is_tensor(t) else t for t in a])
        return orig(*a, **k)
    T.triton_scan_rays_train = spy
    GM.RAY_TRAIN, GM.RAY_TRAIN2 = True, False
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m(*xb)
    T.triton_scan_rays_train = orig
    GM.RAY_TRAIN = False
    r["layers"] = len(caps)
    r["args"] = [[list(t.shape), str(t.dtype)] if torch.is_tensor(t) else t for t in caps[0]]
    g = torch.Generator(device=dev).manual_seed(11)
    ws = [torch.randn(c[1].shape, device=dev, generator=g) for c in caps]

    def leaves(c):
        return [t.clone().requires_grad_(True) if (torch.is_tensor(t) and i < 7) else t for i, t in enumerate(c)]

    def old_grads(c, w):
        a = leaves(c)
        y = orig(*a)
        lv = [t for t in a[:7] if torch.is_tensor(t)]
        return (y[0] + y[1]).detach(), torch.autograd.grad((y.sum(0) * w).sum(), lv)

    def new_grads(c, w):
        a = leaves(c)
        y = T.triton_scan_rays_train2(*a, runs)
        lv = [t for t in a[:7] if torch.is_tensor(t)]
        return y.detach(), torch.autograd.grad((y * w).sum(), lv)
    ref = [old_grads(c, w) for c, w in zip(caps, ws)]

    def run_all(fn):
        for c, w in zip(caps, ws):
            fn(c, w)
    kp = kprof(lambda: run_all(old_grads), 5)
    r["kernel"]["old"] = {"fwd_ms": ksum(kp, "_ray_infer_kernel"), "bwd_ms": ksum(kp, "_ray_bwd_kernel")}
    print("ray2t old", r["kernel"]["old"], flush=True)
    rows = []
    for bd in (8, 16, 32, 64):
        for w in (1, 2, 4, 8):
            row = {"bwd_bd": bd, "bwd_warps": w}
            T.RAY2_BWD_BD, T.RAY2_BWD_WARPS = bd, w
            try:
                out = [new_grads(c, wt) for c, wt in zip(caps, ws)]
                row["y_bitwise"] = all(torch.equal(a_[0], b_[0]) for a_, b_ in zip(out, ref))
                bw, rel = True, 0.0
                for (_, ga), (_, gb) in zip(out, ref):
                    for p, q in zip(ga, gb):
                        bw = bw and torch.equal(p, q)
                        rel = max(rel, float((p.float() - q.float()).abs().max() / q.float().abs().max().clamp_min(1e-30)))
                row["grad_bitwise"], row["grad_rel_max"] = bw, rel
                kp = kprof(lambda: run_all(new_grads), 5)
                row["fwd_ms"], row["bwd_ms"] = ksum(kp, "_ray_infer2_kernel"), ksum(kp, "_ray_bwd2_kernel")
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            rows.append(row)
            print("ray2t", row, flush=True)
    r["kernel"]["sweep"] = rows
    okr = sorted((rw for rw in rows if "bwd_ms" in rw and rw.get("grad_rel_max", 1) < 1e-4), key=lambda rw: rw["bwd_ms"])
    r["kernel"]["best"] = okr[:4]
    best = (okr[0]["bwd_bd"], okr[0]["bwd_warps"]) if okr else (0, 0)
    r["best_bwd"] = list(best)
    T.RAY2_BWD_BD, T.RAY2_BWD_WARPS = best
    del caps, ws, ref

    # 2. MambaGM eager: loss and parameter gradients
    lg = {}
    for name, flags in (("old", (True, False)), ("new", (False, True))):
        GM.RAY_TRAIN, GM.RAY_TRAIN2 = flags
        try:
            m.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pol, q, v = m(*xb)[:3]
                loss = pol.float().logsumexp(-1).mean() + v.float().mean() + q.float().square().mean()
            loss.backward()
            lg[name] = (float(loss), {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None})
        except Exception as e:
            r["model"][name] = f"failed: {type(e).__name__}: {str(e)[:400]}"
    GM.RAY_TRAIN = GM.RAY_TRAIN2 = False
    if "old" in lg and "new" in lg:
        g0, g1 = lg["old"][1], lg["new"][1]
        rel = {k: float((g1[k] - g0[k]).abs().max() / g0[k].abs().max().clamp_min(1e-30)) for k in g0}
        rs = sorted(rel.values())
        r["model"] = {"loss_old": lg["old"][0], "loss_new": lg["new"][0], "loss_equal": lg["old"][0] == lg["new"][0],
                      "grads_bitwise": sum(torch.equal(g0[k], g1[k]) for k in g0), "n_grads": len(g0),
                      "grad_rel_max": rs[-1], "grad_rel_median": rs[len(rs) // 2],
                      "worst": sorted(rel.items(), key=lambda kv: -kv[1])[:5]}
    print("ray2t model", r["model"], flush=True)
    del lg
    m.zero_grad(set_to_none=True)

    # 3. compiled train step
    opt = torch.optim.AdamW(m.parameters(), 1e-7)
    for name, flags in (("old", (True, False)), ("new", (False, True))):
        GM.RAY_TRAIN, GM.RAY_TRAIN2 = flags
        try:
            torch._dynamo.reset()
            fwd = torch.compile(m)

            def step(fwd=fwd):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pol, q, v = fwd(*xb)[:3]
                    loss = pol.float().logsumexp(-1).mean() + v.float().mean() + q.float().square().mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            for _ in range(3):
                step()
            ms = timeit(step, n=10)
            kp = kprof(step, 3)
            r["step"][name] = {"ms": round(ms, 2), "pos_s": round(bs / ms * 1000, 1),
                               "scan_ms": ksum(kp, "_ray_infer") + ksum(kp, "_ray_bwd"),
                               "kernel_ms": round(sum(t for t, _ in kp.values()), 2)}
            del fwd
        except Exception as e:
            r["step"][name] = f"failed: {type(e).__name__}: {str(e)[:400]}"
        print("ray2t step", name, r["step"][name], flush=True)
    GM.RAY_TRAIN = GM.RAY_TRAIN2 = False
    T.RAY2_BD, T.RAY2_WARPS, T.RAY2_BWD_BD, T.RAY2_BWD_WARPS = d0
    res["ray2t"] = r


def part_trcfg(cfg0, sd, x, res, bs=256):
    """K2b (2026-10-25): the OLD ray training op (CM_RAY_TRAIN) at other launch configs (CM_SCAN_BD / WARPS / STAGES).
    Training runs it at the default 32/4/3; the forward kernel alone is 1.65x faster at 16/1/1 (batch 64, K1).
      1. kernel: every layer's real scan inputs at batch bs: fwd and bwd kernel ms per step (all layers) per config;
         y and every input gradient vs the default config's (bitwise, max |diff| / max |default|).
      2. train step (torch.compile default as train.py, AdamW, bs): ms per step and pos/s at the default and the
         fastest config whose gradients stay within 1e-4 of the default's."""
    import torch._dynamo
    from torch.profiler import profile, ProfilerActivity
    import model as GM
    from model import GMConfig, MambaGM
    import triton_scan as T
    dev = "cuda"
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.to(dev).train()
    r = {"bs": bs, "kernel": [], "step": {}}
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES)
    r["default"] = list(d0)
    n_pos = x[0].shape[0]
    xb = [t[torch.arange(bs, device=t.device) % n_pos] for t in x]

    def kprof(fn, n):
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
        out = {}
        for e in prof.key_averages():
            t = getattr(e, "device_time_total", None)
            if t is None:
                t = getattr(e, "cuda_time_total", 0)
            if t and e.key:
                out[e.key] = (t / n / 1000.0, e.count // n)
        return out

    def ksum(kp, name):
        return round(sum(t for k, (t, _) in kp.items() if k.startswith(name)), 4)

    caps = []
    orig = T.triton_scan_rays_train

    def spy(*a, **k):
        caps.append([t.detach().clone() if torch.is_tensor(t) else t for t in a])
        return orig(*a, **k)
    T.triton_scan_rays_train = spy
    GM.RAY_TRAIN = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m(*xb)
    T.triton_scan_rays_train = orig
    GM.RAY_TRAIN = False
    g = torch.Generator(device=dev).manual_seed(11)
    ws = [torch.randn(c[1].shape, device=dev, generator=g) for c in caps]

    def grads(c, w):
        a = [t.clone().requires_grad_(True) if (torch.is_tensor(t) and i < 7) else t for i, t in enumerate(c)]
        y = orig(*a)
        lv = [t for t in a[:7] if torch.is_tensor(t)]
        return (y[0] + y[1]).detach(), torch.autograd.grad((y.sum(0) * w).sum(), lv)

    def all_grads():
        return [grads(c, w) for c, w in zip(caps, ws)]
    ref = all_grads()
    for conf in (d0, (16, 1, 1), (16, 2, 1), (16, 4, 1), (32, 1, 1), (32, 2, 1), (32, 4, 1), (32, 8, 1), (64, 4, 1),
                 (64, 8, 1), (16, 1, 3), (32, 4, 2)):
        row = {"bd": conf[0], "warps": conf[1], "stages": conf[2]}
        T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = conf
        try:
            out = all_grads()
            row["y_bitwise"] = all(torch.equal(a_[0], b_[0]) for a_, b_ in zip(out, ref))
            bw, rel = True, 0.0
            for (_, ga), (_, gb) in zip(out, ref):
                for p, q in zip(ga, gb):
                    bw = bw and torch.equal(p, q)
                    rel = max(rel, float((p.float() - q.float()).abs().max() / q.float().abs().max().clamp_min(1e-30)))
            row["grad_bitwise"], row["grad_rel_max"] = bw, rel
            kp = kprof(all_grads, 3)
            row["fwd_ms"], row["bwd_ms"] = ksum(kp, "_ray_infer_kernel"), ksum(kp, "_ray_bwd_kernel")
            row["scan_ms"] = round(row["fwd_ms"] + row["bwd_ms"], 4)
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        r["kernel"].append(row)
        print("trcfg", row, flush=True)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = d0
    del caps, ws, ref
    ok = sorted((rw for rw in r["kernel"] if "scan_ms" in rw and rw.get("grad_rel_max", 1) < 1e-4),
                key=lambda rw: rw["scan_ms"])
    best = (ok[0]["bd"], ok[0]["warps"], ok[0]["stages"]) if ok else d0
    r["best"] = list(best)

    opt = torch.optim.AdamW(m.parameters(), 1e-7)
    GM.RAY_TRAIN = True
    for name, conf in (("default", d0), ("best", best)):
        if name == "best" and conf == d0:
            break
        T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = conf
        try:
            torch._dynamo.reset()
            fwd = torch.compile(m)

            def step(fwd=fwd):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pol, q, v = fwd(*xb)[:3]
                    loss = pol.float().logsumexp(-1).mean() + v.float().mean() + q.float().square().mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            for _ in range(3):
                step()
            ms = timeit(step, n=10)
            kp = kprof(step, 3)
            r["step"][name] = {"conf": list(conf), "ms": round(ms, 2), "pos_s": round(bs / ms * 1000, 1),
                               "scan_ms": round(ksum(kp, "_ray_infer") + ksum(kp, "_ray_bwd"), 2),
                               "kernel_ms": round(sum(t for t, _ in kp.values()), 2)}
            del fwd
        except Exception as e:
            r["step"][name] = f"failed: {type(e).__name__}: {str(e)[:300]}"
        print("trcfg step", name, r["step"][name], flush=True)
    GM.RAY_TRAIN = False
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES = d0
    res["trcfg"] = r


def part_step(cfg0, sd, x, res, bs=64):
    """K3 (2026-10-25): the ray inference kernel with fewer operations per state step (triton_scan RAY_STEP "7", fp32,
    not bitwise) and with fp16 state math ("h"), vs the old kernel, at the engine's settings (norot, stages 1).
      1. kernel: every layer's real inputs (eager forward, batch bs): y vs the old kernel's at the engine config
         16/1 (max |diff|, max |diff| / max |old|), kernel ms per forward (all layers) at bd 8/16/32 x warps 1/2/4.
      2. the compiled forward (default, batch bs, bf16_linears as the engine): old (16/1) vs "7" and "h" at each
         one's fastest config: forward ms, kernel ms, top kernels; outputs on the 512 positions vs the compiled
         old path. Noise reference: the eager old path vs the compiled old path (compiled graphs change bits)."""
    import copy
    import torch._dynamo
    from torch.profiler import profile, ProfilerActivity
    import model as GM
    from model import GMConfig, MambaGM, bf16_linears
    import triton_scan as T
    cfg = GMConfig(**{**cfg0, "use_triton_scan": True, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(sd)
    m = m.cuda().eval()
    MB.INFER_SCAN = "norot"
    MB.prime_rot(m)
    xb = [t[:bs] for t in x]
    r = {"bs": bs, "kernel": {}, "forward": {}, "cmp": {}}
    d0 = (T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES, T.RAY_STEP)
    GM.RAY_INFER2 = ""
    T.RAY_STEP = ""
    T.SCAN_STAGES = 1

    def kprof(fn, n, key):
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
        out = {}
        for e in prof.key_averages():
            t = getattr(e, "device_time_total", None)
            if t is None:
                t = getattr(e, "cuda_time_total", 0)
            if t and e.key:
                out[e.key] = (t / n / 1000.0, e.count // n)
        return out if key is None else sum(t for kk, (t, _) in out.items() if key in kk)

    # 1. kernel level, every layer's real inputs
    caps = []
    orig = T.triton_scan_rays_infer

    def spy(*a, **k):
        caps.append(([t.clone() if torch.is_tensor(t) else t for t in a], dict(k)))
        return orig(*a, **k)
    T.triton_scan_rays_infer = spy
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m(*xb)
    T.triton_scan_rays_infer = orig
    r["layers"] = len(caps)
    refs = [orig(*a, **{**k, "bd": 16, "warps": 1, "step": ""}) for a, k in caps]
    rows = []
    for mode in ("", "7", "h"):
        for bd in (8, 16, 32):
            for w in (1, 2, 4):
                row = {"mode": mode or "old", "bd": bd, "warps": w}
                try:
                    kw = {"bd": bd, "warps": w, "step": mode}
                    ys = [orig(*a, **{**k, **kw}) for a, k in caps]
                    row["bitwise"] = all(torch.equal(u, v) for u, v in zip(ys, refs))
                    row["max_abs"] = max(float((u - v).abs().max()) for u, v in zip(ys, refs))
                    row["max_rel"] = max(float((u - v).abs().max() / v.abs().max().clamp_min(1e-30)) for u, v in zip(ys, refs))
                    row["finite"] = all(bool(torch.isfinite(u).all()) for u in ys)

                    def f(kw=kw):
                        for a, k in caps:
                            orig(*a, **{**k, **kw})
                    row["ms"] = round(kprof(f, 20, "_ray_infer"), 4)
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
                rows.append(row)
                print("step", row, flush=True)
    r["kernel"]["sweep"] = rows
    best = {}
    for mode in ("", "7", "h"):
        ok = sorted((rw for rw in rows if rw["mode"] == (mode or "old") and "ms" in rw and rw["finite"]
                     and rw["max_rel"] < 2e-2), key=lambda rw: rw["ms"])
        best[mode] = (ok[0]["bd"], ok[0]["warps"]) if ok else None
    r["best"] = {k or "old": v for k, v in best.items()}
    del caps, refs

    # 2. the compiled forward, bf16_linears as the engine
    msb = copy.deepcopy(m)
    del m
    bf16_linears(msb)
    MB.prime_rot(msb)
    T.SCAN_BD, T.SCAN_WARPS = 16, 1
    outs = {"eager_old": run(msb, x)}
    for name, mode in (("old", ""), ("s7", "7"), ("h", "h")):
        conf = (16, 1) if not mode else best[mode]
        if conf is None:
            r["forward"][name] = "skipped: no finite config within 2e-2"
            continue
        T.RAY_STEP = mode
        T.SCAN_BD, T.SCAN_WARPS = conf
        try:
            torch._dynamo.reset()
            cm = torch.compile(msb, mode="default", dynamic=False)
            outs[name] = run(cm, x)

            def f(cm=cm):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return cm(*xb)
            fr = {"conf": list(conf), "ms": round(timeit(f, n=50), 3)}
            kp = kprof(f, 20, None)
            fr["kernel_ms"] = round(sum(t for t, _ in kp.values()), 3)
            fr["scan_ms"] = round(sum(t for kk, (t, _) in kp.items() if "_ray_infer" in kk), 3)
            fr["top"] = [[kk[:110], round(t, 4), c] for kk, (t, c) in sorted(kp.items(), key=lambda kv: -kv[1][0])[:8]]
            r["forward"][name] = fr
            del cm
        except Exception as e:
            r["forward"][name] = f"failed: {type(e).__name__}: {str(e)[:400]}"
        print("step forward", name, {kk: v for kk, v in r["forward"][name].items() if kk != "top"}
              if isinstance(r["forward"][name], dict) else r["forward"][name], flush=True)
    for a_, b_ in (("eager_old", "old"), ("old", "s7"), ("old", "h")):
        if a_ in outs and b_ in outs:
            c = cmp(outs[a_], outs[b_])
            c.append({"policy_top1_agree": round(float((outs[a_][0].argmax(-1) == outs[b_][0].argmax(-1)).float().mean()), 6),
                      "mean_abs": [float((u - v).abs().mean()) for u, v in zip(outs[a_], outs[b_])]})
            r["cmp"][f"{a_}_vs_{b_}"] = c
            print("step cmp", f"{a_}_vs_{b_}", c, flush=True)
    T.SCAN_BD, T.SCAN_WARPS, T.SCAN_STAGES, T.RAY_STEP = d0
    MB.INFER_SCAN = ""
    res["step"] = r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="norot,cost")
    ap.add_argument("--modes", default="seq,rays,half,xrays,xknight")
    a = ap.parse_args()
    from uci_gm import load
    dev = torch.device("cuda")
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    model = load(a.ckpt, dev)
    x = inputs(positions(512), dev)
    parts = a.parts.split(",")
    if "norot" in parts:
        part_norot(model, x, res)
    cfg0 = {k: v for k, v in torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"].items()}
    res["cfg"] = {k: cfg0.get(k) for k in ("d_model", "n_layer", "d_state", "expand", "n_global", "scan_mode", "smolgen_every", "tactics")}
    del model
    torch.cuda.empty_cache()
    if "cost" in parts:
        part_cost(cfg0, x, res, a.modes.split(","))
    if "prof" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_prof(cfg0, sd, x, res)
    if "tune" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_tune(cfg0, sd, x, res)
    if "det" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_det(cfg0, sd, x, res)
    if "wdiff" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_wdiff(cfg0, sd, x, res)
    if "wsel" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_wsel(cfg0, sd, x, res)
    if "fused" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_fused(cfg0, sd, x, res)
    if "featcost" in parts:
        part_featcost(cfg0, x, res)
    if "ray2" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_ray2(cfg0, sd, x, res)
    if "ray2t" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_ray2t(cfg0, sd, x, res)
    if "step" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_step(cfg0, sd, x, res)
    if "trcfg" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_trcfg(cfg0, sd, x, res)
    if "raytrain" in parts:
        # test_rays.gpu_train with this checkpoint's size and weights (scan mode xknight)
        import test_rays
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        res["raytrain"] = test_rays.gpu_train(sd, cfg0)
    if "batch" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_batch(cfg0, sd, x, res)
    if "rays" in parts:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
        part_rays(cfg0, sd, x, res, [m for m in a.modes.split(",") if m in ("seq", "xrays", "xknight", "rays", "half")])
    json.dump(res, open(a.out, "w"), indent=1)
    print("PROBE OK")


if __name__ == "__main__":
    main()

"""Where a world-model (WM) tree step's time goes, and how much of it is fixed per-call latency
rather than work (the step reads little weight memory, so it is latency-bound). Measured on one
GPU with random weights of the wm500b shape (speed does not depend on the weights):

  1. the full tree step (mars_tree.TreeStep: pool gather, WorldModel.step, pool write, legal-move
     heads) as a CUDA-graph replay at B = 64 .. 1024;
  2. its parts as separate graphs at B = 64: token, trunk (12 layers), heads, pool gather/write;
  3. the kernel count of one eager step (each kernel costs a few us even inside a graph);
  4. the same with torch.compile on the parts around the fused SSM kernel (norms, MLPs, tokens,
     heads), checked against the uncompiled outputs;
  5. the evaluator (the real checkpoint, PUCT-RS's compiled bucket 64) for the ratio;
  6. overlap: the evaluator and WM tree steps replayed on two CUDA streams at once.

    python mn_prof.py --ckpt EVAL.pt --out mn_prof.json [--d-state 12 --track 3]
"""
import argparse, json, os, sys, time, types

import numpy as np
import torch
import torch._dynamo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from world_model import WorldModel, WMConfig  # noqa: E402
from mars_tree import StatePool, TreeStep  # noqa: E402

FENS = ["r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r2q1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9",
        "2rq1rk1/pb1nbppp/1p2pn2/2pp4/2PP4/1PN1PN2/PB1QBPPP/2R2RK1 w - - 0 12",
        "8/5pk1/6p1/3R4/5P2/6P1/r5KP/8 w - - 0 40"]


SMOKE = False      # --cpu-smoke: every measured function runs once eagerly on the CPU (code check)


def sync():
    if not SMOKE:
        torch.cuda.synchronize()


def gtime(fn, reps=50):
    """ms per call of fn captured as a CUDA graph (fn takes no arguments)."""
    if SMOKE:
        with torch.no_grad():
            fn()
        return 0.0
    side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def kernels(fn):
    """CUDA kernels launched by one eager call of fn, and their total CUDA time (ms)."""
    if SMOKE:
        return 0, 0.0
    from torch.profiler import profile, ProfilerActivity
    with torch.no_grad():
        fn(); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            fn(); torch.cuda.synchronize()
    ev = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    us = sum(e.cuda_time_total if hasattr(e, "cuda_time_total") else e.device_time_total for e in ev)
    return len(ev), us / 1e3


def leaves(B, dev):
    """B real (key, parent key, legal codes) rows from children of FENS positions."""
    import chess
    sys.path.insert(0, os.path.join(HERE, "data"))
    from chessbench_map import board_key, move_code
    rows = []
    for f in FENS:
        b = chess.Board(f)
        for m in b.legal_moves:
            c = b.copy(); c.push(m)
            if c.is_game_over():
                continue
            rows.append((np.frombuffer(board_key(c.fen()), np.uint8), np.frombuffer(board_key(b.fen()), np.uint8),
                         int(c.is_check()), [move_code(x.uci()) for x in c.legal_moves]))
    rows = (rows * (B // len(rows) + 1))[:B]
    keys = np.stack([r[0] for r in rows]); pkeys = np.stack([r[1] for r in rows])
    chk = np.array([r[2] for r in rows]); counts = np.array([len(r[3]) for r in rows])
    codes = np.concatenate([np.array(r[3]) for r in rows])
    return keys, pkeys, chk, counts, codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--d-state", type=int, default=12)
    ap.add_argument("--track", type=int, default=3)
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--sections", default="1,23,4,5",
                    help="comma-separated sections to run: 1 tree step, 23 its parts, 4 evaluator, "
                         "5 two-stream overlap, 6 per-layer compile, 7 anchor prime cost per prime_k")
    a = ap.parse_args()
    run = set(a.sections.split(","))
    global SMOKE
    SMOKE = a.cpu_smoke
    dev = torch.device("cpu" if SMOKE else "cuda")
    torch.manual_seed(0)
    out = {"gpu": "cpu-smoke" if SMOKE else torch.cuda.get_device_name(0), "torch": torch.__version__}
    cfg = WMConfig(d_state=a.d_state, n_track=a.track)
    wm = WorldModel(cfg).to(dev).eval()
    out["wm_params_M"] = sum(p.numel() for p in wm.parameters()) / 1e6
    pool = StatePool(wm, 4096, dev)
    eng = types.SimpleNamespace(pool=pool, wm=wm, device=dev, amp=not SMOKE, leaf="q", drift_diag=False)
    for k, name, fn in (("1", "tree_step", lambda: section1(out, eng, dev)),
                        ("23", "parts", lambda: section23(out, eng, wm, pool, cfg, dev)),
                        ("4", "evaluator", lambda: section4(out, a, dev)),
                        ("5", "overlap", lambda: section5(out, a, eng, dev)),
                        ("6", "layer_compile", lambda: section6(out, eng, wm, pool, cfg, dev)),
                        ("7", "prime_k", lambda: section7(out, a, dev))):
        if k not in run:
            continue
        try:
            fn()
        except Exception as e:
            out[name + "_error"] = f"{type(e).__name__}: {e}"[:400]; print(out[name + "_error"], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


def section6(out, eng, wm, pool, cfg, dev):
    """torch.compile of each layer's whole step (projections, the fused SSM kernel, gating, MLP), not
    only the parts around it: trunk ms and kernel count at B lines, outputs against the uncompiled step."""
    res = {}
    torch._dynamo.config.cache_size_limit = 128
    for B in ((64,) if SMOKE else (64, 256, 1024)):
        x0 = torch.randn(B, cfg.d_model, device=dev)
        idx = torch.arange(B, device=dev)

        def trunk(steps):
            def f():
                st = pool.gather(idx)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=not SMOKE):
                    x = x0
                    for step, s in zip(steps, st):
                        x, _ = step(x, s)
                    return x.float()
            return f
        plain = [layer.step for layer in wm.layers]
        with torch.no_grad():
            ref = trunk(plain)()
        r = {"plain_ms": gtime(trunk(plain))}
        r["plain_kernels"], _ = kernels(trunk(plain))
        for mode in ("default", "max-autotune-no-cudagraphs"):
            try:
                torch._dynamo.reset()
                comp = [torch.compile(layer.step, mode=mode, dynamic=False) for layer in wm.layers]
                with torch.no_grad():
                    y = trunk(comp)()
                r[mode] = {"ms": gtime(trunk(comp)), "max_abs_diff": float((y - ref).abs().max()),
                           "rel": float((y - ref).norm() / ref.norm())}
                r[mode]["kernels"], _ = kernels(trunk(comp))
            except Exception as e:
                r[mode] = {"error": f"{type(e).__name__}: {e}"[:300]}
        res[B] = r
        print("layer-step compile B", B, json.dumps(r), flush=True)
    out["layer_compile"] = res


def section7(out, a, dev):
    """The anchor prime's cost per batch size for prime_k = 64 / 8 / 2 / 0 (fresh weights, same shapes)."""
    res = {}
    for k in (64, 8, 2, 0):
        # Triton scan on CUDA, as mars_wm.load_wm loads it; the config default (off) primes through the
        # slow reference loop
        wm = WorldModel(WMConfig(d_state=a.d_state, n_track=a.track, prime_k=k,
                                 use_triton_scan=dev.type == "cuda")).to(dev).eval()
        r = {}
        for B in ((4,) if SMOKE else (1, 16, 64, 256)):
            th = torch.randn(B, 64, wm.cfg.d_teacher, device=dev)
            pieces = torch.randint(0, 13, (B, 64), device=dev)
            glob = torch.rand(B, 15, device=dev); extra = torch.rand(B, 2, device=dev)

            def f():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=not SMOKE):
                    return wm.prime(th, pieces, glob, extra)
            with torch.no_grad():
                r[B] = gtime(f)
        res[k] = r
        print("prime ms, prime_k", k, r, flush=True)
        del wm
    out["prime_ms"] = res


def section1(out, eng, dev):

    res = {}
    for B in ((64,) if SMOKE else (64, 128, 256, 512, 1024)):
        ts = TreeStep(eng, B, graph=not SMOKE)
        keys, pkeys, chk, counts, codes = leaves(B, dev)
        ply = np.ones(B, np.int64); ps = np.arange(B) % 512
        ts.run(keys, pkeys, chk, counts, ply, ps, 1024, codes)
        sync(); t0 = time.perf_counter()
        for _ in range(30):
            ts.run(keys, pkeys, chk, counts, ply, ps, 1024, codes)
        res[B] = (time.perf_counter() - t0) / 30 * 1e3
        # replay alone (no host packing, no copies)
        res[f"{B}_replay"] = gtime(ts._body)
        del ts
    out["tree_step_ms"] = res
    print("tree step ms (run incl. host packing) / replay only:", res, flush=True)


def section23(out, eng, wm, pool, cfg, dev):
    B = 64
    pieces = torch.randint(0, 13, (B, 64), device=dev); prev = pieces.clone()
    prev[:, :2] = torch.randint(0, 13, (B, 2), device=dev)
    glob = torch.rand(B, 15, device=dev); extra = torch.rand(B, 2, device=dev)
    ply = torch.ones(B, dtype=torch.long, device=dev)
    idx = torch.arange(B, device=dev)
    st = pool.gather(idx)
    d = cfg.d_model
    ac = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=not SMOKE)  # noqa: E731

    def p_token():
        with ac():
            return wm.board_token(pieces, glob, extra, ply, prev)
    x0 = p_token()

    def p_trunk():
        with ac():
            x = wm.tok_norm(x0)
            for layer, s in zip(wm.layers, st):
                x, _ = layer.step(x, s)
            return wm.norm(x)
    y0 = p_trunk()

    def p_layer_mamba():
        with ac():
            from wm_kernels import step_fused, step_ref
            f = step_ref if SMOKE else step_fused
            return f(wm.layers[0].mamba, wm.layers[0].norm1(x0), st[0])

    def p_layer_mlp():
        with ac():
            return wm.layers[0].mlp(wm.layers[0].norm2(x0))

    def p_heads():
        with ac():
            return wm.heads(y0, x0, pieces)

    def p_pool():
        s = [tuple(t.index_select(0, idx) for t in L) for L in pool.layers]
        for L, nw in zip(pool.layers, s):
            for t, v in zip(L, nw):
                t.index_copy_(0, idx + 1024, v)
    parts = {}
    for name, fn in (("token", p_token), ("trunk12", p_trunk), ("layer_mamba", p_layer_mamba),
                     ("layer_mlp", p_layer_mlp), ("heads", p_heads), ("pool_rw", p_pool)):
        parts[name] = {"graph_ms": gtime(fn)}
        parts[name]["kernels"], parts[name]["eager_cuda_ms"] = kernels(fn)
    out["parts_b64"] = parts
    print("parts at B=64:", json.dumps(parts), flush=True)

    # torch.compile around the fused SSM kernel; outputs checked
    comp = {}
    if SMOKE:
        out["compiled"] = comp
        return
    try:
        torch._dynamo.config.cache_size_limit = 64
        ref = [t.float().clone() for t in p_heads()]
        for layer in wm.layers:
            layer.mlp = torch.compile(layer.mlp, mode="max-autotune-no-cudagraphs", dynamic=False)
        wm.heads = torch.compile(wm.heads, mode="max-autotune-no-cudagraphs", dynamic=False)
        wm.board_token = torch.compile(wm.board_token, mode="max-autotune-no-cudagraphs", dynamic=False)
        new = [t.float() for t in p_heads()]
        comp["heads_max_abs_diff"] = max(float((x - y).abs().max()) for x, y in zip(ref, new))
        for name, fn in (("token", p_token), ("trunk12", p_trunk), ("layer_mlp", p_layer_mlp), ("heads", p_heads)):
            comp[name] = {"graph_ms": gtime(fn)}
            comp[name]["kernels"], _ = kernels(fn)
        for B2 in (64, 256, 1024):
            ts = TreeStep(eng, B2, graph=True)
            keys, pkeys, chk, counts, codes = leaves(B2, dev)
            ts.run(keys, pkeys, chk, counts, np.ones(B2, np.int64), np.arange(B2) % 512, 1024, codes)
            comp[f"tree_{B2}_replay"] = gtime(ts._body)
            del ts
    except Exception as e:
        comp["error"] = f"{type(e).__name__}: {e}"[:400]
    out["compiled"] = comp
    print("compiled:", json.dumps(comp), flush=True)


def section4(out, a, dev):
    if a.ckpt and not SMOKE:
        from uci_gm import load
        from eval_graph import GraphedEvaluator
        model = load(a.ckpt, dev)
        keys, _, _, counts, codes = leaves(64, dev)
        ev = {}
        for mode in ("", "default"):
            ge = GraphedEvaluator(model, dev, graphs=True, compile=mode, compile_buckets=(64,))
            ge.run(keys, counts, codes)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(30):
                ge.run(keys, counts, codes)
            ev[mode or "plain"] = (time.perf_counter() - t0) / 30 * 1e3
            if mode == "":
                st_ = ge._step(64)
                ev["plain_kernels"], ev["plain_eager_cuda_ms"] = kernels(st_._body)
        out["evaluator_b64_ms"] = ev
        print("evaluator b64 ms:", ev, flush=True)


def section5(out, a, eng, dev):
    """Overlap: graph replays of the compiled evaluator bucket 64 on one stream and k WM tree steps of
    B lines on another (k = how many fit in one evaluator batch alone), against each alone. The
    evaluator at batch 64 leaves most of the GPU idle, so WM steps beside it may come nearly free."""
    if SMOKE or not a.ckpt:
        return
    from uci_gm import load
    from eval_graph import GraphedEvaluator
    model = load(a.ckpt, dev)
    keys, _, _, counts, codes = leaves(64, dev)
    ge = GraphedEvaluator(model, dev, graphs=True, compile="default", compile_buckets=(64,))
    ge.run(keys, counts, codes)
    est = ge._step(64)

    def alone(g, n=40):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            g.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3
    res = {}
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    for B in (64, 256, 1024):
        ts = TreeStep(eng, B, graph=True)
        kk, pk, chk, cnt, cds = leaves(B, dev)
        ts.run(kk, pk, chk, cnt, np.ones(B, np.int64), np.arange(B) % 512, 1024, cds)
        e_ms, w_ms = alone(est.graph), alone(ts.graph)
        k = max(1, int(e_ms / w_ms))
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(40):
            with torch.cuda.stream(s1):
                est.graph.replay()
            with torch.cuda.stream(s2):
                for _ in range(k):
                    ts.graph.replay()
        torch.cuda.synchronize()
        both = (time.perf_counter() - t0) / 40 * 1e3
        res[B] = {"eval_ms": e_ms, "wm_ms": w_ms, "wm_steps_per_eval": k, "together_ms": both,
                  "slowdown_vs_eval_alone": both / e_ms, "slowdown_vs_serial": both / (e_ms + k * w_ms),
                  "wm_nodes_per_eval_batch": k * B}
        del ts
    out["overlap"] = res
    print("overlap (evaluator bucket 64 compiled + WM tree steps on a second stream):", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

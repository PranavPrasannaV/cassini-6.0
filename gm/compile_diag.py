"""Time the compiled evaluator's bucket-64 CUDA-graph replay under different compile setups.

By default, in one process with the compile caches cleared between variants (torch._dynamo.reset), this times bucket
64's graph replay, the same forward without the graph, and the compile time for: no compile; one shape compiled; all
seven bucket shapes compiled in a row (as the engine does); in each compile mode.

    python compile_diag.py --ckpt CKPT --out cd.json

--engine MODES instead builds PuctRS as compile_check does (modes in order, in one process, no reset) and times,
inside the engine: its own bucket-64 graph replay, GraphedEvaluator.run, and timed searches split into select / GPU /
expand per batch.

    python compile_diag.py --ckpt CKPT --engine base,default --out ce.json
"""
import argparse, json, os, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from eval_graph import EvalStep  # noqa: E402
from infer_prof import leaves, step_inputs  # noqa: E402

SHAPES = (1, 2, 4, 8, 16, 32, 64)


def replay_ms(st, reps=50):
    for _ in range(5):
        st.graph.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        st.graph.replay()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t0) / reps


def variant(model, dev, fens, mode, shapes):
    """Compile (mode '' = none) and capture `shapes` in order; -> (seconds, ms at 64, eager ms at 64)."""
    import torch._dynamo
    torch._dynamo.reset()
    for k in ("cache_size_limit", "recompile_limit"):
        if hasattr(torch._dynamo.config, k):
            setattr(torch._dynamo.config, k, 64)
    fwd = torch.compile(model, mode=mode, dynamic=False) if mode else model
    t0 = time.time()
    steps = {}
    for B in shapes:
        steps[B] = EvalStep(fwd, dev, B, graph=True)
    secs = time.time() - t0
    st = steps[64]
    step_inputs(st, *leaves(64, fens))
    g = replay_ms(st)
    # the same forward without the graph, to see what the graph adds or hides
    e = EvalStep(fwd, dev, 64, graph=False)
    step_inputs(e, *leaves(64, fens))
    with torch.no_grad():
        for _ in range(3):
            e._body()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(20):
            e._body()
        torch.cuda.synchronize()
    eager = 1e3 * (time.perf_counter() - t1) / 20
    del steps, e
    torch.cuda.empty_cache()
    return secs, g, eager


def engine(model, dev, fens, mode, n_search=12, secs=2.3):
    """PuctRS(compile=mode) as compile_check builds it; timings inside the engine."""
    import chess
    import numpy as np
    from puct_rs import PuctRS
    eng = PuctRS(model, dev, syzygy=None, compile=mode)
    t0 = time.time(); eng.warmup(); start = time.time() - t0
    st = eng.ev.steps[(64, True, eng.leaf)]
    keys, codes, counts = leaves(64, fens)
    step_inputs(st, keys, codes, counts)
    r = {"startup_s": start, "replay_ms_64": replay_ms(st)}
    for _ in range(3):
        eng.ev.run(keys, counts, codes)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(40):
        eng.ev.run(keys, counts, codes)
    r["run_ms_64"] = 1e3 * (time.perf_counter() - t1) / 40
    eng.prof = dict.fromkeys(eng.prof, 0.0)
    nodes = []
    for f in fens[:n_search]:
        _, info = eng.search(chess.Board(f), sims=10 ** 7, deadline=time.time() + secs)
        nodes.append(info["nodes"])
    P, nb = eng.prof, max(eng.prof["batches"], 1)
    r.update(nodes_mean=float(np.mean(nodes)), batches=P["batches"], leaves_per_batch=P["leaves"] / nb,
             select_ms=1e3 * P["select"] / nb, gpu_ms=1e3 * P["gpu"] / nb, expand_ms=1e3 * P["expand"] / nb)
    del eng, st
    torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fens", default=os.path.join(HERE, "data", "chain_fens.txt"))
    ap.add_argument("--engine", default="", help="comma list of modes, 'base' = no compile")
    ap.add_argument("--out", default="compile_diag.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    model = load(a.ckpt, dev)
    fens = [l.split(";")[0].strip() for l in open(a.fens) if l.strip()]
    R = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    if a.engine:
        for mode in a.engine.split(","):
            try:
                R[mode] = engine(model, dev, fens, "" if mode == "base" else mode)
            except Exception as ex:
                R[mode] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
            print(mode, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in R[mode].items()}, flush=True)
            json.dump(R, open(a.out, "w"), indent=1)
        return
    plan = [("base", "", (64,)),
            ("ma_one", "max-autotune-no-cudagraphs", (64,)),
            ("ma_all", "max-autotune-no-cudagraphs", SHAPES),
            ("def_one", "default", (64,)),
            ("def_all", "default", SHAPES),
            ("ma_one_again", "max-autotune-no-cudagraphs", (64,))]   # warm caches: start-up floor
    for name, mode, shapes in plan:
        try:
            s, g, e = variant(model, dev, fens, mode, shapes)
            R[name] = {"compile_s": s, "graph_ms_64": g, "eager_ms_64": e}
        except Exception as ex:
            R[name] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        print(name, R[name], flush=True)
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

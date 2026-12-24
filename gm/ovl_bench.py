"""V10 D1 GPU check and speed (2026-11-07): PUCT-RS with and without --overlap, the round D engine's settings
(compile default, nncache 300k; the job sets the preset's CM_* environment), on game positions at a fixed time a move.

1. eval_graph launch / collect == run, bit for bit, on the GPU (CUDA graphs, pinned copies, two batches in flight).
2. per configuration: visits a second and evaluations a second over the positions (each searched fresh for --secs),
   where the time goes (select / GPU wait / expand), and after every search: no deferred leaf left, exact sums.

    python ovl_bench.py --ckpt CK --fens data/transpo_fens.txt --secs 2.5 --n 60 --out OUT.json
"""
import argparse, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import mars_tree  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from uci_gm import load  # noqa: E402

CONFIGS = {
    "plain": dict(batch=64, compile_buckets=(64,)),
    "ovl64": dict(batch=64, compile_buckets=(64,), overlap=True),
    "ovl32": dict(batch=32, compile_buckets=(32,), overlap=True),
    "ovl48": dict(batch=48, compile_buckets=(64,), overlap=True),
    # 2026-11-12: larger leaf batches and inductor's max-autotune (H100 GEMM efficiency; never measured for v6)
    "b96": dict(batch=96, compile_buckets=(96,)),
    "b128": dict(batch=128, compile_buckets=(128,)),
    "mat": dict(batch=64, compile_buckets=(64,), compile="max-autotune-no-cudagraphs"),
    "mat128": dict(batch=128, compile_buckets=(128,), compile="max-autotune-no-cudagraphs"),
    # 2026-11-13: model.FUSE (CM_FUSE, the release's fused inference path; cmkern CUDA kernels at 4) in the research
    # engine, with and without torch.compile; never measured on the H100 or against the compiled engine
    "f2c": dict(batch=64, compile_buckets=(64,), fuse=2),
    "f4c": dict(batch=64, compile_buckets=(64,), fuse=4),
    "f2": dict(batch=64, compile_buckets=(64,), fuse=2, compile=""),
    "f4": dict(batch=64, compile_buckets=(64,), fuse=4, compile=""),
}
# V10 D3 (2026-11-12): the same engines with CM_FP8=1 (fp8lin.py); their outputs are compared with plain's on the
# same positions (top prior / top-Q move agreement, |dQ|, |dvalue|)
FP8 = {"fp8": "plain", "fp8ovl": "ovl64", "int8": "plain", "int8ovl": "ovl64"}


def ev_outputs(eng, keys, codes, counts):
    """the evaluator's (priors, Q, values) for every position, 64 at a time"""
    off = np.r_[0, np.cumsum(counts)]
    outs = []
    for s in range(0, len(counts), 64):
        e = min(s + 64, len(counts))
        outs.append(eng.ev.run(keys[s:e], counts[s:e], codes[off[s]:off[e]]))
    return [np.concatenate(x) for x in zip(*outs)], off


def agreement(ref, out, off):
    pr0, q0, v0 = ref
    pr1, q1, v1 = out
    n = len(off) - 1
    tp = tq = 0
    for i in range(n):
        a, b = off[i], off[i + 1]
        tp += int(np.argmax(pr0[a:b]) == np.argmax(pr1[a:b]))
        tq += int(np.argmax(q0[a:b]) == np.argmax(q1[a:b]))
    dq = np.abs(q0 - q1)
    return {"positions": n, "top_prior_agree": round(tp / n, 4), "top_q_agree": round(tq / n, 4),
            "dq_mean": round(float(dq.mean()), 5), "dq_max": round(float(dq.max()), 4),
            "dprior_l1_mean": round(float(np.abs(pr0 - pr1).sum() / n), 5),
            "dv_mean": round(float(np.abs(v0 - v1).mean()), 5), "dv_max": round(float(np.abs(v0 - v1).max()), 4)}


def keys_of(fens):
    ts = [mars_tree.gmcore.Tree(f, None) for f in fens]
    lg = [np.asarray(t.root_legal(), np.int64) for t in ts]
    keys = np.ascontiguousarray(np.stack([np.frombuffer(t.root_key(), np.uint8) for t in ts]))
    return keys, np.concatenate(lg), np.array([len(x) for x in lg], np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fens", required=True)
    ap.add_argument("--secs", type=float, default=2.5)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--configs", default="plain,ovl64,ovl32,ovl48")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    fens = [x.strip() for x in open(a.fens) if x.strip()]
    res = {"gpu": torch.cuda.get_device_name(0), "secs": a.secs, "n": a.n, "env": {k: v for k, v in os.environ.items()
                                                                                   if k.startswith("CM_")}}
    akeys, acodes, acounts = keys_of(fens)
    ref = None
    for name in a.configs.split(","):
        kw = dict(CONFIGS[FP8.get(name, name)])
        comp = kw.pop("compile", "default")
        import model as _gm_model
        _gm_model.FUSE = int(kw.pop("fuse", int(os.environ.get("CM_FUSE", "0") or 0)))
        if name in FP8:
            os.environ["CM_FP8"] = "int8" if name.startswith("int8") else "1"
        else:
            os.environ.pop("CM_FP8", None)
        model = load(a.ckpt, dev)
        eng = PuctRS(model, dev, syzygy="/mnt/syzygy" if os.path.isdir("/mnt/syzygy") else None, compile=comp,
                     nncache=300000, **kw)
        t = time.time()
        eng.warmup()
        warm = time.time() - t
        if "check" not in res:                      # 1. launch / collect == run on the GPU
            keys, codes, counts = keys_of(fens[:128])
            off = np.r_[0, np.cumsum(counts)]
            ref = eng.ev.run(keys[:64], counts[:64], codes[:off[64]])
            h1 = eng.ev.launch(keys[:64], counts[:64], codes[:off[64]])
            h2 = eng.ev.launch(keys[64:], counts[64:], codes[off[64]:])
            o2, o1 = eng.ev.collect(h2), eng.ev.collect(h1)
            ref2 = eng.ev.run(keys[64:], counts[64:], codes[off[64]:])
            res["check"] = bool(all(np.array_equal(x, y) for x, y in zip(o1, ref)) and
                                all(np.array_equal(x, y) for x, y in zip(o2, ref2)))
            print(f"launch / collect == run on the GPU: {res['check']}", flush=True)
        acc = None
        out, aoff = ev_outputs(eng, akeys, acodes, acounts)
        if name == "plain":
            ref = out
        elif ref is not None:
            acc = agreement(ref, out, aoff)
            print(f"{name} vs plain: {json.dumps(acc)}", flush=True)
        for k in eng.prof:
            eng.prof[k] = 0.0
        nps, eps, bad = [], [], 0
        for f in fens[:a.n]:
            b = chess.Board(f)
            t0 = time.time()
            mv, info = eng.search(b, sims=10 ** 8, deadline=t0 + a.secs)
            dt = time.time() - t0
            if "nodes" not in info:
                continue
            tr = eng.last_tree
            _, nv, _ = tr.root_stats()
            nd, ids = tr.deferred_info()
            dw, dn = tr.sums_error()
            bad += int(nd != 0 or len(ids) != 0 or dw > 1e-2 or dn != 0)
            nps.append(float(np.sum(nv)) / dt); eps.append(info["evals"] / dt)
        P = eng.prof
        tot = P["select"] + P["gpu"] + P["expand"]
        res[name] = {"kw": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                     "nps_mean": round(float(np.mean(nps)), 1), "nps_median": round(float(np.median(nps)), 1),
                     "evals_per_s": round(float(np.mean(eps)), 1), "searches": len(nps), "bad_trees": bad,
                     "cache_hit": round(eng.cache_hits / max(eng.cache_leaves, 1), 3), "warmup_s": round(warm, 1),
                     "time_frac": {k: round(P[k] / max(tot, 1e-9), 3) for k in ("select", "gpu", "expand")},
                     "ms_per_batch": round(1000 * tot / max(P["batches"], 1), 2), "leaves_per_batch": round(P["leaves"] / max(P["batches"], 1), 1),
                     "fp8_linears": getattr(eng.ev, "fp8", 0), "vs_plain": acc}
        print(name, json.dumps(res[name]), flush=True)
        del eng, model
        torch.cuda.empty_cache()
    base = res.get("plain", {}).get("nps_mean")
    if base:
        for name in a.configs.split(","):
            if name != "plain" and name in res:
                res[name]["speedup"] = round(res[name]["nps_mean"] / base, 3)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: (v.get("nps_mean"), v.get("speedup")) for k, v in res.items() if isinstance(v, dict) and "nps_mean" in v}))


if __name__ == "__main__":
    main()

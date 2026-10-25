"""Compare the evaluator in fp32, bf16 and fp16 (the Precision option's path for pre-Ampere GPUs): output differences,
top-move agreement, overflow and speed, then UCI searches at bf16 vs fp16.

fp16 keeps 10 mantissa bits to bf16's 7 but tops out at 65504, so the checks are:
  1. evaluator outputs (priors, Q, leaf values) of the weights through GraphedEvaluator, each precision in its own
     process (graphed, as in play; fp32 = the same weights, no autocast, eager, the reference): max / mean
     differences, top-prior and top-Q move agreement, non-finite counts, evaluator speed;
  2. headroom: the largest finite |output| of any module, and non-finite outputs, in eager forwards with hooks;
  3. search: cassini.py over UCI at Precision bf16 and fp16 on the same positions, go nodes N: same move, score.
    python fp16_check.py --weights W [--positions 2048] [--search 60] [--nodes 4000] [--json out.json] [--device cpu]
(--device cpu: a plumbing test only; no autocast there, so every precision is fp32.)
"""
import argparse, json, os, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.dirname(HERE)
ENTRY = os.path.join(HERE, "cassini.py")


def child(a):
    """One precision: dump the evaluator outputs of a.fens' positions to a.out (.npz) and stats to a.out + .json."""
    os.environ["CM_BF16W"] = "1" if a.prec in ("bf16", "fp16") and a.device == "cuda" else "0"
    os.environ["CM_AMP_DTYPE"] = a.prec if a.prec in ("bf16", "fp16") else "bf16"
    sys.path.insert(0, os.path.join(GM, "data")); sys.path.insert(0, GM); sys.path.insert(0, HERE)
    import torch, chess
    import cassini
    from eval_graph import GraphedEvaluator
    from chessbench_map import board_key, move_code
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    fens = [l.strip() for l in open(a.fens) if l.strip()]
    m = cassini.load_net(a.weights, dev)[0]
    graphs = a.prec != "fp32" and dev.type == "cuda"
    ev = GraphedEvaluator(m, dev, graphs=graphs, leaf="q")
    if a.prec == "fp32":
        for B in sorted({min(b for b in ev.BUCKETS if b >= n) for n in (64, len(fens) % 64 or 64)}):
            ev._step(B).amp = False              # eager: read every call, so this is the fp32 reference
    batches = []
    for s in range(0, len(fens), 64):
        part = fens[s:s + 64]
        keys = np.stack([np.frombuffer(board_key(f), np.uint8) for f in part])
        ms = [list(chess.Board(f).legal_moves) for f in part]
        counts = np.array([len(x) for x in ms], np.int64)
        codes = np.array([move_code(mv.uci()) for x in ms for mv in x], np.int64)
        batches.append((keys, counts, codes))
    with torch.no_grad():
        ev.run(*batches[0])                      # warm-up (graph capture)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        outs = [ev.run(*b) for b in batches]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        secs = time.time() - t0
    pr, qv, val = (np.concatenate(x) for x in zip(*outs))
    counts = np.concatenate([b[1] for b in batches])
    np.savez(a.out, pr=pr, q=qv, val=val, counts=counts)
    # headroom: eager forwards of the first batches with a hook on every module (the same weights and autocast)
    hev = ev if not graphs else GraphedEvaluator(m, dev, graphs=False, leaf="q")
    top, nonfin = {}, {}

    def hook(name):
        def f(mod, inp, out):
            for t in (out if isinstance(out, (tuple, list)) else (out,)):
                if torch.is_tensor(t) and t.is_floating_point():
                    x = t.detach().float(); fin = torch.isfinite(x)
                    top.setdefault(name, []).append(x.abs().masked_fill(~fin, 0).amax())
                    nonfin.setdefault(name, []).append((~fin).sum())
        return f
    hs = [mod.register_forward_hook(hook(name)) for name, mod in m.named_modules() if name]
    with torch.no_grad():
        for b in batches[:a.hook_batches]:
            hev.run(*b)
    for h in hs:
        h.remove()
    mx = {k: float(torch.stack(v).max()) for k, v in top.items()}
    nf = {k: int(torch.stack(v).sum()) for k, v in nonfin.items()}
    rank = sorted(mx.items(), key=lambda kv: -kv[1])
    st = {"prec": a.prec, "device": a.device, "graphs": graphs, "positions": len(fens), "moves": int(len(pr)),
          "evals_per_s": round(len(fens) / secs, 1), "secs": round(secs, 3),
          "linear_dtypes": sorted({str(mod.weight.dtype) for mod in m.modules() if isinstance(mod, torch.nn.Linear)}),
          "nonfinite_outputs": {"prior": int((~np.isfinite(pr)).sum()), "q": int((~np.isfinite(qv)).sum()),
                                "value": int((~np.isfinite(val)).sum())},
          "hook_positions": int(sum(len(b[1]) for b in batches[:a.hook_batches])),
          "max_abs_activation": rank[0][1] if rank else None, "top_modules": rank[:12],
          "nonfinite_activations": sum(nf.values()), "nonfinite_modules": [k for k, v in nf.items() if v][:20],
          "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu", "torch": torch.__version__}
    json.dump(st, open(a.out + ".json", "w"), indent=1)


def per_position(x, counts):
    off = np.r_[0, np.cumsum(counts)]
    return [x[off[i]:off[i + 1]] for i in range(len(counts))]


def compare(a, b):
    """b against a (each a dict of the .npz arrays)."""
    pa, pb = per_position(a["pr"], a["counts"]), per_position(b["pr"], b["counts"])
    qa, qb = per_position(a["q"], a["counts"]), per_position(b["q"], b["counts"])
    fin = lambda x: np.nan_to_num(x, nan=9.0, posinf=9.0, neginf=-9.0)
    return {"prior_max_abs": float(np.abs(fin(a["pr"]) - fin(b["pr"])).max()),
            "prior_mean_abs": float(np.abs(fin(a["pr"]) - fin(b["pr"])).mean()),
            "q_max_abs": float(np.abs(fin(a["q"]) - fin(b["q"])).max()),
            "q_mean_abs": float(np.abs(fin(a["q"]) - fin(b["q"])).mean()),
            "value_max_abs": float(np.abs(fin(a["val"]) - fin(b["val"])).max()),
            "value_mean_abs": float(np.abs(fin(a["val"]) - fin(b["val"])).mean()),
            "top_prior_agree": float(np.mean([x.argmax() == y.argmax() for x, y in zip(pa, pb)])),
            "top_q_agree": float(np.mean([x.argmax() == y.argmax() for x, y in zip(qa, qb)]))}


def search(a, fens, prec, env):
    import chess, chess.engine
    eng = chess.engine.SimpleEngine.popen_uci([sys.executable, "-u", ENTRY], env=env, timeout=900)
    opts = {"WeightsFile": a.weights, "Precision": prec}
    if a.device == "cpu":
        opts["Device"] = "cpu"
    eng.configure(opts)
    t0 = time.time(); eng.ping()
    ready = time.time() - t0
    out = []
    for i, f in enumerate(fens):
        t = time.time()
        r = eng.play(chess.Board(f), chess.engine.Limit(nodes=a.nodes), info=chess.engine.INFO_SCORE, game=i)
        s = r.info.get("score")
        out.append({"move": r.move.uci() if r.move else None, "secs": round(time.time() - t, 3),
                    "cp": s.pov(chess.Board(f).turn).score(mate_score=100000) if s else None})
    eng.quit()
    return {"ready_s": round(ready, 1), "moves": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--positions", type=int, default=2048)
    ap.add_argument("--search", type=int, default=60, help="positions for the UCI search comparison (0 = skip)")
    ap.add_argument("--nodes", type=int, default=4000)
    ap.add_argument("--hook-batches", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="")
    ap.add_argument("--work", default="")
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    ap.add_argument("--fens", default="", help=argparse.SUPPRESS)
    ap.add_argument("--out", default="", help=argparse.SUPPRESS)
    ap.add_argument("--prec", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(a)
    sys.path.insert(0, HERE)
    from export_weights import fens_for_check
    work = a.work or os.path.join(os.path.dirname(os.path.abspath(a.json or "x")), "fp16_work")
    os.makedirs(work, exist_ok=True)
    fens = fens_for_check("", a.positions)
    fp = os.path.join(work, "fens.txt")
    open(fp, "w").write("\n".join(fens) + "\n")
    rep, res = {"positions": len(fens)}, {}
    t0 = time.time()
    env = dict(os.environ); env.pop("CM_AMP_DTYPE", None)
    for prec in ("fp32", "bf16", "fp16"):
        out = os.path.join(work, prec + ".npz")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", "1", "--prec", prec, "--fens", fp,
                            "--out", out, "--weights", a.weights, "--device", a.device,
                            "--hook-batches", str(a.hook_batches)], env=env, capture_output=True, text=True)
        if r.returncode:
            rep[prec] = {"failed": r.returncode, "stderr": r.stderr[-3000:]}
            print(prec, "FAILED", r.stderr[-3000:], flush=True)
            continue
        res[prec] = dict(np.load(out))
        rep[prec] = json.load(open(out + ".json"))
        print(prec, json.dumps({k: rep[prec][k] for k in ("evals_per_s", "nonfinite_outputs", "max_abs_activation",
                                                          "nonfinite_activations", "linear_dtypes")}), flush=True)
    pairs = [("bf16", "fp32"), ("fp16", "fp32"), ("fp16", "bf16")]
    rep["diff"] = {f"{x}_vs_{y}": compare(res[y], res[x]) for x, y in pairs if x in res and y in res}
    for k, v in rep["diff"].items():
        print(k, json.dumps(v), flush=True)
    if a.search:
        sf = fens_for_check("", a.positions + a.search)[a.positions:]   # positions the evaluator test did not use
        rep["search"] = {}
        for prec in ("bf16", "fp16"):
            try:
                rep["search"][prec] = search(a, sf, prec, env)
            except Exception as e:                              # record it; the evaluator results still stand
                rep["search"][prec] = {"failed": repr(e)[:500]}
            print("search", prec, "done", flush=True)
        s0, s1 = rep["search"].get("bf16", {}), rep["search"].get("fp16", {})
        if "moves" in s0 and "moves" in s1:
            m0, m1 = s0["moves"], s1["moves"]
            cpd = [abs(x["cp"] - y["cp"]) for x, y in zip(m0, m1) if x["cp"] is not None and y["cp"] is not None
                   and abs(x["cp"]) < 10000 and abs(y["cp"]) < 10000]
            rep["search_summary"] = {
                "positions": len(m0), "nodes": a.nodes,
                "same_move": sum(x["move"] == y["move"] for x, y in zip(m0, m1)),
                "cp_abs_diff_median": float(np.median(cpd)) if cpd else None,
                "cp_abs_diff_max": float(max(cpd)) if cpd else None,
                "secs_per_search": {"bf16": round(float(np.mean([x["secs"] for x in m0])), 3),
                                    "fp16": round(float(np.mean([x["secs"] for x in m1])), 3)},
                "ready_s": {"bf16": s0["ready_s"], "fp16": s1["ready_s"]}}
            print("search", json.dumps(rep["search_summary"]), flush=True)
    ok = ("fp16" in res and "bf16" in res and rep["fp16"]["nonfinite_activations"] == 0
          and all(v == 0 for v in rep["fp16"]["nonfinite_outputs"].values()))
    rep["fp16_finite"] = bool(ok)
    rep["secs"] = round(time.time() - t0, 1)
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
    print("fp16_finite", ok, "secs", rep["secs"])
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()

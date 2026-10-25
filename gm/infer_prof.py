"""Where the evaluator's inference time goes.

Profiles one eager forward at batch B by op (CUDA time), times the CUDA-graphed evaluator per
batch bucket, and times speed variants that change no weight, each checked against the baseline
outputs:
  bf16w   the whole model cast to bf16 once (no per-call autocast weight casts)
  tf32    TF32 allowed for the float32 matmuls that autocast leaves in fp32
  compile torch.compile of the model (max-autotune-no-cudagraphs), then graphed as usual

    python infer_prof.py --ckpt CKPT [--batch 64] [--out X.json]
"""
import argparse, copy, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from eval_graph import EvalStep  # noqa: E402
from mars_tree import gmcore, history_fens, unpack  # noqa: E402


def leaves(n, fens):
    """n real (key, legal codes) rows: children of in-game positions."""
    keys, codes, counts = [], [], []
    for f in fens:
        t = gmcore.Tree(f, [])
        rc = np.asarray(t.root_legal(), np.int64)
        t.expand_root((np.ones(len(rc)) / len(rc)).tolist(), np.zeros(len(rc)).tolist(), -1)
        _, _, _, _, k, _, _, cd, ct = unpack(t.select(64, 1.8, 1.0, 65535, 65535))
        off = np.r_[0, np.cumsum(ct)]
        for i in range(len(ct)):
            keys.append(k[i]); codes.append(cd[off[i]:off[i + 1]]); counts.append(ct[i])
            if len(keys) == n:
                return np.stack(keys), np.concatenate(codes), np.asarray(counts)
    raise ValueError("not enough positions")


def step_inputs(step, keys, codes, counts):
    B, L = step.B, step.L
    x = np.zeros((B, step.K + L), np.int64)
    off = np.r_[0, np.cumsum(counts)]
    for i in range(B):
        x[i, :35] = keys[i]; x[i, 35] = counts[i]; x[i, step.K:step.K + counts[i]] = codes[off[i]:off[i + 1]]
    step.d_in.copy_(torch.from_numpy(x))


def time_graph(model, dev, B, rows, reps=50):
    st = EvalStep(model, dev, B, graph=True)
    step_inputs(st, *rows)
    for _ in range(5):
        st.graph.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        st.graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps, st.d_out.float().cpu().numpy().copy()


def diff(a, b, L=EvalStep.L):
    """max |prior diff|, max |Q diff| over legal moves, max |value diff|."""
    pa, qa, va = a[:, :L], a[:, L:2 * L], a[:, 2 * L]
    pb, qb, vb = b[:, :L], b[:, L:2 * L], b[:, 2 * L]
    m = qa > -1.5
    return float(np.abs(pa - pb).max()), float(np.abs(qa - qb)[m].max()), float(np.abs(va - vb).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fens", default=os.path.join(HERE, "data", "chain_fens.txt"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="infer_prof.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    model = load(a.ckpt, dev)
    fens = [l.split(";")[0].strip() for l in open(a.fens) if l.strip()]
    rows = leaves(a.batch, fens)
    out = {"batch": a.batch, "gpu": torch.cuda.get_device_name(0)}

    # 1. graphed evaluator per bucket (the PUCT-RS hot path)
    out["graph_ms"] = {}
    for B in (16, 32, 64, 128):
        r = leaves(B, fens)
        out["graph_ms"][B] = 1e3 * time_graph(model, dev, B, r)[0]
    base_t, base = time_graph(model, dev, a.batch, rows)
    print("graph ms by bucket:", {k: round(v, 2) for k, v in out["graph_ms"].items()}, flush=True)

    # 2. eager forward profile by op at the batch size
    st = EvalStep(model, dev, a.batch, graph=False)
    step_inputs(st, *rows)
    with torch.no_grad():
        for _ in range(3):
            st._body()
        torch.cuda.synchronize()
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                st._body()
            torch.cuda.synchronize()
    tab = prof.key_averages()
    dt = lambda e: getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0.0)
    rows_p = sorted(((e.key, dt(e) / 5e3, e.count / 5) for e in tab if dt(e) > 0), key=lambda r: -r[1])
    out["profile_top"] = [{"op": k, "ms_per_forward": round(ms, 3), "calls_per_forward": c} for k, ms, c in rows_p[:40]]
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=70), flush=True)

    # 3. variants: same weights, faster arithmetic; each against the baseline outputs
    out["variants"] = {"base": {"ms": 1e3 * base_t}}
    try:
        m2 = copy.deepcopy(model).to(torch.bfloat16)
        t, o = time_graph(m2, dev, a.batch, rows)
        out["variants"]["bf16w"] = {"ms": 1e3 * t, "diff": diff(base, o)}
        del m2
    except Exception as e:
        out["variants"]["bf16w"] = {"error": f"{type(e).__name__}: {e}"}
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t, o = time_graph(model, dev, a.batch, rows)
    out["variants"]["tf32"] = {"ms": 1e3 * t, "diff": diff(base, o)}
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        mc = torch.compile(model, mode="max-autotune-no-cudagraphs", dynamic=False)
        t, o = time_graph(mc, dev, a.batch, rows)
        out["variants"]["compile"] = {"ms": 1e3 * t, "diff": diff(base, o)}
    except Exception as e:
        out["variants"]["compile"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    for k, v in out["variants"].items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Check that the torch.compile'd evaluator matches the base evaluator, and time both.

For the base PUCT-RS evaluator and each compile mode: engine start-up time (warmup: compile +
graph capture of every bucket PUCT-RS uses), time per batch bucket, output agreement with the
base on many real leaves (priors, Q, values; policy and Q top-1 agreement), and the search on
the 400 Stockfish-19-relabelled test positions at a fixed node budget (same search, perturbed
only by rounding: regret must not move) and at fixed time (more nodes: regret should drop).

    python compile_check.py --ckpt CKPT --val /mnt/data/val --relabel rl.json --out cc.json \\
        [--modes max-autotune-no-cudagraphs,default] [--sims 2000] [--secs 2.3]
"""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from search_diag import positions  # noqa: E402
from mars_tree import gmcore, history_fens, unpack  # noqa: E402


def leaf_rows(boards, n):
    """Up to n (key, codes, count) leaves: the root and children of the test positions."""
    keys, codes, counts = [], [], []
    for b in boards:
        t = gmcore.Tree(b.fen(), history_fens(b))
        rc = np.asarray(t.root_legal(), np.int64)
        t.expand_root((np.ones(len(rc)) / len(rc)).tolist(), np.zeros(len(rc)).tolist(), -1)
        _, _, _, _, k, _, _, cd, ct = unpack(t.select(64, 1.8, 1.0, 65535, 65535))
        off = np.r_[0, np.cumsum(ct)]
        for i in range(len(ct)):
            if ct[i] == 0:
                continue
            keys.append(k[i]); codes.append(cd[off[i]:off[i + 1]]); counts.append(ct[i])
            if len(keys) == n:
                return keys, codes, counts
    return keys, codes, counts


def evaluate(eng, rows, B=64):
    keys, codes, counts = rows
    P, Q, V = [], [], []
    for s in range(0, len(keys), B):
        k = np.stack(keys[s:s + B]); c = np.asarray(counts[s:s + B]); cd = np.concatenate(codes[s:s + B])
        p, q, v = eng.ev.run(k, c, cd)
        P.append(p); Q.append(q); V.append(v)
    return np.concatenate(P), np.concatenate(Q), np.concatenate(V)


def agreement(base, other, counts):
    (p0, q0, v0), (p1, q1, v1) = base, other
    off = np.r_[0, np.cumsum(counts)]
    top_p = np.mean([np.argmax(p0[off[i]:off[i + 1]]) == np.argmax(p1[off[i]:off[i + 1]]) for i in range(len(counts))])
    top_q = np.mean([np.argmax(q0[off[i]:off[i + 1]]) == np.argmax(q1[off[i]:off[i + 1]]) for i in range(len(counts))])
    return {"prior_mae": float(np.abs(p0 - p1).mean()), "prior_max": float(np.abs(p0 - p1).max()),
            "q_mae": float(np.abs(q0 - q1).mean()), "q_max": float(np.abs(q0 - q1).max()),
            "v_mae": float(np.abs(v0 - v1).mean()), "v_max": float(np.abs(v0 - v1).max()),
            "policy_top1_agree": float(top_p), "q_top1_agree": float(top_q)}


def bucket_ms(eng, rows, reps=40):
    keys, codes, counts = rows
    out = {}
    for B in (1, 8, 16, 32, 64):
        k = np.stack(keys[:B]); c = np.asarray(counts[:B]); cd = np.concatenate(codes[:B])
        for _ in range(3):
            eng.ev.run(k, c, cd)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            eng.ev.run(k, c, cd)
        torch.cuda.synchronize()
        out[B] = 1e3 * (time.perf_counter() - t0) / reps
    return out


def bench(eng, pos, new, sims, deadline_s):
    reg, nodes, moves = [], [], []
    for k, (b, _, _) in enumerate(pos):
        t0 = time.time()
        m, info = eng.search(b.copy(), sims=sims, deadline=(t0 + deadline_s) if deadline_s else None)
        nw = new[k]; reg.append(max(nw.values()) - nw.get(m.uci(), 0.0))
        nodes.append(info.get("nodes", 0)); moves.append(m.uci())
    return {"regret": float(np.mean(reg)), "regret_per_pos": [round(x, 5) for x in reg],
            "nodes_mean": float(np.mean(nodes)), "moves": moves}


def gpu_state():
    """SM clock, its maximum, temperature, power and active throttle reasons from nvidia-smi,
    stored with each mode's timings since a throttled GPU can hide a speed-up."""
    import subprocess
    q = "clocks.sm,clocks.max.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f"{type(e).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--relabel", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--leaves", type=int, default=4096)
    ap.add_argument("--modes", default="max-autotune-no-cudagraphs,default")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--secs", type=float, default=2.3)
    ap.add_argument("--buckets", default="", help="batch sizes to compile ('' = all)")
    ap.add_argument("--out", default="compile_check.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    model = load(a.ckpt, dev)
    pos = positions(a.val, a.n)
    rl = json.load(open(a.relabel))["positions"]
    assert all(r["fen"] == b.fen() for r, (b, _, _) in zip(rl, pos)), "relabel order"
    new = [r["new"] for r in rl]
    rows = leaf_rows([b for b, _, _ in pos], a.leaves)
    R = {"gpu": torch.cuda.get_device_name(0), "leaves": len(rows[0]), "n": len(pos), "buckets": a.buckets}
    base_out = None
    cb = tuple(int(x) for x in a.buckets.split(",") if x)
    for mode in [""] + [m for m in a.modes.split(",") if m]:
        name = mode or "base"
        eng = PuctRS(model, dev, syzygy=None, compile=mode, compile_buckets=cb)
        t0 = time.time(); eng.warmup(); start = time.time() - t0
        out = evaluate(eng, rows)
        r = {"startup_s": start, "gpu_before": gpu_state(), "bucket_ms": bucket_ms(eng, rows),
             "gpu_after_buckets": gpu_state()}
        if base_out is None:
            base_out = out
        else:
            r["agreement"] = agreement(base_out, out, rows[2])
        r["fixed_sims"] = bench(eng, pos, new, a.sims, 0.0)
        r["fixed_time"] = bench(eng, pos, new, 10 ** 7, 0.9 * a.secs)
        r["gpu_end"] = gpu_state()
        R[name] = r
        print(name, "startup", round(start, 1), "s; bucket ms", {k: round(v, 2) for k, v in r["bucket_ms"].items()},
              "; agreement", r.get("agreement"), f"; regret @{a.sims} sims {r['fixed_sims']['regret']:.5f}",
              f"@{a.secs}s {r['fixed_time']['regret']:.5f} ({r['fixed_time']['nodes_mean']:.0f} nodes)", flush=True)
        if name != "base":
            b0, b1 = R["base"]["fixed_sims"], r["fixed_sims"]
            r["fixed_sims_move_agree"] = float(np.mean([x == y for x, y in zip(b0["moves"], b1["moves"])]))
            d = np.asarray(b1["regret_per_pos"]) - np.asarray(b0["regret_per_pos"])
            r["fixed_sims_regret_diff"] = [float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))]
            d = np.asarray(r["fixed_time"]["regret_per_pos"]) - np.asarray(R["base"]["fixed_time"]["regret_per_pos"])
            r["fixed_time_regret_diff"] = [float(d.mean()), float(1.96 * d.std() / np.sqrt(len(d)))]
            print("   vs base: same move at fixed sims", round(r["fixed_sims_move_agree"], 3),
                  "; regret diff fixed sims", [round(x, 5) for x in r["fixed_sims_regret_diff"]],
                  "fixed time", [round(x, 5) for x in r["fixed_time_regret_diff"]], flush=True)
        json.dump(R, open(a.out, "w"), indent=1)
        del eng
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

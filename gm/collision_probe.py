"""Measure how many of PUCT-RS's batch selections are wasted.

select(64) on a small tree picks the same unexpanded leaf several times (virtual loss 1 does not
stop a high-prior child being picked again before it is expanded); the extra picks are backed up
as visits carrying that leaf's value (kind 1 duplicates), or end on terminals. This runs the
PUCT-RS search loop with the real evaluator on game positions and records, per batch: tree size,
picks, distinct evaluated leaves, GPU time. It also times the graphed evaluator per batch bucket,
the cost side of any in-flight limit.

    python collision_probe.py --ckpt CKPT --fens data/chain_fens.txt --n 100 --secs 2.5 --out X.json
"""
import argparse, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402
from mars_tree import gmcore, history_fens, unpack  # noqa: E402
from puct_rs import PuctRS  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def probe(eng, board, secs, batch):
    tree = gmcore.Tree(board.fen(), history_fens(board))
    rc = np.asarray(tree.root_legal(), np.int64)
    rk = np.frombuffer(tree.root_key(), np.uint8).reshape(1, 35)
    pr, qv, _, sl = eng._anchor_rs(rk, rc, np.array([len(rc)]), np.array([board.is_check()], np.uint8))
    tree.expand_root(pr.tolist(), qv.tolist(), int(sl[0]))
    rows, t_end = [], time.time() + secs
    while time.time() < t_end:
        size = len(tree)
        ids, anc, psl, ply, keys, pkeys, chk, codes, counts = unpack(
            tree.select(batch, eng.cpuct, eng.vloss, eng.anchor_depth, 65535))
        n = len(ids)
        sync()
        t0 = time.perf_counter()
        if n:
            pr, qv, vv, sl = eng._anchor_rs(keys, codes, counts, chk)
            sync()
            tree.expand(ids.tolist(), pr.tolist(), qv.tolist(), sl.tolist(), vv.tolist())
        else:
            tree.expand([], [], [], [], [])
        rows.append((size, batch, n, time.perf_counter() - t0))
    return rows, len(tree)


def bucket_times(eng, board, reps=30):
    """Seconds per evaluator call by bucket, on real leaves (the root's children)."""
    tree = gmcore.Tree(board.fen(), history_fens(board))
    rc = np.asarray(tree.root_legal(), np.int64)
    rk = np.frombuffer(tree.root_key(), np.uint8).reshape(1, 35)
    pr, qv, _, sl = eng._anchor_rs(rk, rc, np.array([len(rc)]), np.array([board.is_check()], np.uint8))
    tree.expand_root(pr.tolist(), qv.tolist(), int(sl[0]))
    _, _, _, _, keys, _, chk, codes, counts = unpack(tree.select(512, 1.8, 1.0, 65535, 65535))
    out = {}
    for B in (1, 2, 4, 8, 16, 32, 64, 128):
        k = np.resize(np.arange(len(counts)), B)
        off = np.r_[0, np.cumsum(counts)]
        cd = np.concatenate([codes[off[i]:off[i + 1]] for i in k])
        args = (np.ascontiguousarray(keys[k]), cd, counts[k], chk[k])
        for _ in range(3):
            eng._anchor_rs(*args)
        sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            eng._anchor_rs(*args)
        sync()
        out[B] = (time.perf_counter() - t0) / reps
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fens", default=os.path.join(HERE, "data", "chain_fens.txt"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--secs", type=float, default=2.5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    eng = PuctRS(load(a.ckpt, dev), dev, syzygy=None, batch=a.batch)
    eng.warmup()
    fens = [l.split(";")[0].strip() for l in open(a.fens) if l.strip()][:a.n]
    bt = bucket_times(eng, chess.Board(fens[0]))
    print("seconds per evaluator call by bucket:", {k: round(v * 1e3, 2) for k, v in bt.items()}, flush=True)
    per_pos, by_size = [], {}
    for i, f in enumerate(fens):
        rows, nodes = probe(eng, chess.Board(f), a.secs, a.batch)
        picks = sum(r[1] for r in rows); ev = sum(r[2] for r in rows)
        per_pos.append({"fen": f, "batches": len(rows), "picks": picks, "evaluated": ev, "nodes": nodes,
                        "first10": [r[2] for r in rows[:10]]})
        for size, b, n, t in rows:
            k = int(min(16, max(0, np.floor(np.log2(max(size, 1))))))   # tree size bucket 2^k
            s = by_size.setdefault(k, [0, 0, 0, 0.0])
            s[0] += 1; s[1] += b; s[2] += n; s[3] += t
        if i % 10 == 0:
            print(f"{i}: batches {len(rows)} picks {picks} evaluated {ev} ({ev / picks:.2f}) nodes {nodes}"
                  f" first10 {per_pos[-1]['first10']}", flush=True)
    picks = sum(p["picks"] for p in per_pos); ev = sum(p["evaluated"] for p in per_pos)
    summ = {"positions": len(per_pos), "secs": a.secs, "batch": a.batch, "bucket_secs": bt,
            "evaluated_share": ev / picks, "nodes_mean": float(np.mean([p["nodes"] for p in per_pos])),
            "by_tree_size": {f"2^{k}": {"batches": s[0], "picks": s[1], "evaluated": s[2],
                                        "evaluated_share": s[2] / max(s[1], 1), "secs_per_batch": s[3] / max(s[0], 1)}
                             for k, s in sorted(by_size.items())},
            "per_position": per_pos}
    json.dump(summ, open(a.out, "w"), indent=1)
    print("evaluated share of picks:", round(ev / picks, 3), " nodes mean", summ["nodes_mean"])
    for k, v in summ["by_tree_size"].items():
        print(f"  tree {k:>5}: batches {v['batches']:6d} evaluated share {v['evaluated_share']:.2f}"
              f"  {1e3 * v['secs_per_batch']:.1f} ms/batch")


if __name__ == "__main__":
    main()

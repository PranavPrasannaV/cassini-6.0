"""How often the same position appears more than once in one PUCT-RS search tree (transpositions),
at a real node rate. Bounds what an evaluation cache (saved network calls) and Monte Carlo Graph
Search (visits split across copies) can gain.

    python transpo_probe.py --ckpt CK --fens data/transpo_fens.txt [--secs 2.3] --out OUT.json

Per position, a fresh timed search (compiled evaluator, no tree reuse), then over the
tree's expanded nodes: duplicates by exact board key (35 bytes: placement, side, castling, en
passant, 50-move counter) and by the key without the 50-move counter; and the visits that sit in
the less-visited copies of each duplicated position (what MCGS would pool).
"""
import argparse, json, os, sys, time
from collections import defaultdict

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402


def census(tree):
    par, code, ex, term = tree.links()
    ids = [i for i in range(len(par)) if ex[i] and term[i] == 0]
    keys = np.frombuffer(tree.node_keys(ids), np.uint8).reshape(-1, 35)
    vis, _ = tree.node_edge_sums()
    out = {"nodes": len(par), "expanded": len(ids)}
    for name, width in (("exact", 35), ("nohalf", 34)):
        groups = defaultdict(list)
        for k, i in zip(keys, ids):
            groups[k[:width].tobytes()].append(vis[i])
        dup = [g for g in groups.values() if len(g) > 1]
        out[f"dup_{name}"] = sum(len(g) - 1 for g in dup)               # evaluations a cache saves
        out[f"split_{name}"] = float(sum(sum(g) - max(g) for g in dup))  # visits in the smaller copies
    out["visits"] = float(sum(vis[i] for i in range(1, len(par)) if par[i] == 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fens", required=True)
    ap.add_argument("--secs", type=float, default=2.3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eng = PuctRS(load(a.ckpt, dev), dev, sims=10 ** 7, batch=64, cpuct=1.8, syzygy="/mnt/syzygy"
                 if os.path.isdir("/mnt/syzygy") else None, graphs=dev.type == "cuda", reuse=False,
                 compile="default" if dev.type == "cuda" else "", compile_buckets=(64,) if dev.type == "cuda" else ())
    if dev.type == "cuda":
        eng.warmup()
    fens = [l.strip() for l in open(a.fens) if l.strip()]
    rows = []
    for f in fens:
        b = chess.Board(f)
        mv, info = eng.search(b, deadline=time.time() + a.secs)
        if "nodes" not in info:                      # single move, mate in one, tablebase root
            continue
        r = census(eng.last_tree); r["fen"] = f
        rows.append(r)
    tot = {k: sum(r[k] for r in rows) for k in ("nodes", "expanded", "dup_exact", "dup_nohalf",
                                                  "split_exact", "split_nohalf", "visits")}
    summ = {"positions": len(rows), **tot,
            "dup_exact_frac": tot["dup_exact"] / max(tot["expanded"], 1),
            "dup_nohalf_frac": tot["dup_nohalf"] / max(tot["expanded"], 1),
            "split_exact_frac": tot["split_exact"] / max(tot["visits"], 1),
            "split_nohalf_frac": tot["split_nohalf"] / max(tot["visits"], 1),
            "per_pos_dup_nohalf": sorted(r["dup_nohalf"] / max(r["expanded"], 1) for r in rows)}
    json.dump({"summary": summ, "rows": rows, "secs": a.secs, "ckpt": os.path.basename(a.ckpt)},
              open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_pos_dup_nohalf"}))


if __name__ == "__main__":
    main()

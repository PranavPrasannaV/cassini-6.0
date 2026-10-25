"""Re-score saved engine moves (the "moves" lists search_diag.score keeps) against the stronger
labels from relabel.py, next to the original ChessBench labels.

    python rescore.py RELABEL.json RESULT.json [RESULT2.json ...]

Per engine entry: regret and top-1 under the old (50 ms) and new labels. Also the new labels'
verdict on the old labels themselves: the regret of always playing the 50 ms best move, which was
the floor of the old test.
"""
import json, sys

import numpy as np


def grade(moves, labels):
    reg, top = [], []
    for m, w in zip(moves, labels):
        best = max(w.values())
        v = w.get(m, 0.0)
        reg.append(best - v); top.append(v >= best - 1e-9)
    return float(np.mean(reg)), float(np.mean(top))


def main():
    rl = json.load(open(sys.argv[1]))
    P = rl["positions"]
    old, new = [p["old"] for p in P], [p["new"] for p in P]
    print(f"labels: {rl['meta']}")
    floor = [max(o, key=o.get) for o in old]
    r, t = grade(floor, new)
    print(f"{'old labels best move':40s} new regret {r:.4f}  top1 {t:.3f}   (the old test's floor)")
    for f in sys.argv[2:]:
        R = json.load(open(f))
        print(f"\n{f}")
        for k, v in R.items():
            if not (isinstance(v, dict) and "moves" in v):
                continue
            if len(v["moves"]) != len(P):
                print(f"  {k}: {len(v['moves'])} moves for {len(P)} positions, skipped")
                continue
            ro, to = grade(v["moves"], old)
            rn, tn = grade(v["moves"], new)
            print(f"  {k:36s} old {ro:.4f} / {to:.3f}   new {rn:.4f} / {tn:.3f}   {v.get('s_per_move', 0):.2f} s/move")


if __name__ == "__main__":
    main()

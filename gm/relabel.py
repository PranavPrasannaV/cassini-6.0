"""Stronger labels for the move-quality test set.

search_diag.py / fair_bench.py score engines against ChessBench's labels (Stockfish 16, 50 ms
per move). Those labels are noisy next to a 1 s Stockfish search (see label_noise.py), so engines
with regret near that noise cannot be told apart. This re-labels every legal move of the same
test positions (search_diag.positions, same seed and filter) with a much longer search, the
same win% formula and the same mate handling (label_noise.label), one thread per Stockfish.

    python relabel.py --val /mnt/data/val --n 400 --secs 5 --sf /mnt/bin/stockfish --procs 22 --out rl.json

Output: {"meta": ..., "positions": [{"fen", "old": {uci: w}, "new": {uci: w}}]} in test-set order;
rescore.py scores saved engine moves against either label set.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from label_noise import init, label  # noqa: E402
from search_diag import positions  # noqa: E402
from chessbench_map import move_code  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default="")
    # a JSON list of {fen, src, ...} to label instead of the val set's positions
    ap.add_argument("--fens", default="")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--secs", type=float, default=5.0)
    ap.add_argument("--sf", default="/mnt/bin/stockfish")
    ap.add_argument("--procs", type=int, default=22)
    ap.add_argument("--out", default="relabel.json")
    a = ap.parse_args()
    assert bool(a.val) != bool(a.fens), "exactly one of --val / --fens"
    if a.fens:
        import chess
        F = json.load(open(a.fens))
        pos = [(chess.Board(x["fen"]), {}, x) for x in F]
    else:
        pos = positions(a.val, a.n)
    jobs, olds = [], []
    for b, w, _ in pos:
        ucis = [m.uci() for m in b.legal_moves]
        jobs.append((b.fen(), ucis, a.secs))
        olds.append({u: w.get(move_code(u), 0.0) for u in ucis})
    t0 = time.time()
    with Pool(a.procs, initializer=init, initargs=(a.sf,)) as pool:
        news = []
        for k, ws in enumerate(pool.imap(label, jobs, chunksize=1)):
            news.append(ws)
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{len(jobs)} positions, {time.time() - t0:.0f} s", flush=True)
    out = {"meta": {"n": len(pos), "secs": a.secs, "sf": os.path.basename(a.sf), "threads": 1,
                    "formula": "label_noise.winp (ChessBench)", "seconds": time.time() - t0},
           "positions": [{"fen": j[0], "old": o, "new": dict(zip(j[1], ws)),
                          **({k: v for k, v in p[2].items() if k != "fen"} if a.fens else {})}
                         for j, o, ws, p in zip(jobs, olds, news, pos)]}
    json.dump(out, open(a.out, "w"))
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()

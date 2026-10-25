"""Measure the noise in ChessBench's labels.

ChessBench labelled every legal move with Stockfish 16 at 50 ms per move (win% from centipawns,
win = 0.5 + 0.5 * (2 / (1 + exp(-0.00368208 * cp)) - 1), mates 0/1). This re-labels held-out
positions the same way three times at 50 ms (run-to-run noise of the labelling process) and
once at 1 s per move (a stronger reference), then reports:
  self_top1        P(two 50 ms runs pick the same best move): ~ the top-1 a perfect model of
                   the 50 ms process could reach against one draw of it
  orig_vs_50ms     agreement of a fresh 50 ms run with the stored ChessBench label (version,
                   hardware and timing differences included)
  50ms_vs_1s       how often the 50 ms best move is the 1 s best move
  regret_50ms_1s   win prob the 50 ms best move gives up under the 1 s values
Agreement is tie-aware (any move with the best value counts).

    python label_noise.py --val /mnt/data/val --n50 3000 --n1s 1000 --sf /mnt/bin/stockfish16 --out ln.json
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from loader import load_packed  # noqa: E402
from validate_grouped import fen_of  # noqa: E402

ENG = None


def winp(cp):
    return 0.5 + 0.5 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def init(sf):
    global ENG
    ENG = chess.engine.SimpleEngine.popen_uci(sf)
    ENG.configure({"Threads": 1, "Hash": 16})


def label(job):
    """(fen, move codes, seconds) -> win prob for the mover after each move."""
    fen, ucis, secs = job
    b = chess.Board(fen)
    out = []
    for u in ucis:
        b.push_uci(u)
        if b.is_checkmate():
            w = 1.0
        elif b.is_game_over():
            w = 0.5
        else:
            # a new game key makes python-chess send ucinewgame: no hash carry-over between moves
            s = ENG.analyse(b, chess.engine.Limit(time=secs), game=object())["score"].pov(not b.turn)
            w = (1.0 if s.mate() > 0 else 0.0) if s.is_mate() else winp(s.score())
        b.pop()
        out.append(w)
    return out


def code_uci(c):
    fr, to, pr = c & 63, (c >> 6) & 63, c >> 12
    return chess.square_name(fr) + chess.square_name(to) + ("", "n", "b", "r", "q")[pr]


def best_set(w):
    w = np.asarray(w)
    return set(np.flatnonzero(w >= w.max() - 1e-9))


def agree(a, b):
    """Tie-aware: share of positions where a's (first) best move has b's best value."""
    return float(np.mean([int(np.argmax(x)) in best_set(y) for x, y in zip(a, b)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--n50", type=int, default=3000)
    ap.add_argument("--n1s", type=int, default=1000)
    ap.add_argument("--sf", default="/mnt/bin/stockfish16")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default="labelnoise.json")
    a = ap.parse_args()
    boards, offsets, moves, wins = load_packed(a.val)
    P = len(offsets) - 1
    idx = (np.linspace(0, P - 1, a.n50).astype(np.int64) + 7) % P    # off the eval_ckpt grid
    pos = []
    for i in idx:
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        if hi - lo < 2:
            continue
        pos.append((fen_of(bytes(boards[i])), [code_uci(int(c)) for c in moves[lo:hi]],
                    list(wins[lo:hi] / 65535.0)))
    R = {"positions": len(pos), "sf": a.sf, "procs": a.procs}
    with chess.engine.SimpleEngine.popen_uci(a.sf) as e:
        R["sf_id"] = e.id.get("name")
    print(f"{len(pos)} positions, {a.procs} engines ({R['sf_id']})", flush=True)
    runs = {}
    with Pool(a.procs, initializer=init, initargs=(a.sf,)) as pool:
        for name, secs, n in (("r1", 0.05, len(pos)), ("r2", 0.05, len(pos)), ("r3", 0.05, len(pos)),
                              ("s1", 1.0, min(a.n1s, len(pos)))):
            t0 = time.time()
            runs[name] = pool.map(label, [(f, u, secs) for f, u, _ in pos[:n]], chunksize=4)
            print(f"{name}: {n} positions at {secs}s/move in {time.time() - t0:.0f}s", flush=True)
    orig = [w for _, _, w in pos]
    r1, r2, r3, s1 = runs["r1"], runs["r2"], runs["r3"], runs["s1"]
    n1 = len(s1)
    R["self_top1"] = float(np.mean([agree(r1, r2), agree(r1, r3), agree(r2, r3)]))
    R["orig_vs_50ms"] = float(np.mean([agree(orig, r) for r in (r1, r2, r3)]))
    R["50ms_vs_1s"] = float(np.mean([agree(r[:n1], s1) for r in (r1, r2, r3)]))
    R["orig_vs_1s"] = agree(orig[:n1], s1)
    R["regret_50ms_1s"] = float(np.mean([max(s) - s[int(np.argmax(r))] for rr in (r1, r2, r3)
                                         for r, s in zip(rr[:n1], s1)]))
    R["regret_orig_1s"] = float(np.mean([max(s) - s[int(np.argmax(o))] for o, s in zip(orig[:n1], s1)]))
    R["value_sd_50ms"] = float(np.mean([np.std([x, y, z]) for a1, a2, a3 in zip(r1, r2, r3)
                                        for x, y, z in zip(a1, a2, a3)]))
    print(json.dumps(R, indent=1), flush=True)
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Pack lc0label.py JSON lines into an Lc0 pack (the data/lc0_v6.py layout) that train.py mixes into every
batch with --lc0 PREFIX --lc0-frac F, plus two per-move arrays that loader.Lc0Loader uses when present:

  <prefix>.boards.npy   (P,35) uint8   board keys (chessbench_map.board_key)
  <prefix>.offsets.npy  (P+1,) int64
  <prefix>.moves.npy    (M,) uint16    every legal move, chessbench_map.move_code (real orientation)
  <prefix>.win.npy      (M,) uint16    zero (Lc0 convention; qall/qmask carry the Q targets)
  <prefix>.pol.npy      (M,) uint16    round(BT4 search visit share * 65535)
  <prefix>.lc0.npy      (P,) LC0_DTYPE root_q/root_d (BT4 search root), best_q/best_d (most visited
                                        move), played_q (Cassini's move in that game, root Q if
                                        unvisited), result_q = root_q, plies_left = BT4 moves-left
  <prefix>.qall.npy     (M,) uint16    round((1 + Q) / 2 * 65535): BT4 search Q of each visited move
  <prefix>.qmask.npy    (M,) uint8     1 where the move was visited (Q target), else 0

    python t1_pack.py OUT_PREFIX LABELS.jsonl [LABELS.jsonl ...] [--min-nodes N] [--cq C]

--cq C > 0 (V10 B1, 2026-11-07; default 0 = the visit share above): the policy target is Gumbel's completed-Q improved
policy on raw Q, softmax(log P + C * (Qc - max Qc)) over the legal moves, P = BT4's prior (the label's "p"), Qc = the
search Q of a visited move and v_mix for an unvisited one (Danihelka et al. 2022: the root value mixed with the
prior-weighted mean Q of the visited moves). No min-max rescaling: mctx's rescaled, (50 + max N) * 0.1 scaled form is
near-argmax at 2k nodes and gives unvisited moves ~0 again, the target that sank T1 in games.
"""
import json, os, sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chessbench_map import board_key, move_code  # noqa: E402
from lc0_v6 import LC0_DTYPE, _NpyAppender  # noqa: E402


def completed_q_policy(legal, n, q, p, rq, c):
    """Gumbel completed-Q improved policy on raw Q (see the module doc) -> probabilities over legal (float64)."""
    pr = np.array([max(float(p.get(u, 0.0)), 1e-8) for u in legal], np.float64)
    pr /= pr.sum()
    vis = np.array([u in q and n.get(u, 0) > 0 for u in legal])
    qv = np.array([float(q[u]) if v else 0.0 for u, v in zip(legal, vis)], np.float64)
    ntot = float(sum(n.values()))
    pv = pr[vis].sum()
    vmix = (rq + ntot * (pr[vis] * qv[vis]).sum() / pv) / (1.0 + ntot) if pv > 0 else rq
    qc = np.where(vis, qv, vmix)
    z = np.log(pr) + c * (qc - qc.max())
    e = np.exp(z - z.max())
    return e / e.sum()


def convert(paths, out, min_nodes=1, cq=0.0):
    f = {"boards": _NpyAppender(out + ".boards.npy", np.uint8, (35,)),
         "offsets": _NpyAppender(out + ".offsets.npy", np.int64),
         "moves": _NpyAppender(out + ".moves.npy", np.uint16),
         "win": _NpyAppender(out + ".win.npy", np.uint16),
         "pol": _NpyAppender(out + ".pol.npy", np.uint16),
         "lc0": _NpyAppender(out + ".lc0.npy", LC0_DTYPE),
         "qall": _NpyAppender(out + ".qall.npy", np.uint16),
         "qmask": _NpyAppender(out + ".qmask.npy", np.uint8)}
    f["offsets"].append(np.zeros(1, np.int64))
    st = dict(lines=0, positions=0, moves=0, skipped=0)
    mtot = 0
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                st["lines"] += 1
                try:
                    r = json.loads(line)
                except ValueError:
                    st["skipped"] += 1; continue
                n = r["n"]; tot = sum(n.values())
                if tot < min_nodes or not n:
                    st["skipped"] += 1; continue
                b = chess.Board()
                for u in r["moves"]:
                    b.push_uci(u)
                legal = [m.uci() for m in b.legal_moves]
                if not set(n) <= set(legal):
                    st["skipped"] += 1; continue
                q = r["q"]
                rq = float(r["wdl"][0] - r["wdl"][2]); rd = float(r["wdl"][1])
                best = max(n, key=n.get)
                # the move Cassini played from here (the next move of the labelled game)
                gm = r.get("next")
                f["boards"].append(np.frombuffer(board_key(b.fen()), np.uint8)[None])
                f["moves"].append(np.array([move_code(u) for u in legal], np.uint16))
                f["win"].append(np.zeros(len(legal), np.uint16))
                if cq > 0:
                    pi = completed_q_policy(legal, n, q, r.get("p", {}), rq, cq)
                    f["pol"].append(np.rint(pi * 65535).astype(np.uint16))
                else:
                    f["pol"].append(np.array([round(n.get(u, 0) / tot * 65535) for u in legal], np.uint16))
                f["qall"].append(np.array([round((1 + q[u]) / 2 * 65535) if u in q else 0 for u in legal], np.uint16))
                f["qmask"].append(np.array([1 if u in q else 0 for u in legal], np.uint8))
                lc = np.zeros(1, LC0_DTYPE)
                lc["root_q"], lc["root_d"] = rq, rd
                lc["best_q"], lc["best_d"] = q.get(best, rq), rd
                lc["played_q"] = q.get(gm, rq) if gm else rq
                lc["result_q"] = rq
                lc["plies_left"] = float(r.get("m") or 0.0)
                lc["best_code"] = move_code(best)
                lc["played_code"] = move_code(gm) if gm in legal else move_code(best)
                f["lc0"].append(lc)
                mtot += len(legal)
                f["offsets"].append(np.array([mtot], np.int64))
                st["positions"] += 1; st["moves"] = mtot
    for a in f.values():
        a.close()
    return st


if __name__ == "__main__":
    args = sys.argv[1:]
    mn, cq = 1, 0.0
    if "--min-nodes" in args:
        i = args.index("--min-nodes"); mn = int(args[i + 1]); del args[i:i + 2]
    if "--cq" in args:
        i = args.index("--cq"); cq = float(args[i + 1]); del args[i:i + 2]
    print(convert(args[1:], args[0], mn, cq))

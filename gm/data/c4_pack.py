"""Stockfish 19 labels of our own hard positions (sf_label.py JSON lines) -> an Lc0-layout pack with per-move Q
(data/t1_pack.py's layout) that train.py mixes in with --lc0b PREFIX.

    python c4_pack.py OUT_PREFIX SFL.jsonl [SFL.jsonl ...] --cal CAL [--tau 0.03] [--pos C4POS.json]

The Stockfish scores must be put on BT4's value scale first (Stockfish's own WDL model is far more decisive: -145 cp
can be an expected score of 0.027). --cal is required:
  logistic:S        es = 1 / (1 + exp(-cp / S)) (S in centipawns; a mate = 1 / 0)
  FILE.json         the "S" of a c4_cal.py fit (BT4's 800-node root value on a sample of these positions)
  sfwdl             Stockfish's own es, uncalibrated (tests and ablations only)
Per position, over every legal move:
  qall / qmask   the calibrated es of each labelled candidate (the evaluator's top-8 + Stockfish's top-3), mask 1
                 there only
  pol            softmax((es - max es) / tau) over the candidates, 0 elsewhere (train.py's ChessBench policy target)
  lc0            root_q = best_q = played_q = result_q = 2 es(best) - 1 (best = the highest calibrated es; Stockfish's
                 own pick when tied), root_d / best_d = Stockfish's draw share of that move, best_code = played_code =
                 that move, plies_left = the game's plies after this one when --pos gives them ("plies"), else 0
A line without a scored candidate, or with a candidate that is not legal here, is skipped (counted).
"""
import json, math, os, sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chessbench_map import board_key, move_code  # noqa: E402
from lc0_v6 import LC0_DTYPE, _NpyAppender  # noqa: E402


def calibrator(spec):
    if spec == "sfwdl":
        return lambda c: c["es"], "sfwdl"
    if spec.startswith("logistic:"):
        S = float(spec.split(":", 1)[1])
    else:
        S = float(json.load(open(spec))["S"])
    assert 10 <= S <= 2000, S

    def f(c):
        if c.get("mate") is not None:
            return 1.0 if c["mate"] > 0 else 0.0
        return 1.0 / (1.0 + math.exp(-float(c["cp"]) / S))
    return f, f"logistic:{S:g}"


def convert(paths, out, cal, tau=0.03, pos=None):
    f_es, cal_name = calibrator(cal)
    plies = {}
    if pos:
        for i, p in enumerate(json.load(open(pos))):
            if "plies" in p:
                plies[i] = p["plies"] - p["ply"]
    f = {"boards": _NpyAppender(out + ".boards.npy", np.uint8, (35,)),
         "offsets": _NpyAppender(out + ".offsets.npy", np.int64),
         "moves": _NpyAppender(out + ".moves.npy", np.uint16),
         "win": _NpyAppender(out + ".win.npy", np.uint16),
         "pol": _NpyAppender(out + ".pol.npy", np.uint16),
         "lc0": _NpyAppender(out + ".lc0.npy", LC0_DTYPE),
         "qall": _NpyAppender(out + ".qall.npy", np.uint16),
         "qmask": _NpyAppender(out + ".qmask.npy", np.uint8)}
    f["offsets"].append(np.zeros(1, np.int64))
    st = dict(lines=0, positions=0, moves=0, skipped=0, dup=0, cal=cal_name, tau=tau, cands=0, plies_left=0)
    mtot, seen = 0, set()
    for path in paths:
        for line in open(path, encoding="utf-8"):
            st["lines"] += 1
            try:
                r = json.loads(line)
            except ValueError:
                st["skipped"] += 1; continue
            if r["i"] in seen:                            # a resumed part can repeat a line
                st["dup"] += 1; continue
            seen.add(r["i"])
            b = chess.Board(r["fen"])
            legal = [m.uci() for m in b.legal_moves]
            cands = {u: c for u, c in (r.get("cands") or {}).items() if c and c.get("es") is not None}
            if not cands or not set(cands) <= set(legal):
                st["skipped"] += 1; continue
            es = {u: f_es(c) for u, c in cands.items()}
            top = max(es.values())
            best = r["sf_best"] if r.get("sf_best") in es and es[r["sf_best"]] >= top else max(es, key=es.get)
            z = {u: math.exp((v - top) / tau) for u, v in es.items()}
            zs = sum(z.values())
            f["boards"].append(np.frombuffer(board_key(b.fen()), np.uint8)[None])
            f["moves"].append(np.array([move_code(u) for u in legal], np.uint16))
            f["win"].append(np.zeros(len(legal), np.uint16))
            f["pol"].append(np.array([round(z[u] / zs * 65535) if u in z else 0 for u in legal], np.uint16))
            f["qall"].append(np.array([round(es[u] * 65535) if u in es else 0 for u in legal], np.uint16))
            f["qmask"].append(np.array([1 if u in es else 0 for u in legal], np.uint8))
            lc = np.zeros(1, LC0_DTYPE)
            q = 2 * es[best] - 1
            wdl = cands[best].get("wdl") or [0, 0, 0]
            d = wdl[1] / max(sum(wdl), 1)
            lc["root_q"] = lc["best_q"] = lc["played_q"] = lc["result_q"] = q
            lc["root_d"] = lc["best_d"] = d
            lc["best_code"] = lc["played_code"] = move_code(best)
            pl = plies.get(r["i"])
            lc["plies_left"] = float(pl) if pl is not None else 0.0
            st["plies_left"] += pl is not None
            f["lc0"].append(lc)
            mtot += len(legal)
            f["offsets"].append(np.array([mtot], np.int64))
            st["positions"] += 1; st["moves"] = mtot; st["cands"] += len(es)
    for a in f.values():
        a.close()
    return st


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = {}
    for k in ("--cal", "--tau", "--pos"):
        if k in args:
            j = args.index(k); opt[k] = args[j + 1]; del args[j:j + 2]
    assert "--cal" in opt, "--cal is required (logistic:S, a c4_cal.py fit, or sfwdl)"
    st = convert(args[1:], args[0], opt["--cal"], float(opt.get("--tau", 0.03)), opt.get("--pos"))
    json.dump(st, open(args[0] + ".json", "w"), indent=1)
    print("C4 PACK", json.dumps(st), flush=True)

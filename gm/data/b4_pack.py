"""V10 B4 (2026-11-11): SF ranking constraints on v6's blind spots -> an Lc0-layout pack (c4_pack.py's layout) plus
OUT.rank.npy, which train.py mixes in with --lc0b PREFIX --rank-w W.

    python b4_pack.py OUT_PREFIX A7.jsonl [A7.jsonl ...] [--gap 0.3] [--split train|val]

Source: a7_refdata.py's records (labels/a7/pNN.jsonl). Each candidate child (SF to move) carries every legal reply with
v6's prior p and Q q (the mover's view, 2 es - 1) and SF's W - L per reply (depth ~14). A pair is kept when
  r* = SF's best reply, r_q = v6's Q-best reply, r* != r_q, q(r_q) > q(r*), and SF's W - L gap sq(r*) - sq(r_q) >= GAP:
v6 prefers a reply SF says is clearly worse. train.py then asks sigmoid(Q(r*)) - sigmoid(Q(r_q)) >= margin (order, not
SF's scale: E3's failure mode was the scale).

Anchors, so the fine-tune moves only the pair: pol = v6's own prior over the replies (self-distillation; train.py's
policy loss keeps it), qall / qmask = v6's own Q (expected score) on every reply except r* and r_q. No value target
(lc0 root_q etc. = v6's value, but the loader drops value and moves-left targets on rank packs).

Split: hash(game) % 10 == 0 is held out (a7_refuter.py's split); --split val writes only those, train the rest.
OUT.rank.npy (structured, one row per position): good_code, bad_code (move_code), gap (SF W - L), q_good, q_bad (v6).
"""
import hashlib, json, math, os, sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chessbench_map import board_key, move_code  # noqa: E402
from lc0_v6 import LC0_DTYPE, _NpyAppender  # noqa: E402

RANK_DTYPE = np.dtype([("good_code", np.uint16), ("bad_code", np.uint16), ("gap", np.float32),
                       ("q_good", np.float32), ("q_bad", np.float32)])


def sq_of(sfq, cp):
    """SF's W - L in [-1, 1] (a7_refuter.sq_of)"""
    if sfq is not None:
        return sfq / 1000.0
    return math.tanh(cp / 250.0)


def held_out(g):
    return int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % 10 == 0


def pairs(paths, gap, split):
    """-> (fen, replies, p, q, i_good, i_bad, gap) per kept child"""
    for path in paths:
        for line in open(path, encoding="utf-8"):
            if not line.endswith("\n"):
                continue
            r = json.loads(line)
            if held_out(r["g"]) != (split == "val"):
                continue
            for c in r["cands"]:
                ch = c["child"]
                if "term" in ch or "sf" not in ch or any(x is None for x in ch["sf"]) or len(ch["r"]) < 2:
                    continue
                sq = [sq_of(a, b) for a, b in zip(ch["sfq"], ch["sf"])]
                q = ch["q"]
                gi = max(range(len(sq)), key=sq.__getitem__)
                bi = max(range(len(q)), key=q.__getitem__)
                if gi == bi or q[bi] <= q[gi] or sq[gi] - sq[bi] < gap:
                    continue
                yield ch["fen"], ch["r"], ch["p"], q, gi, bi, sq[gi] - sq[bi]


def convert(paths, out, gap=0.3, split="train"):
    f = {"boards": _NpyAppender(out + ".boards.npy", np.uint8, (35,)),
         "offsets": _NpyAppender(out + ".offsets.npy", np.int64),
         "moves": _NpyAppender(out + ".moves.npy", np.uint16),
         "win": _NpyAppender(out + ".win.npy", np.uint16),
         "pol": _NpyAppender(out + ".pol.npy", np.uint16),
         "lc0": _NpyAppender(out + ".lc0.npy", LC0_DTYPE),
         "qall": _NpyAppender(out + ".qall.npy", np.uint16),
         "qmask": _NpyAppender(out + ".qmask.npy", np.uint8),
         "rank": _NpyAppender(out + ".rank.npy", RANK_DTYPE)}
    f["offsets"].append(np.zeros(1, np.int64))
    st = dict(split=split, gap=gap, positions=0, moves=0, skipped=0, dup=0, mean_gap=0.0)
    mtot, seen = 0, set()
    for fen, rep, p, q, gi, bi, g in pairs(paths, gap, split):
        b = chess.Board(fen)
        legal = [m.uci() for m in b.legal_moves]
        if sorted(legal) != sorted(rep) or fen in seen:   # every legal reply must be scored (the anchors cover all)
            st["dup" if fen in seen else "skipped"] += 1
            continue
        seen.add(fen)
        pi = {u: k for k, u in enumerate(rep)}
        ps = sum(max(x, 0.0) for x in p) or 1.0
        f["boards"].append(np.frombuffer(board_key(b.fen()), np.uint8)[None])
        f["moves"].append(np.array([move_code(u) for u in legal], np.uint16))
        f["win"].append(np.zeros(len(legal), np.uint16))
        f["pol"].append(np.array([round(max(p[pi[u]], 0.0) / ps * 65535) for u in legal], np.uint16))
        es = [min(max((1 + q[pi[u]]) / 2, 0.0), 1.0) for u in legal]
        anc = [0 if pi[u] in (gi, bi) else 1 for u in legal]
        f["qall"].append(np.array([round(e * 65535) for e in es], np.uint16))
        f["qmask"].append(np.array(anc, np.uint8))
        lc = np.zeros(1, LC0_DTYPE)
        lc["root_q"] = lc["best_q"] = lc["played_q"] = lc["result_q"] = q[bi]
        lc["best_code"] = lc["played_code"] = move_code(rep[bi])
        f["lc0"].append(lc)
        rk = np.zeros(1, RANK_DTYPE)
        rk["good_code"], rk["bad_code"], rk["gap"] = move_code(rep[gi]), move_code(rep[bi]), g
        rk["q_good"], rk["q_bad"] = q[gi], q[bi]
        f["rank"].append(rk)
        mtot += len(legal)
        f["offsets"].append(np.array([mtot], np.int64))
        st["positions"] += 1
        st["mean_gap"] += g
    for a in f.values():
        a.close()
    st["moves"] = mtot
    st["mean_gap"] = round(st["mean_gap"] / max(st["positions"], 1), 4)
    return st


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = {}
    for k in ("--gap", "--split"):
        if k in args:
            j = args.index(k); opt[k] = args[j + 1]; del args[j:j + 2]
    split = opt.get("--split", "train")
    assert split in ("train", "val"), split
    st = convert(args[1:], args[0], float(opt.get("--gap", 0.3)), split)
    json.dump(st, open(args[0] + ".json", "w"), indent=1)
    print("B4 PACK", json.dumps(st), flush=True)

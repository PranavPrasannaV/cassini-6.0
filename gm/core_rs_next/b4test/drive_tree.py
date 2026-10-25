# python drive_tree.py GMCORE_DIR MODE OUT
# Searches with a deterministic fake evaluator on one gmcore build and dumps the trees to OUT (json), so two builds
# can be compared. MODE: default = cpuct-growth/collide setters never called; off = the setters called with their
# off values; growth / collide / both = those features on. Covers fresh trees, a rerooted (reused) tree, the
# repetition rule and vmean.
import json, sys, zlib
sys.path.insert(0, sys.argv[1])
import numpy as np
import gmcore
assert gmcore.__file__.startswith(sys.argv[1]), gmcore.__file__
MODE, OUT = sys.argv[2], sys.argv[3]
import chess
sys.path.insert(1, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from b4util import unpack, fake  # noqa: E402




def setup(t):
    if MODE == "off":
        t.set_cpuct_growth(38739.0, 0.0); t.set_collide(0)
    if MODE in ("growth", "both"):
        t.set_cpuct_growth(60.0, 3.0)
    if MODE in ("collide", "both"):
        t.set_collide(1)


def search(t, sims, batch, cpuct=1.8):
    sel = 0
    while sel < sims:
        nb = min(batch, sims - sel)
        ids, counts, keys, codes = unpack(t.select(nb, cpuct, 1.0, 65535))
        sel += nb
        P, Q, V = [], [], []
        for i in range(len(ids)):
            p, q, v = fake(keys[i], int(counts[i]))
            P.append(p); Q.append(q); V.append(v)
        if len(ids):
            t.expand(ids.tolist(), np.concatenate(P).tolist(), np.concatenate(Q).tolist(), [-1] * len(ids), V)
        else:
            t.expand([], [], [], [], [])
    return sel


def dump(t):
    c, n, w = t.root_stats()
    ws, w2 = t.root_stats_w()
    return {"codes": list(c), "n": [float(x) for x in n], "w": [float(x) for x in w], "ws": [float(x) for x in ws],
            "w2": [float(x) for x in w2], "len": len(t), "pv": list(t.pv(12))}


R = {}
FENS = [chess.STARTING_FEN, "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"]
for i, fen in enumerate(FENS):
    for batch in (16, 64):
        for vmean in (False, True):
            t = gmcore.Tree(fen, [])
            if vmean:
                t.set_vmean(True)
            setup(t)
            rc = t.root_legal()
            p, q, _ = fake(np.frombuffer(t.root_key(), np.uint8), len(rc))
            t.expand_root(p.tolist(), q.tolist(), -1)
            sel = search(t, 1500, batch)
            d = dump(t)
            d["sel"] = sel
            if MODE != "default":
                d["collisions"] = t.collisions()
            # reuse: reroot on the most visited move, then search on (the setters persist)
            b = chess.Board(fen)
            mv = d["codes"][int(np.argmax(d["n"]))]
            ok = t.reroot([mv], [b.fen()])
            d["reroot"] = ok is not None
            if ok is not None:
                if MODE != "default":
                    setup(t)                   # again on the reused tree; same values, so no change
                d["sel2"] = search(t, 800, batch)
                d["after"] = dump(t)
                if MODE != "default":
                    d["collisions2"] = t.collisions()
            R[f"{i}_b{batch}_vm{int(vmean)}"] = d
# the repetition rule with a history
t = gmcore.Tree("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                ["r1bqkbnr/pppp1ppp/2n5/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3"])
t.set_rep_rule(2)
setup(t)
rc = t.root_legal()
p, q, _ = fake(np.frombuffer(t.root_key(), np.uint8), len(rc))
t.expand_root(p.tolist(), q.tolist(), -1)
search(t, 1200, 32)
R["rep2"] = dump(t)
json.dump(R, open(OUT, "w"))
print("drive", MODE, "ok", len(R))

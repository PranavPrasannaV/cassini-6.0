"""V10 A7 stage 4 checks (CPU, small random model, a refuter trained a few steps on CPU data).

    python test_refuter_a7.py REFUTER_CKPT

1. --refuter with a threshold no probability reaches (1.01) == the shell alone: identical moves, values and root
   statistics over a game (the refuter runs but flags nothing).
2. with threshold 0, every candidate child gets ref_m flags, each a legal reply of that child, and the game is legal.
3. without --shell, --refuter is refused.
"""
import os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import mars_tree  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402

CK = sys.argv[1]
teacher, _ = models()
dev = torch.device("cpu")
base = dict(syzygy=None, batch=64, graphs=True, reuse=True, nncache=5000, shell=0.1)
r0 = game(PuctRS(teacher, dev, **base), 10, 256, seed=3)
e1 = PuctRS(teacher, dev, **base, refuter=CK, ref_thr=1.01)
r1 = game(e1, 10, 256, seed=3)
same(r0, r1)
assert e1._ref_n == 0
print(f"1. threshold 1.01 == shell alone over {len(r0)} searched plies; flags 0")
e2 = PuctRS(teacher, dev, **base, refuter=CK, ref_thr=0.0, ref_m=2)
r2 = game(e2, 10, 256, seed=3)
assert e2._ref_n > 0
b = chess.Board()
e2.search(b.copy(), sims=256)
tree = e2.last_tree
codes_r, nv, _ = tree.root_stats()
nv = np.asarray(nv, np.float64)
order = [int(i) for i in np.argsort(-nv, kind="stable")[:e2.shell_k] if nv[i] > 0]
par, code, expd, term = tree.links()
par = np.asarray(par, np.int64); code = np.asarray(code, np.int64); expd = np.asarray(expd, bool)
term = (np.frombuffer(term, np.uint8) if isinstance(term, (bytes, bytearray)) else np.asarray(term)).astype(np.int64)
kid = {int(code[k]): int(k) for k in np.nonzero(par == 0)[0]}
e2._shell_board = b.copy()
fl = e2._ref_flags(tree, b, codes_r, order, kid, expd, term)
assert fl, "no candidate child flagged"
for slot, rs in fl.items():
    b1 = b.copy(); b1.push(chess.Move.from_uci(mars_tree._uci(int(codes_r[order[slot]]))))
    legal = {m.uci() for m in b1.legal_moves}
    assert len(rs) == 2 and all(mars_tree._uci(r) in legal for r in rs), (slot, rs)
print(f"2. threshold 0: {e2._ref_n} flags over {len(r2)} plies; at the start position {len(fl)} candidates x 2 legal replies")
try:
    PuctRS(teacher, dev, syzygy=None, batch=64, graphs=True, refuter=CK)
    raise SystemExit("3. FAILED: --refuter without --shell was accepted")
except AssertionError:
    print("3. --refuter without --shell refused")
# 4-6: A7b --ref-ext (2026-11-10): the refuter as a time trigger
e4 = PuctRS(teacher, dev, **base, refuter=CK, ref_thr=1.01, ref_ext=1.0, ref_ext_thr=1.01)
r4 = game(e4, 10, 256, seed=3)
same(r0, r4)
print(f"4. --ref-ext with threshold 1.01 == shell alone over {len(r0)} searched plies")
e5 = PuctRS(teacher, dev, **base, refuter=CK, ref_thr=1.01, ref_ext=1.0, ref_ext_thr=0.0)
fired = 0
b = chess.Board()
for ply in range(8):
    mv, info = e5.search(b.copy(), sims=256)
    if "ref" in info.get("ext_why", ""):
        fired += 1
        assert info["ext_sims"] > 0 and info["nodes"] > 256, info
        assert "ref_top" in info.get("shell", {}), info.get("shell")
    b.push(mv)
assert fired > 0, "threshold 0 never extended"
print(f"5. --ref-ext threshold 0: extended on {fired} of 8 moves, each with extra visits")
try:
    PuctRS(teacher, dev, **base, ref_ext=1.0)
    raise SystemExit("6. FAILED: --ref-ext without --refuter was accepted")
except AssertionError:
    print("6. --ref-ext without --refuter refused")
print("all refuter checks passed")

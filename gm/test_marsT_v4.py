"""MARS-T v4 checks (CPU, small random models). Every v4 lever off must be the frozen
search exactly (gmcore and mars_tree.py before the levers: a snapshot of root statistics taken
with that build); the weighted and virtual-mean bookkeeping must stay exact; each lever must do
what it claims.

    python test_marsT_v4.py --snapshot before.json      # with the OLD build: record root statistics
    python test_marsT_v4.py --fixture before.json       # with the NEW build: compare, then the lever tests
"""
import argparse, json, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from mars_tree import MarsTreeRS  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import FENS, models, stats  # noqa: E402

UW = [2.78, 1.0, 0.93, 0.93, 0.74, 0.74, 0.74, 0.74, 0.58, 0.58, 0.58, 0.58, 0.58, 0.51, 0.51, 0.51, 0.51,
      0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.11]


def snapshot(teacher, wm, dev):
    """Root statistics of the frozen searches: MARS-T v1 (batch 64), MARS-T with reuse, PUCT-RS."""
    out = {"mars": [], "mars_reuse": [], "puct": []}
    e = MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=64)
    p = PuctRS(teacher, dev, syzygy=None, graphs=False)
    for f in FENS:
        b = chess.Board(f)
        m, info = e.search(b.copy(), sims=1500); c, n, w = stats(e)
        out["mars"].append([m.uci(), c.tolist(), n.tolist(), w.tolist(), float(info["value"])])
        m, info = p.search(b.copy(), sims=1200); c, n, w = stats(p)
        out["puct"].append([m.uci(), c.tolist(), n.tolist(), w.tolist(), float(info["value"])])
    e2 = MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=64, reuse=True)
    b = chess.Board(FENS[3]); m, _ = e2.search(b.copy(), sims=1200); b.push(m)
    b.push(list(b.legal_moves)[0])
    m2, info = e2.search(b.copy(), sims=1200); c, n, w = stats(e2)
    out["mars_reuse"].append([m2.uci(), c.tolist(), n.tolist(), w.tolist(), float(info["value"]), int(info.get("reused", 0))])
    return out


def same(a, b):
    return a[0] == b[0] and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a[1:4], b[1:4])) \
        and abs(a[4] - b[4]) < 1e-9 and a[5:] == b[5:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot")
    ap.add_argument("--fixture")
    a = ap.parse_args()
    dev = torch.device("cpu")
    teacher, wm = models()
    if a.snapshot:
        json.dump(snapshot(teacher, wm, dev), open(a.snapshot, "w"), indent=1)
        print("snapshot written:", a.snapshot)
        return
    mk = lambda **kw: MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=64, **kw)
    boards = [chess.Board(f) for f in FENS]

    # 1. every lever off == the frozen search (snapshot of the previous build)
    if a.fixture:
        old = json.load(open(a.fixture))
        new = snapshot(teacher, wm, dev)
        for k in ("mars", "puct", "mars_reuse"):
            for x, y in zip(old[k], new[k]):
                assert same(x, y), (k, x[0], y[0])
        print("1. levers off == frozen search: identical moves, root visits and value sums (MARS-T, reuse, PUCT-RS)")

    # 2. weights of 1 == off, exactly
    e0, e1 = mk(), mk(uw=":".join(["1"] * 8))
    for b in boards:
        m0, _ = e0.search(b.copy(), sims=1500)
        m1, _ = e1.search(b.copy(), sims=1500)
        assert m0 == m1 and all(np.array_equal(x, y) for x, y in zip(stats(e0), stats(e1)))
        assert e1.last_tree.sums_error()[0] < 1e-3 and e1.last_tree.sums_error()[1] < 1e-3
    print("2. unit weights == off exactly; sums exact")

    # 3. the census weights: exact bookkeeping through a search, a reused tree and re-anchoring;
    #    weighted Q within [-1, 1]; the weight sums differ from the visits
    e = mk(uw=":".join(map(str, UW)), reuse=True)
    b = chess.Board(FENS[3])
    for k in range(3):
        m, info = e.search(b.copy(), sims=1500)
        t = e.last_tree
        dw, dn = t.sums_error()
        assert dw < 1e-3 and dn < 1e-3, (k, dw, dn)
        c, n, w = stats(e)
        ws, w2 = (np.asarray(x, np.float64) for x in t.root_stats_w())
        assert not np.allclose(ws, n), "weights not applied"
        q = w / np.where(ws > 0, ws, 1)
        assert np.all(np.abs(q[ws > 0]) <= 1.0 + 1e-6)
        assert abs(info["value"] - q[int(np.argmax(n))]) < 1e-6
        assert k == 0 or info.get("reused", 0) > 0
        b.push(m)
        if b.is_game_over():
            break
        b.push(list(b.legal_moves)[0])
    print("3. census weights: sums exact through search / reuse / re-anchoring; weighted Q used")

    # 4. virtual mean: after a search no virtual term remains (visits integral, sums exact); at batch 1
    #    there is never an in-flight selection, so it equals virtual loss up to float rounding
    e = mk(vmean=True)
    for b in boards:
        m, _ = e.search(b.copy(), sims=1500)
        c, n, w = stats(e)
        assert np.allclose(n, np.round(n)) and e.last_tree.sums_error()[0] < 1e-3
        assert chess.Move.from_uci(m.uci()) in b.legal_moves
    ea, eb = MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=1), \
        MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=1, vmean=True)
    for b in boards[:3]:
        ma, _ = ea.search(b.copy(), sims=300)
        mb, _ = eb.search(b.copy(), sims=300)
        sa, sb = stats(ea), stats(eb)
        assert np.array_equal(sa[1], sb[1]) and np.abs(sa[2] - sb[2]).max() < 1e-3 and ma == mb, b.fen()
    print("4. virtual mean: no residual virtual terms; batch 1 == virtual loss")

    # 5. LCB move choice: the rule on hand-made root statistics
    class T:
        def __init__(self, ws, w2): self._w = (ws, w2)
        def root_stats_w(self): return self._w
    e = mk(lcb=1.5)
    nv = np.array([1000.0, 400.0, 100.0, 5.0]); q = np.array([0.10, 0.16, 0.5, 0.9])
    wv = nv * q; w2 = nv * (q * q + 0.09)                   # sd 0.3 on every move
    best, qb = e._best_root(T(nv.tolist(), w2.tolist()), nv.tolist(), wv.tolist())
    assert best == 1 and abs(qb - 0.16) < 1e-9, (best, qb)   # q 0.16 - 1.5 x .3 / 20 = .1375 > .10 - .0142
    e.lcb = 0.0
    assert e._best_root(T(nv.tolist(), w2.tolist()), nv.tolist(), wv.tolist()) == (0, 0.10)
    e.lcb = 1.5
    q = np.array([0.10, 0.105, 0.5, 0.9]); wv = nv * q; w2 = nv * (q * q + 0.09)
    best, _ = e._best_root(T(nv.tolist(), w2.tolist()), nv.tolist(), wv.tolist())
    assert best == 0, best                                  # .105 - .0225 < .10 - .0142: stays with visits
    for b in boards[:2]:
        m, _ = e.search(b.copy(), sims=1500)
        assert m in b.legal_moves
    p = PuctRS(teacher, dev, syzygy=None, graphs=False, lcb=1.5)
    m, _ = p.search(boards[1].copy(), sims=600)
    assert m in boards[1].legal_moves
    print("5. LCB: eligibility (a quarter of the top visits) and the bound; PUCT-RS takes lcb")

    # 6. drift capture: one drift-head output per world-model node, finite
    e = mk(drift=True)
    m, info = e.search(boards[3].copy(), sims=1200)
    assert len(e.node_drift) == info["wm_steps"] > 0 and all(np.isfinite(v) for v in e.node_drift.values())
    e2 = mk()
    m2, _ = e2.search(boards[3].copy(), sims=1200)
    assert m == m2 and all(np.array_equal(x, y) for x, y in zip(stats(e), stats(e2)))
    print("6. drift capture: every world-model node recorded; the search unchanged")
    print("all MARS-T v4 checks passed")


if __name__ == "__main__":
    main()

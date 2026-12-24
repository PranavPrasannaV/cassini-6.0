"""V10 D1 overlapped-batch checks (CPU, small random model).

    python test_overlap.py [OLD_PUCT_RS]    # default puct_rs.py.pre_d1 (before --overlap)

1. --overlap off == the frozen source on the graphed path (defaults, the evaluation cache, the shell): identical moves,
   values and root statistics over a game.
2. eval_graph launch / collect == run, bit for bit, including several batches in flight at once and the draw output.
3. --overlap on, with and without the evaluation cache, reuse on: games of legal moves; after every search no deferred
   leaf is left, the tree's sums are exact, the visits added equal the budget, and the cache holds nothing in flight.
4. at a fixed budget, overlap's root visit shares stay close to the plain search's (one batch of staleness).
"""
import importlib.machinery, importlib.util, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from puct_rs import PuctRS  # noqa: E402
from eval_graph import GraphedEvaluator  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402
from test_convert_v1 import wdl_model, positions, batch  # noqa: E402

FENS = ["r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8",
        "8/5pk1/6p1/3P4/4K3/8/5PPP/8 w - - 0 40"]


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "puct_rs.py.pre_d1")
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True)

    # 1. off == frozen source
    for name, kw in (("defaults", {}), ("nncache", dict(nncache=5000)), ("shell", dict(shell=0.1, shell_veto=0.03))):
        r_old = game(old.PuctRS(teacher, dev, **base, **kw), 10, 256, seed=13)
        r_new = game(PuctRS(teacher, dev, **base, **kw), 10, 256, seed=13)
        same(r_old, r_new)
        assert all("overlap" not in x[3] for x in r_new)
        print(f"1. --overlap off == frozen source ({name}): {len(r_new)} plies identical")

    # 2. launch / collect == run
    tw = wdl_model(teacher)
    keys, codes, counts = batch(positions())
    off = np.r_[0, np.cumsum(counts)]
    for draw in (False, True):
        ev = GraphedEvaluator(tw, dev, draw=draw)
        ref = ev.run(keys, counts, codes)
        h1 = ev.launch(keys[:13], counts[:13], codes[:off[13]])
        h2 = ev.launch(keys[13:], counts[13:], codes[off[13]:])        # two in flight
        h3 = ev.launch(keys, counts, codes)
        o2, o1, o3 = ev.collect(h2), ev.collect(h1), ev.collect(h3)   # collected out of order
        r1 = ev.run(keys[:13], counts[:13], codes[:off[13]])           # the same bucket as each launch
        r2 = ev.run(keys[13:], counts[13:], codes[off[13]:])
        for k in range(len(ref)):
            assert np.array_equal(o1[k], r1[k]) and np.array_equal(o2[k], r2[k]) and np.array_equal(o3[k], ref[k]), (draw, k)
        assert sum(len(v) for v in ev.pool.values()) >= 2
    print("2. launch / collect == run (several in flight, collected out of order, with and without the draw output)")

    # 3. overlap on: invariants
    for name, kw in (("plain", {}), ("nncache", dict(nncache=5000)), ("nncache+shell", dict(nncache=5000, shell=0.1))):
        e = PuctRS(teacher, dev, **base, overlap=True, **kw)
        orig = e._search_ovl
        log = []

        def spy(board, sims=None, deadline=None, _o=orig, _e=e):
            before = 0.0
            t = _e._reused_tree(board) if False else None
            mv, info = _o(board, sims, deadline)
            if "nodes" in info:
                tr = _e.last_tree
                nd, ids = tr.deferred_info()
                dw, dn = tr.sums_error()
                log.append((nd, len(ids), dw, dn, len(_e._inflight) + len(getattr(_e, '_pins', {}))))
            return mv, info
        e._search_ovl = spy
        r = game(e, 14, 300, seed=13)
        assert log and all(x[0] == 0 and x[1] == 0 and x[2] < 1e-2 and x[3] == 0 and x[4] == 0 for x in log), log
        assert all(x[3].get("overlap") == 1 for x in r if "nodes" in x[3])
        print(f"3. --overlap on ({name}): {len(r)} plies, legal moves, no deferred leaf left, sums exact, nothing in flight or pinned")

    # 4. fixed budget: visits added = budget, root shares near the plain search's
    for fen in FENS:
        b = chess.Board(fen)
        e0 = PuctRS(teacher, dev, syzygy=None, batch=64, graphs=True)
        e1 = PuctRS(teacher, dev, syzygy=None, batch=64, graphs=True, overlap=True)
        e0.search(b.copy(), sims=2048); e1.search(b.copy(), sims=2048)
        c0, n0, _ = e0.last_tree.root_stats(); c1, n1, _ = e1.last_tree.root_stats()
        n0, n1 = np.asarray(n0, np.float64), np.asarray(n1, np.float64)
        assert list(c0) == list(c1)
        assert abs(n1.sum() - n0.sum()) < 1e-6, (n0.sum(), n1.sum())
        tv = 0.5 * np.abs(n0 / n0.sum() - n1 / n1.sum()).sum()
        print(f"4. {fen.split()[0][:24]}...: visits {int(n0.sum())} / {int(n1.sum())}, total-variation distance of the "
              f"root shares {tv:.3f}, top move {'same' if n0.argmax() == n1.argmax() else 'differs'}")
        assert tv < 0.25, tv
    # 5. a full cache: finishing one batch trims the cache while the next batch, already launched, counted some of
    #    its leaves as hits (2026-11-08: KeyError in _finish_rs on the H100 once nncache 300k was full).
    #    a) the race itself: X cached; A (new keys) launched; B (X's keys: all hits) launched; A finished (trims X); B.
    keys, codes, counts = batch(positions())
    off = np.r_[0, np.cumsum(counts)]
    n = len(counts)
    assert n >= 16, n

    def sl(a, b):
        return keys[a:b], codes[off[a]:off[b]], counts[a:b]
    e = PuctRS(teacher, dev, **base, overlap=True, nncache=6)
    ref = PuctRS(teacher, dev, **base, overlap=True)          # no cache: the plain evaluation of the same keys
    e._finish_rs(e._launch_rs(*sl(0, 6)))                      # X = positions 0-5 cached
    hA = e._launch_rs(*sl(6, n))                               # A: new keys, in flight
    hB = e._launch_rs(*sl(0, 6))                               # B: all hits at launch
    assert e.cache_hits >= 6
    e._finish_rs(hA)                                           # trims the cache: X's entries are the oldest
    outB = e._finish_rs(hB)
    refB = ref._finish_rs(ref._launch_rs(*sl(0, 6)))
    for x, y in zip(outB, refB):
        assert np.allclose(np.asarray(x, np.float64), np.asarray(y, np.float64), atol=1e-6), "B's outputs differ"
    print("5a. a batch's cache hits survive the trim done by the batch finished before it; outputs = uncached")
    #    b) searches that hit the cache all the time (the same positions, no tree reuse) with a tiny cache
    for cap in (8, 32, 128):
        e = PuctRS(teacher, dev, syzygy=None, batch=64, graphs=True, reuse=False, overlap=True, nncache=cap)
        for rep in range(3):
            for fen in FENS:
                e.search(chess.Board(fen), sims=600)
                tr = e.last_tree
                nd, ids = tr.deferred_info()
                dw, dn = tr.sums_error()
                assert nd == 0 and len(ids) == 0 and dw < 1e-2 and dn == 0 and not e._inflight and not e._pins, (cap, nd, len(ids), dw, dn)
        assert e.cache_hits > 0, cap
        print(f"5b. --overlap, nncache {cap}, repeated searches: {e.cache_hits} cache hits of {e.cache_leaves}, invariants hold")
    print("all overlap checks passed")


if __name__ == "__main__":
    main()

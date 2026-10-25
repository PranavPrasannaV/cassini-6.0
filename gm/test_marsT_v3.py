"""MARS-T v3 checks (CPU, small random models; mars_tree.py MarsTreeRS docstring, v3 block).

Every v3 option off must leave the v1/v2 search untouched (test_marsT_v2.py covers that with
the saved v1 source; here: the v3 loop is never entered). With v3 on, the tree's bookkeeping
must stay exact: deferred selections all backed up, edge sums equal to the post-order rebuild
from the nodes' own values, visits exact, through deferral, exact re-anchoring and verification,
also with a full state pool. And each option must do what it claims.

    python test_marsT_v3.py
"""
import os, random, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import gmcore  # noqa: E402
from mars_tree import MarsTreeRS, _items  # noqa: E402
from test_marsT_v2 import FENS, models, stats  # noqa: E402

EXTRA = ["6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",                       # back-rank mate in one
         "8/P7/8/8/8/8/6k1/4K3 w - - 0 1",                                # promotion
         "r1b1k2r/ppppqppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPPQPPP/R1B1K2R w KQkq - 6 6",
         "4k3/8/4K3/8/8/8/8/4R3 w - - 0 1",                               # in-check replies
         "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"]   # checkmated root: no moves


def exact(tree, tag):
    n, _ = tree.deferred_info()
    assert n == 0, f"{tag}: {n} deferred selections left"
    dw, dn = tree.sums_error()
    assert dn == 0 and dw < 2e-2, f"{tag}: sums off by {dw} (values) / {dn} (visits)"
    return dw


def node_table(tree):
    d, p, a, v, x = tree.node_table()
    return np.array(d), np.array(p), np.array(a), np.array(v), np.array(x)


def main():
    dev = torch.device("cpu")
    teacher, wm = models()
    mk = lambda **kw: MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=64, **kw)
    boards = [chess.Board(f) for f in FENS + EXTRA]

    # 0. v3 off: the v3 loop is never entered, info has no v3 counters
    e = mk()
    assert not e.v3
    _, info = e.search(chess.Board(), sims=600)
    assert "launches" not in info
    for bad in ({"hot_frac": 0.01, "rescore": 8}, {"defer": True, "reuse": True}, {"ply_cap": 4, "bias": True}):
        try:
            mk(**bad); raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    print("0. v3 off -> v1/v2 loop; v2-only levers rejected alongside v3")

    # 1. deferral alone, several lags: everything resolved, sums exact, legal move
    worst = 0.0
    for lag in (0, 1, 3, 8):
        e = mk(defer=True, defer_lag=lag, hot_frac=0.02, defer_max=32)
        for b in boards:
            mv, info = e.search(b.copy(), sims=1500)
            if not list(b.legal_moves):
                assert mv is None
                continue
            assert mv in b.legal_moves, (b.fen(), mv)
            if info.get("single") or info.get("mate1") or info.get("tablebase"):
                continue
            worst = max(worst, exact(e.last_tree, f"defer lag {lag} {b.fen()}"))
            c, n, w = stats(e)
            assert abs(n.sum() - 1500) < 64 + 1, n.sum()             # every simulation counted once
    print(f"1. deferred anchors (lags 0/1/3/8): no selection left, sums exact (max |dw| {worst:.1e})")

    # 2. the hot rule: more anchors, deeper, and every anchor below anchor_depth has a hot parent
    base = mk()
    hot = mk(hot_frac=0.02)
    b = chess.Board(FENS[3])               # (FENS[1] is a mate in one: no tree)
    _, i0 = base.search(b.copy(), sims=3000)
    _, i1 = hot.search(b.copy(), sims=3000)
    d0, _, a0, _, _ = node_table(base.last_tree)
    d1, _, a1, _, _ = node_table(hot.last_tree)
    assert a1.sum() > a0.sum() and (d1[a1] > 1).any() and not (d0[a0] > 1).any(), (a0.sum(), a1.sum())
    exact(hot.last_tree, "hot")
    print(f"2. hot_frac 0.02: anchors {a0.sum()} -> {a1.sum()}, deepest anchor {d1[a1].max()} "
          f"(v1 deepest {d0[a0].max()}); evals {i0['evals']} -> {i1['evals']}")

    # 3. ply cap: no world-model node further than ply_cap steps from its anchor
    for capv in (1, 3, 6):
        e = mk(ply_cap=capv, defer=True, defer_lag=2)
        for b in boards[:5]:
            e.search(b.copy(), sims=1500)
            _, p, _, _, _ = node_table(e.last_tree)
            assert p.max() <= capv, (capv, p.max())
            exact(e.last_tree, f"cap {capv}")
    e = mk()
    e.search(chess.Board(FENS[3]), sims=3000)
    print(f"3. ply_cap 1/3/6 hold (uncapped reached {node_table(e.last_tree)[1].max()} steps)")

    # 4. exact re-anchoring at the Rust level: random world-model nodes get random values,
    #    applied at once; the incremental sums must equal the rebuild, and stay so as the
    #    search continues (no recompute anywhere)
    e = mk(hot_frac=0.05, defer=True, defer_lag=1)
    rng = np.random.default_rng(0)
    for b in boards[:4]:
        e.search(b.copy(), sims=2000)
        t = e.last_tree
        its = _items(t.wm_nodes(40, 0.0))
        if not its:
            continue
        ids = [i[0] for i in its]
        pr = np.concatenate([np.full(len(i[2]), 1.0 / len(i[2])) for i in its]).astype(np.float32)
        q0 = rng.uniform(-1, 1, len(pr)).astype(np.float32)
        val = rng.uniform(-1, 1, len(ids)).astype(np.float32)
        before = stats(e)[1].copy()
        old = t.reanchor(ids, pr.tolist(), q0.tolist(), [-1] * len(ids), val.tolist(), True)
        assert len(old) == len(ids)
        exact(t, "reanchor apply")
        assert np.array_equal(before, stats(e)[1])                  # visits untouched
        _, _, a, _, _ = node_table(t)
        assert all(a[i] for i in ids)
    print("4. reanchor(apply=True): exact incremental sums, visits unchanged, nodes become anchors")

    # 5. re-anchoring hot nodes during the search, and verification
    e = mk(hot_frac=0.03, defer=True, defer_lag=2, reanchor_every=2, reanchor_k=16, verify_at=0.6)
    tot = {"reanchored": 0, "verified": 0}
    for b in boards:
        mv, info = e.search(b.copy(), sims=2500)
        if mv is None or info.get("single") or info.get("mate1") or info.get("tablebase"):
            continue
        exact(e.last_tree, f"reanchor+verify {b.fen()}")
        for k in tot:
            tot[k] += info[k]
    assert tot["reanchored"] > 0 and tot["verified"] > 0, tot
    # verification leaves no world-model node on the lines it checks
    e = mk(defer=True, defer_lag=1, verify_k=3, verify_replies=3, verify_len=12)
    e.verify_at = 0.0
    b = chess.Board(FENS[3])
    e.search(b.copy(), sims=3000)             # (verify_at 0 = off here: just builds a tree)
    t = e.last_tree
    before = len(_items(t.line_nodes(3, 3, 12)))
    e._q, e._busy, e._fly = [], set(), None
    e._st = dict.fromkeys(("launches", "deferred", "reanchored", "verified", "waits", "sync", "cancelled"), 0)
    e._queue(t.line_nodes(3, 3, 12), "ver")
    e._finish(t, cancel=False)
    after = len(_items(t.line_nodes(3, 3, 12)))
    assert before > 0 and after == 0, (before, after)
    exact(t, "verify")
    print(f"5. hot re-anchoring ({tot['reanchored']} nodes) and verification ({tot['verified']} nodes) "
          f"keep the sums exact; a verify pass clears its lines ({before} -> {after} world-model nodes)")

    # 6. state pool full mid-search, with everything on: falls back to evaluator anchors, exact
    e = MarsTreeRS(teacher, wm, dev, syzygy=None, pool=300, batch=64, hot_frac=0.02, defer=True,
                   defer_lag=2, reanchor_every=2, verify_at=0.5, ply_cap=4)
    for b in boards[:6]:
        mv, info = e.search(b.copy(), sims=2000)
        if mv is None or info.get("single") or info.get("mate1") or info.get("tablebase"):
            continue
        exact(e.last_tree, "pool full")
        assert e.pool.n <= e.pool.cap
    print("6. pool exhausted mid-search: evaluator fallback, sums exact, pool within capacity")

    # 7. a deadline-limited search (as in games) ends on time with nothing deferred
    e = mk(hot_frac=0.02, defer=True, defer_lag=3, reanchor_every=4, verify_at=0.8)
    cancelled = 0
    for b in [boards[0], boards[2], boards[3]]:        # (boards[1] is a mate in one: no search)
        t0 = time.time()
        mv, info = e.search(b.copy(), sims=10 ** 7, deadline=t0 + 1.0)
        dt = time.time() - t0
        assert dt < 2.0, dt          # CPU: one eager batch with evaluator anchors is ~0.3 s here;
                                     # gm/v3_gpu_check.py measures the GPU overrun
        exact(e.last_tree, "deadline")
        cancelled += info["cancelled"]
    print(f"7. deadline searches end in time ({dt:.2f} s for a 1.0 s deadline); {cancelled} waiting "
          f"selections withdrawn exactly")

    # 7b. withdrawal: evaluations that never land before the deadline (lag far beyond it); the
    #     search must end with those selections withdrawn exactly: root visits = simulations
    #     actually backed up, sums equal to the rebuild, the withdrawn leaves searchable again
    e = mk(hot_frac=0.01, defer=True, defer_lag=10 ** 6, defer_max=16)
    b = chess.Board(FENS[3])
    mv, info = e.search(b.copy(), sims=10 ** 7, deadline=time.time() + 1.0)
    t = e.last_tree
    assert info["cancelled"] > 0, info
    exact(t, "withdrawn")
    d, p, a, v, x = node_table(t)
    par, code, expd, term = t.links()
    assert abs(sum(stats(e)[1]) - v[0]) < 1e-3                       # root total = its edges
    e.defer_lag = 0
    mv2, _ = e.search(b.copy(), sims=1500)                            # the engine still searches
    exact(e.last_tree, "after withdrawal")
    print(f"7b. {info['cancelled']} selections waiting at the deadline withdrawn exactly; "
          f"{info['launches']} launches, {info['deferred']} deferred leaves")

    # 8. random self-play with every option: legal moves throughout, exact after every search
    e = mk(hot_frac=0.02, defer=True, defer_lag=1, reanchor_every=3, verify_at=0.7, ply_cap=8)
    random.seed(1)
    b = chess.Board()
    for ply in range(24):
        mv, info = e.search(b.copy(), sims=400)
        if mv is None:
            break
        assert mv in b.legal_moves
        if not (info.get("single") or info.get("mate1") or info.get("tablebase")):
            exact(e.last_tree, f"selfplay ply {ply}")
        b.push(mv if random.random() < 0.7 else random.choice(list(b.legal_moves)))
        if b.is_game_over():
            break
    print(f"8. {ply + 1} plies of play with every v3 option: legal moves, exact sums after each search")

    if os.environ.get("V3_QUICK"):
        print("all v3 checks passed (speed table skipped)"); return
    # 9. speed (CPU, small models): what each option costs here (not representative of a GPU)
    for kw in ({}, {"hot_frac": 0.02}, {"hot_frac": 0.02, "defer": True},
               {"hot_frac": 0.02, "defer": True, "reanchor_every": 4, "verify_at": 0.8, "ply_cap": 12}):
        e = mk(**kw)
        t0 = time.time()
        for b in boards[:4]:
            e.search(b.copy(), sims=1500)
        print(f"9. {str(kw):80s} {1000 * (time.time() - t0) / 4:.0f} ms/search (CPU)")
    print("all v3 checks passed")


if __name__ == "__main__":
    main()

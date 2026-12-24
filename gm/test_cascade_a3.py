"""V10 A3 engine checks (CPU, small random models): the --cascade second opinion in puct_rs.py.

    [GMCORE_DIR=<dir with a gmcore that has Tree.casc_nodes>] python test_cascade_a3.py [OLD_PUCT_RS]   # default puct_rs.py.pre_a3

1. cascade off == the frozen source: identical games (defaults; the gdp settings contempt -0.15 / popp 1.5 / cache).
2. _fen_key == gmcore's own board key for every expanded node of a searched tree (the cache key of the fallback
   path); with Tree.casc_nodes: its walk returns exactly the qualifying nodes of a full scan, with gmcore's keys.
3. cascade with the second net == the first net: identical games to cascade off (every correction moves nothing).
4. cascade with a different second net, reused trees:
   a. every node corrected in a search is corrected once in that search;
   b. after each search, every qualifying node (root, depth <= 1, visits >= max(casc_min, casc_frac x root visits))
      holds value = mean of the two nets' values and per-move Q = mean of their Qs, against a direct evaluation of
      its position by both nets; priors unchanged (the first net's, as reshaped);
   c. the tree's value sums stay exact (sums_error), and the root statistics move vs cascade off.
"""
import copy, importlib.machinery, importlib.util, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("GMCORE_DIR"):
    sys.path.insert(0, os.environ["GMCORE_DIR"])
sys.path.insert(1, HERE)
sys.path.insert(2, os.path.join(HERE, "data"))
import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import mars_tree  # noqa: E402
from puct_rs import PuctRS, _fen_key  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402


def second_net(teacher):
    m = copy.deepcopy(teacher)
    g = torch.Generator().manual_seed(7)
    for p in m.parameters():
        p.data.add_(torch.randn(p.shape, generator=g) * 0.05)
    return m.eval()


def qualifying(e, tree):
    dep, _, _, vis, _ = tree.node_table()
    _, _, expd, term = tree.links()
    dep, vis, expd = np.asarray(dep), np.asarray(vis, np.float64), np.asarray(expd, bool)
    term = np.frombuffer(term, np.uint8) if isinstance(term, (bytes, bytearray)) else np.asarray(term)
    thr = max(e.casc_min, e.casc_frac * float(vis[0]))
    return np.nonzero(expd & (term == 0) & ((dep <= e.casc_depth) | (vis >= thr)))[0].tolist()


def direct(ev, fen):
    t = mars_tree.gmcore.Tree(fen, None)
    lg = np.asarray(t.root_legal(), np.int64)
    k = np.frombuffer(t.root_key(), np.uint8).reshape(1, 35).copy()
    pr, qv, val = ev.run(k, np.array([len(lg)]), lg)
    return lg, qv, float(val[0])


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    t2 = second_net(teacher)
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "puct_rs.py.pre_a3")
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True, nncache=5000)
    gdp = dict(contempt=-0.15, popp=1.5)

    # 1. off == frozen source
    for name, kw in (("defaults", {}), ("gdp", gdp)):
        r_old = game(old.PuctRS(teacher, dev, **base, **kw), 10, 300, seed=11)
        r_new = game(PuctRS(teacher, dev, **base, **kw), 10, 300, seed=11)
        same(r_old, r_new)
        print(f"1. --cascade off == frozen source ({name}): {len(r_new)} plies identical")

    # 2. the key of every expanded node == gmcore's
    e = PuctRS(teacher, dev, **base)
    nk = 0
    for f in ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
              "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", chess.STARTING_FEN):
        _, info = e.search(chess.Board(f), sims=400)
        assert "nodes" in info, f
        tree = e.last_tree
        _, _, expd, _ = tree.links()
        for i in np.nonzero(np.asarray(expd, bool))[0].tolist():
            fen = tree.node_fen(i)
            assert _fen_key(fen) == bytes(mars_tree.gmcore.Tree(fen, None).root_key()), fen
            nk += 1
    print(f"2. _fen_key == gmcore's key on {nk} expanded nodes (incl. an en-passant position)")
    if hasattr(mars_tree.gmcore.Tree, "casc_nodes"):
        nw = 0
        for frac, mn, d in ((0.01, 16.0, 1), (0.05, 4.0, 0), (0.002, 1.0, 2)):
            e.casc_frac, e.casc_min, e.casc_depth = frac, mn, d
            want = qualifying(e, tree)
            _, nv, _ = tree.root_stats()
            thr = max(mn, frac * float(np.sum(np.asarray(nv, np.float64))))
            pid, pk, _, pc, pn, _ = tree.casc_nodes(thr, d)
            pid = np.frombuffer(pid, np.uint32).tolist()
            assert pid == want, (frac, mn, d, len(pid), len(want))
            pk = np.frombuffer(pk, np.uint8).reshape(len(pid), 35)
            pn = np.frombuffer(pn, "<u2")
            for j, i in enumerate(pid):
                assert pk[j].tobytes() == _fen_key(tree.node_fen(i)) and pn[j] == len(tree.node_edges(i)[0])
            nw += len(pid)
        print(f"2b. Tree.casc_nodes == a full scan's qualifying nodes (3 thresholds, {nw} nodes, keys and counts equal)")
    else:
        print("2b. SKIPPED: this gmcore has no Tree.casc_nodes (the fallback scan is what runs)")

    # 3. second net == first net: identical to off
    for name, kw in (("defaults", {}), ("gdp", gdp)):
        r_off = game(PuctRS(teacher, dev, **base, **kw), 10, 300, seed=11)
        es = PuctRS(teacher, dev, **base, **kw, cascade=teacher, casc_every=1)
        r_same = game(es, 10, 300, seed=11)
        same(r_off, r_same)
        nn = sum(x[3].get("casc", {}).get("nodes", 0) for x in r_same)
        assert nn > 0, "the cascade corrected nothing"
        print(f"3. --cascade with the same net == off ({name}): {len(r_same)} plies identical, {nn} node corrections")

    # 4. a different second net
    for name, kw, every in (("defaults", {}, 1), ("gdp", gdp, 4)):
        e = PuctRS(teacher, dev, **base, **kw, cascade=t2, casc_every=every)
        seen = []
        orig = e._casc_apply

        def spy(tree, _o=orig):
            ids = _o(tree)
            seen.extend(ids)
            return ids
        e._casc_apply = spy
        rng_plies, checked, maxdv, maxdq, maxdw = 0, 0, 0.0, 0.0, 0.0
        b = chess.Board()
        import random
        rng = random.Random(5)
        res = []
        for ply in range(10):
            if b.is_game_over():
                break
            seen.clear()
            mv, info = e.search(b.copy(), sims=300)
            assert mv in b.legal_moves
            if "nodes" in info:
                assert len(seen) == len(set(seen)), "a node corrected twice in one search"
                tree = e.last_tree
                spy(tree)                            # the nodes expanded since the last tick
                done = set(seen)
                for i in qualifying(e, tree):
                    assert i in done, f"qualifying node {i} never corrected"
                    fen = tree.node_fen(i)
                    lg, q6, v6 = direct(e.ev, fen)
                    _, q5, v5 = direct(e.evc, fen)
                    c, p, q0, _, _ = (np.asarray(x) for x in tree.node_edges(i))
                    assert np.array_equal(c.astype(np.int64), lg)
                    _, _, _, _, vals = tree.node_table()
                    maxdv = max(maxdv, abs(float(vals[i]) - 0.5 * (v6 + v5)))
                    maxdq = max(maxdq, float(np.max(np.abs(q0 - 0.5 * (q6 + q5)))))
                    checked += 1
                dw, dn = tree.sums_error()
                assert dn == 0, dn
                maxdw = max(maxdw, dw)
                rng_plies += 1
            res.append((mv.uci(), info))
            b.push(mv)
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        assert maxdv < 1e-5 and maxdq < 1e-5 and maxdw < 1e-2, (maxdv, maxdq, maxdw)
        r_off = game(PuctRS(teacher, dev, **base, **kw), 10, 300, seed=5)
        r_on = game(PuctRS(teacher, dev, **base, **kw, cascade=t2, casc_every=every), 10, 300, seed=5)
        moved = sum(1 for a, c in zip(r_on, r_off) if not all(np.array_equal(x, y) for x, y in zip(a[2], c[2])))
        assert moved >= 1, "--cascade changed no root statistics"
        cs = [x[3]["casc"] for x in r_on if "casc" in x[3]]
        print(f"4. --cascade v2-net ({name}, every {every}): {rng_plies} searches, {checked} qualifying nodes == mean of "
              f"both nets (max |dv| {maxdv:.1e}, |dq| {maxdq:.1e}), sums_error <= {maxdw:.1e}, each corrected once; "
              f"root stats moved on {moved}/{len(r_on)} plies; per search nodes {np.mean([c['nodes'] for c in cs]):.1f}, "
              f"second-net evals {np.mean([c['evals'] for c in cs]):.1f}, ticks {np.mean([c['ticks'] for c in cs]):.1f}, "
              f"|v6 - v5| {np.mean([c['dv'] for c in cs]):.3f}")
    print("ALL OK (gmcore:", mars_tree.gmcore.__file__, ")")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f} s")

"""PUCT-RS tree reuse checks (CPU, small random model). Reuse off must be the search without reuse
exactly; reuse on must keep the played subtree unchanged and the sums exact.

    python test_puctrs_reuse.py [OLD_PUCT_RS]   # OLD_PUCT_RS: puct_rs.py before reuse, for test 1
"""
import importlib.util, os, random, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import mars_tree  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import FENS, models, stats  # noqa: E402


def links_child(tree, codes):
    """Node id reached from the root by the move codes (None if not in the tree)."""
    par, code, _, _ = tree.links()
    node = 0
    for c in codes:
        kids = [i for i, p in enumerate(par) if p == node and code[i] == c]
        if not kids:
            return None
        node = kids[0]
    return node


def play(eng, plies, sims, seed, pv_every=3, check=None):
    """A game of eng against a random / PV-copying opponent; returns kept-node counts."""
    random.seed(seed)
    b, kept = chess.Board(), []
    for ply in range(plies):
        if b.is_game_over():
            break
        mv, info = eng.search(b.copy(), sims=sims)
        assert mv in b.legal_moves
        kept.append(info.get("reused", 0))
        if check:
            check(eng, ply)
        b.push(mv)
        if b.is_game_over():
            break
        reply = None
        if ply % pv_every == 0:
            pv = eng.last_tree.pv(2)
            if len(pv) > 1:
                reply = chess.Move.from_uci(mars_tree._uci(pv[1]))
        if reply is None or reply not in b.legal_moves:
            reply = random.choice(list(b.legal_moves))
        b.push(reply)
    return kept


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    mk = lambda **kw: PuctRS(teacher, dev, syzygy=None, batch=64, graphs=False, **kw)
    boards = [chess.Board(f) for f in FENS]

    # 1. reuse off == the PUCT-RS source before reuse: identical moves and root statistics, on single
    #    positions and over a game (nothing may carry over between searches)
    if len(sys.argv) > 1:
        spec = importlib.util.spec_from_file_location("puct_rs_old", sys.argv[1])
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        e1 = old.PuctRS(teacher, dev, syzygy=None, batch=64, graphs=False)
        e2 = mk()
        for b in boards:
            m1, _ = e1.search(b.copy(), sims=1200)
            m2, _ = e2.search(b.copy(), sims=1200)
            assert m1 == m2 and all(np.array_equal(x, y) for x, y in zip(stats(e1), stats(e2))), b.fen()
        k1 = play(e1, 12, 600, seed=3)
        s1 = stats(e1)
        k2 = play(e2, 12, 600, seed=3)
        assert k1 == k2 == [0] * len(k1) and all(np.array_equal(x, y) for x, y in zip(s1, stats(e2)))
        print("1. reuse off == frozen PUCT-RS: identical moves and root statistics,", len(boards),
              "positions + a 12-move game")

    # 2. reuse on over a game: the sums stay exact after every search, every node is an
    #    evaluator node, and most searches start from a kept subtree
    def check(eng, ply):
        dw, dn = eng.last_tree.sums_error()
        assert dw < 1e-2 and dn == 0, (ply, dw, dn)
        d, p, a, v, x = eng.last_tree.node_table()
        term = eng.last_tree.links()[3]
        # terminal nodes (mate, draw) are never evaluated, so never flagged; every other node
        # is an evaluator node
        assert all(aa or t for aa, t in zip(a, term)), "PUCT-RS: a non-terminal non-anchor node"
        assert d[0] == 0 and a[0]
    e = mk(reuse=True)
    kept = play(e, 20, 800, seed=1, check=check)
    assert kept[0] == 0 and sum(k > 0 for k in kept[1:]) >= len(kept[1:]) // 2, kept
    print("2. reuse over a game: kept nodes per move", kept)

    # 3. the kept subtree is moved unchanged: the new root's edges (codes, priors, q0, visits,
    #    value sums) equal those of the same node in the previous tree, exactly
    e = mk(reuse=True)
    b = chess.Board()
    n_checked = 0
    for ply in range(6):
        e.search(b.copy(), sims=2500)
        t = e.last_tree
        pv = t.pv(2)
        if len(pv) < 2:
            break
        oid = links_child(t, pv)
        if oid is None or not t.links()[2][oid]:
            break
        before = t.node_edges(oid)
        visits_before = t.node_edge_sums()[0][oid]
        for c in pv:
            b.push(chess.Move.from_uci(mars_tree._uci(c)))
        t2 = e._reused_tree(b.copy())
        assert t2 is not None
        after = t2.node_edges(0)
        assert all(list(x) == list(y) for x, y in zip(before, after)), "kept root edges changed"
        sub = t2.node_edge_sums()[0][0]                      # new root nsum
        assert abs(sum(after[3]) - sub) < 1e-3 and sub <= visits_before
        e._last = (t2, b.fen(), list(b.move_stack))          # hand it back for the next search
        n_checked += 1
    assert n_checked >= 3, n_checked
    print(f"3. kept subtree moved unchanged ({n_checked} re-roots, root edges equal exactly)")

    # 4. reused search: the root's visits = kept + this move's budget; moves legal; sums exact
    e = mk(reuse=True)
    b = chess.Board()
    e.search(b.copy(), sims=1500)
    pv = e.last_tree.pv(2)
    for c in pv[:2]:
        b.push(chess.Move.from_uci(mars_tree._uci(c)))
    kept_root = e.last_tree.node_edge_sums()[0][links_child(e.last_tree, pv[:2])]
    mv, info = e.search(b.copy(), sims=640)
    n = np.asarray(e.last_tree.root_stats()[1], np.float64).sum()
    assert info["reused"] > 0 and mv in b.legal_moves
    assert abs(n - (kept_root - 1 + 640)) <= 64, (n, kept_root)   # duplicates/terminals: within a batch
    dw, dn = e.last_tree.sums_error()
    assert dw < 1e-2 and dn == 0
    print(f"4. reused search: root visits {n:.0f} = kept {kept_root - 1:.0f} + 640 new (within a batch)")

    # 5. no reuse across a transposition (same FEN, other history), an unrelated position, or a
    #    new game (uci_loop clears _last on ucinewgame)
    e = mk(reuse=True)
    b1 = chess.Board(); [b1.push_uci(u) for u in ("g1f3", "g8f6", "b1c3")]
    e.search(b1.copy(), sims=300)
    b2 = chess.Board(); [b2.push_uci(u) for u in ("b1c3", "g8f6", "g1f3", "b8c6")]
    assert e._reused_tree(b2) is None
    e.search(b1.copy(), sims=300)
    assert e._reused_tree(chess.Board(FENS[2])) is None
    print("5. transposed history / unrelated position -> fresh search")

    # 6. early stop (smart): off runs to the deadline; a huge factor (nothing left to add) stops
    #    after the first two batches with the most visited move; untimed searches never stop early
    import time
    b = boards[3]
    e = mk()
    t0 = time.time(); _, info = e.search(b.copy(), sims=10 ** 6, deadline=time.time() + 4.0)
    assert "smart_stop" not in info and time.time() - t0 >= 3.9
    # the rule itself: lead vs visits still to come (rate x time left, capped by the budget) / smart
    class Stub:
        def __init__(self, nv):
            self.nv = nv
        def root_stats(self):
            return [], self.nv, []
    e = mk(smart=1.33)
    now = time.time()
    assert not e._decided(Stub([100.0, 10.0, 5.0]), 128, now - 1.0, now + 1.0, 10 ** 6)   # 90 < 128/1.33
    assert e._decided(Stub([200.0, 10.0, 5.0]), 128, now - 1.0, now + 1.0, 10 ** 6)      # 190 > 96
    assert e._decided(Stub([100.0, 10.0]), 128, now - 1.0, now + 1.0, 178)               # budget: 50/1.33
    assert not e._decided(Stub([50.0, 50.0]), 128, now - 1.0, now + 0.0, 10 ** 6)       # a tie never stops
    # in a search: a huge factor stops at the first check where the top move strictly leads (the
    # random model spreads its visits, so ties at the top are possible on some positions)
    e = mk(smart=1e9)
    early = 0
    for bb in boards:
        t0 = time.time(); mv, info = e.search(bb.copy(), sims=10 ** 6, deadline=time.time() + 3.0)
        if "mate1" in info:
            continue
        c, n, _ = e.last_tree.root_stats()
        if "smart_stop" in info:
            early += 1
            assert info["smart_stop"] < 2.95 and mv.uci() == mars_tree._uci(c[int(np.argmax(n))]), info
            s = np.sort(np.asarray(n)); assert s[-1] > s[-2]
    assert early >= 2, early
    _, info = e.search(b.copy(), sims=640)
    assert "smart_stop" not in info and sum(e.last_tree.root_stats()[1]) >= 639
    # a realistic factor: whenever it stops, the lead really exceeded what was left
    e = mk(smart=1.33)
    stops = 0
    for bb in boards:
        mv, info = e.search(bb.copy(), sims=10 ** 6, deadline=time.time() + 2.0)
        if "smart_stop" in info:
            stops += 1
            n = np.sort(np.asarray(e.last_tree.root_stats()[1]))
            assert n[-1] > n[-2], n[-2:]
    print(f"6. early stop: off runs to the deadline; huge factor stops at the first strict lead; "
          f"untimed never stops; factor 1.33 stopped {stops} of {len(boards)} searches")

    # 7. reuse and early stop together: the root counts the rule reads include the kept
    #    visits, and a huge factor stops a reused search early (at the first strict lead: a tie at
    #    the first check waits for the next batch); over a timed game the sums stay exact and the
    #    move played is the most visited
    e = mk(reuse=True, smart=1e9)
    b = chess.Board()
    e.search(b.copy(), sims=3000)
    pv = e.last_tree.pv(2)
    for c in pv[:2]:
        b.push(chess.Move.from_uci(mars_tree._uci(c)))
    kept_root = e.last_tree.node_edge_sums()[0][links_child(e.last_tree, pv[:2])]
    mv, info = e.search(b.copy(), sims=10 ** 6, deadline=time.time() + 3.0)
    n = np.sort(np.asarray(e.last_tree.root_stats()[1], np.float64))
    assert info["reused"] > 0 and mv in b.legal_moves
    assert "smart_stop" in info and info["smart_stop"] < 2.95 and n[-1] > n[-2], info
    assert abs(n.sum() - (kept_root - 1 + info["evals"])) <= 64, (n.sum(), kept_root, info)
    e = mk(reuse=True, smart=1.33)
    b, stops, reused = chess.Board(), 0, 0
    random.seed(5)
    for ply in range(10):
        if b.is_game_over():
            break
        mv, info = e.search(b.copy(), sims=10 ** 6, deadline=time.time() + 1.0)
        c, n, _ = e.last_tree.root_stats()
        assert mv in b.legal_moves
        dw, dn = e.last_tree.sums_error()
        assert dw < 1e-2 and dn == 0, (ply, dw, dn)
        if "mate1" not in info:
            assert mv.uci() == mars_tree._uci(c[int(np.argmax(n))]), info
        stops += "smart_stop" in info; reused += info.get("reused", 0) > 0
        b.push(mv)
        if b.is_game_over():
            break
        pv = e.last_tree.pv(2)
        reply = chess.Move.from_uci(mars_tree._uci(pv[1])) if len(pv) > 1 else None
        b.push(reply if reply in b.legal_moves else random.choice(list(b.legal_moves)))
    assert reused >= 3, reused
    print(f"7. reuse + early stop: root counts include the kept visits, a reused search stops early; timed game: "
          f"{reused} reused searches, {stops} early stops, sums exact, most-visited move played")

    # 8. compile_buckets routing (no torch.compile on the CPU: a stand-in forward marks the
    #    compiled path): only the listed buckets get it, () means every bucket, off means none
    from eval_graph import GraphedEvaluator
    stand_in = lambda *x: teacher(*x)
    for cb, want in (((64,), {64}), ((), {1, 2, 4, 8, 16, 32, 64}), ((8, 64), {8, 64})):
        ev = GraphedEvaluator(teacher, dev, graphs=False, compile_buckets=cb)
        ev.compiled, ev.fwd = True, stand_in
        got = {B for B in (1, 2, 4, 8, 16, 32, 64) if ev._step(B).model is stand_in}
        assert got == want and all(ev._step(B).model is teacher for B in (1, 2, 4, 8, 16, 32, 64) if B not in want), (cb, got)
    ev = GraphedEvaluator(teacher, dev, graphs=False, compile_buckets=(64,))
    assert not ev.compiled and ev._step(64).model is teacher
    print("8. compile_buckets: only the listed batch sizes take the compiled forward; () = all; off = none")
    print("ALL OK")


if __name__ == "__main__":
    main()

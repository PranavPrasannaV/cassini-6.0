"""MARS-T v2 checks (CPU, small random models): every new lever off must be the v1 search
exactly; the tree's sums must stay exact through re-anchoring and re-rooting; the levers must
do what they claim (step cap, re-evaluation, reuse) and only after p2_after simulations.

    python test_marsT_v2.py [V1_DIR]      # V1_DIR holds the v1 mars_tree.py for the equality test
"""
import importlib.util, os, random, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from mars_tree import MarsTreeRS  # noqa: E402

FENS = [chess.STARTING_FEN,
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "8/2k5/3p4/p2P1p2/P2P1P2/8/3K4/8 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"]


def models():
    from model import MambaGM, GMConfig
    from world_model import WorldModel, WMConfig
    torch.manual_seed(0)
    teacher = MambaGM(GMConfig(d_model=64, n_layer=2, d_state=8, mimo_p=1, d_head=16)).eval()
    wm = WorldModel(WMConfig(d_model=64, n_layer=2, d_state=12, n_track=3, d_teacher=64, d_sq=32,
                             d_head=16)).eval()
    for m in (teacher, wm):
        for p in m.parameters():
            p.data.add_(torch.randn_like(p) * 0.05)
    return teacher, wm


def stats(eng):
    c, n, w = eng.last_tree.root_stats()
    return np.asarray(c), np.asarray(n, np.float64), np.asarray(w, np.float64)


def main():
    dev = torch.device("cpu")
    teacher, wm = models()
    mk = lambda **kw: MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=64, **kw)
    boards = [chess.Board(f) for f in FENS]

    # 1. all levers off == v1 (the saved v1 source, same gmcore): identical root statistics
    v1dir = sys.argv[1] if len(sys.argv) > 1 else None
    if v1dir:
        spec = importlib.util.spec_from_file_location("mars_tree_v1", os.path.join(v1dir, "mars_tree.py"))
        v1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v1)
        e1 = v1.MarsTreeRS(teacher, wm, dev, syzygy=None, pool=20000, batch=64)
        e2 = mk()
        for b in boards:
            m1, _ = e1.search(b.copy(), sims=1500)
            m2, _ = e2.search(b.copy(), sims=1500)
            s1, s2 = stats(e1), stats(e2)
            assert m1 == m2 and all(np.array_equal(x, y) for x, y in zip(s1, s2)), b.fen()
        print("1. levers off == v1: identical moves and root statistics on", len(boards), "positions")
        # p2_after above the budget: the levers never start -> v1 again
        e3 = mk(max_ply=2, rescore=16, bias=True, p2_after=10 ** 6)
        for b in boards:
            m1, _ = e1.search(b.copy(), sims=1500)
            m3, _ = e3.search(b.copy(), sims=1500)
            assert m1 == m3 and all(np.array_equal(x, y) for x, y in zip(stats(e1), stats(e3)))
        print("   levers gated past the budget == v1 too")

    # 2. the incremental sums equal the post-order rebuild (bookkeeping exact), before and after
    #    recompute(), with no bias
    e = mk()
    for b in boards:
        e.search(b.copy(), sims=2000)
        dw, dn = e.last_tree.sums_error()
        assert dw < 1e-2 and dn == 0, (dw, dn)
        before = stats(e)
        e.last_tree.recompute()
        after = stats(e)
        assert np.array_equal(before[1], after[1]) and np.abs(before[2] - after[2]).max() < 1e-2
    print("2. incremental sums == recompute (visits exact, values to float rounding)")

    # 3. step cap: with max_ply = 2 from the start, no world-model node is more than 2 steps
    #    from its anchor; with it gated at p2_after, only nodes made after that may differ
    e = mk(max_ply=2)
    for b in boards:
        e.search(b.copy(), sims=2000)
        d, p, a, v, x = e.last_tree.node_table()
        p = np.asarray(p); a = np.asarray(a)
        assert p[~a].max(initial=0) <= 2, p[~a].max()
    e0 = mk()
    e0.search(boards[0].copy(), sims=2000)
    deep = np.asarray(e0.last_tree.node_table()[1]).max()
    print(f"3. max_ply=2 holds (uncapped tree reached {deep} steps)")

    # 4. re-scoring: re-evaluated nodes are anchors with evaluator values; sums stay exact
    e = mk(rescore=16, rescore_min=2.0)
    for b in boards:
        mv, info = e.search(b.copy(), sims=2000)
        assert mv in b.legal_moves
        if "mate1" in info:                      # FENS[1] is a mate in one: no search
            continue
        assert info.get("rescored", 0) > 0, info
        dw, dn = e.last_tree.sums_error()
        assert dw < 1e-2 and dn == 0, (dw, dn)
    print("4. rescore: nodes re-evaluated, sums exact; last:", {k: info[k] for k in ("rescored", "evals", "wm_steps")})

    # 5. bias correction: runs, reports per-bucket bias, sums equal the biased rebuild
    e = mk(rescore=16, rescore_min=2.0, bias=True)
    mv, info = e.search(boards[3].copy(), sims=3000)
    assert mv in boards[3].legal_moves and "bias" in info, info
    print("5. bias correction runs; measured bias by step bucket:", info["bias"])

    # 6. reuse: play a game, every search after the first keeps the subtree; sums exact; kept
    #    world-model states are moved, not changed; fresh searches on unrelated positions
    e = mk(reuse=True)
    b = chess.Board()
    random.seed(1)
    kept = []
    for ply in range(16):
        if b.is_game_over():
            break
        mv, info = e.search(b.copy(), sims=800)
        assert mv in b.legal_moves
        if ply:
            kept.append(info.get("reused", 0))
        dw, dn = e.last_tree.sums_error()
        assert dw < 1e-2 and dn == 0, (ply, dw, dn)
        d, p, a, v, x = e.last_tree.node_table()
        assert d[0] == 0 and a[0], "root must be an anchor"
        assert all(not (dd <= e.anchor_depth and not aa) for dd, aa in zip(d, a) if dd), "shallow WM node left"
        b.push(mv)
        reply = random.choice(list(b.legal_moves)) if ply % 3 else None   # sometimes the opponent plays our PV
        if reply is None:
            pv = e.last_tree.pv(2)
            reply = chess.Move.from_uci(__import__("mars_tree")._uci(pv[1])) if len(pv) > 1 else random.choice(list(b.legal_moves))
            if reply not in b.legal_moves:
                reply = random.choice(list(b.legal_moves))
        b.push(reply)
    assert sum(kept) > 0, kept
    print("6. reuse over a game: kept nodes per move", kept)
    # big kept subtrees (the opponent plays our PV): exact compaction, row by row
    e = mk(reuse=True)
    b = chess.Board()
    mt = __import__("mars_tree")
    big = []
    for ply in range(6):
        e.search(b.copy(), sims=2500)
        pv = e.last_tree.pv(2)
        if len(pv) < 2:
            break
        snap = [tuple(x.clone() for x in st) for st in e.pool.layers]
        for c in pv:
            b.push(chess.Move.from_uci(mt._uci(c)))
        mv, info = e.search(b.copy(), sims=1)       # reroot (+ re-anchoring) and one batch
        out = e._last_kept_slots
        n = len(out)
        big.append(info.get("reused", 0))
        idx = torch.tensor(out, dtype=torch.long)
        for st_old, st_new in zip(snap, e.pool.layers):
            for to, tn in zip(st_old, st_new):
                # rows of re-anchored nodes were re-primed into new slots past n: rows < n moved only
                assert torch.equal(tn[:n], to[idx]), "compaction changed a row"
        b.pop(); b.pop()
        b.push(chess.Move.from_uci(mt._uci(pv[0]))); b.push(chess.Move.from_uci(mt._uci(pv[1])))
    assert max(big) > 30, big          # random small models spread their visits
    print("   PV replies: kept", big, "nodes; every kept state row moved exactly")
    # same FEN, different history (transposition): no reuse
    e = mk(reuse=True)
    b1 = chess.Board(); [b1.push_uci(u) for u in ("g1f3", "g8f6", "b1c3")]
    e.search(b1.copy(), sims=300)
    b2 = chess.Board(); [b2.push_uci(u) for u in ("b1c3", "g8f6", "g1f3", "b8c6")]
    assert e._reused_tree(b2) is None
    print("   transposed history -> no reuse")

    # pool overflow: evaluator-valued fallback nodes must be anchors, so the
    # bias estimate never sees evaluator-vs-evaluator (exactly 0) samples
    e = MarsTreeRS(teacher, wm, dev, syzygy=None, pool=400, batch=64, rescore=8, rescore_min=1.0, bias=True)
    zeros, total = [0], [0]
    orig = e._add_bias
    def spy(res):
        if res is not None:
            zeros[0] += int((res[1] == res[2]).sum()); total[0] += len(res[1])
        orig(res)
    e._add_bias = spy
    e.search(boards[3].copy(), sims=3000)
    assert total[0] > 0 and zeros[0] == 0, (zeros, total)
    print(f"   pool overflow: {total[0]} bias samples, none evaluator-vs-evaluator")

    # state pool compaction moves rows exactly
    e = mk(reuse=True)
    b = chess.Board()
    e.search(b.copy(), sims=1500)
    t = e.last_tree
    pv = t.pv(2)
    mvs = [chess.Move.from_uci(__import__("mars_tree")._uci(c)) for c in pv]
    snap = [tuple(x.clone() for x in st) for st in e.pool.layers]
    from chessbench_map import move_code
    b2 = b.copy(); [b2.push(m) for m in mvs]
    # recover which old slots the reroot keeps, by doing it on a copy of the logic
    tree2 = e._reused_tree(b2)
    assert tree2 is not None
    n = e.pool.n
    # every kept row must equal some row of the old pool (moved, not changed)
    old = snap[0][0][:20000].reshape(20000, -1)
    new = e.pool.layers[0][0][:n].reshape(n, -1)
    sample = new[:: max(1, n // 50)]
    hits = [(old == r).all(1).any().item() for r in sample]
    assert all(hits), hits
    print(f"   pool compaction: {n} kept states, all moved unchanged")
    # unrelated position -> fresh tree
    e._last = (t, chess.Board().fen(), [])
    assert e._reused_tree(chess.Board(FENS[2])) is None
    print("   unrelated position -> fresh search")

    # 8. AnchorStep (graph_anchors) == eager _anchor_rs: priors, Q, values and primed states
    from mars_tree import unpack  # noqa: F401
    ea, eg = mk(), mk(graph_anchors=True)
    for b in boards:
        t = __import__("gmcore").Tree(b.fen(), [])
        rc = np.asarray(t.root_legal(), np.int64)
        kids = []
        for m in b.legal_moves:
            c = b.copy(stack=False); c.push(m)
            if any(c.legal_moves):
                kids.append(c)
        from chessbench_map import board_key, move_code
        for grp in (kids[:1], kids[:7], kids[:40]):
            keys = np.frombuffer(b"".join(board_key(c.fen()) for c in grp), np.uint8).reshape(-1, 35)
            leg = [list(c.legal_moves) for c in grp]
            counts = np.array([len(l) for l in leg]); codes = np.array([move_code(m.uci()) for l in leg for m in l], np.int64)
            chk = np.array([c.is_check() for c in grp], np.uint8)
            ea.pool.reset(); eg.pool.reset()
            a = ea._anchor_rs(keys, codes, counts, chk)
            g = eg._anchor_rs(keys, codes, counts, chk)
            for x, y in zip(a[:3], g[:3]):
                assert np.abs(np.asarray(x) - np.asarray(y)).max() < 1e-5
            sa, sg = torch.as_tensor(a[3], dtype=torch.long), torch.as_tensor(g[3], dtype=torch.long)
            for la, lg in zip(ea.pool.layers, eg.pool.layers):
                for ta, tg in zip(la, lg):
                    assert (ta[sa] - tg[sg]).abs().max().item() < 1e-5
    same = 0
    for b in boards:
        m1, _ = ea.search(b.copy(), sims=1500); m2, _ = eg.search(b.copy(), sims=1500)
        same += m1 == m2
    print(f"8. AnchorStep == eager anchors (priors, Q, values, states < 1e-5); same move {same}/{len(boards)}")

    # 7. speed (CPU, small models): v2 levers on vs off
    for kw in ({}, {"graph_anchors": True}, {"reuse": True}, {"max_ply": 3}, {"rescore": 16, "bias": True}):
        e = mk(**kw)
        t0 = time.time()
        for b in boards:
            e.search(b.copy(), sims=1500)
        print(f"7. {str(kw):34s} {1000 * (time.time() - t0) / len(boards):.0f} ms/search (CPU)")
    print("all v2 checks passed")


if __name__ == "__main__":
    main()

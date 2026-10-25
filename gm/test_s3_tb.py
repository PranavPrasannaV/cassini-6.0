"""Tests for Syzygy WDL probes inside the Rust tree (gmcore Tree.set_tb, PuctRS tb_tree).
CPU only, deterministic stand-in evaluations, small random model.

    python test_s3_tb.py SYZYGY_DIR [OLD_PUCT_RS]          # all checks
    python test_s3_tb.py --dump OUT.npz                    # frozen-tree dump (any gmcore build)
    python test_s3_tb.py --frozen OLD.npz                  # this build, set_tb never called == OLD

OLD_PUCT_RS: a puct_rs.py without tablebase probes in the tree; with it, tb_tree=0 must give that
engine's search exactly.
"""
import importlib.util, os, random, sys

import chess
import chess.syzygy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import gmcore  # noqa: E402

# 6 pieces: every capture lands in the 5-piece tables
ENDGAMES = ["4k3/8/8/8/2r5/3R4/4KP1p/8 w - - 0 1",
            "7k/p2q4/8/8/8/8/8/K2Q1R2 w - - 0 1",          # Qxd7 wins
            "8/5k2/8/3p1p2/4P3/5P2/3K4/8 w - - 0 1",
            "8/8/1k6/2b5/8/4N3/1PK1P3/8 b - - 0 1"]
TB_CODES = (3, 4, 5)                  # win, loss, draw for the side to move


def tree_wdl(tb, board):
    """python-chess WDL as the tree uses it: 2 -> win (3), -2 -> loss (4), else draw (5)."""
    w = tb.probe_wdl(board)
    return 3 if w == 2 else 4 if w == -2 else 5


def fake_eval(fens, counts):
    """Deterministic stand-in for the evaluator: priors from a hash of the FEN, value too."""
    pr, q0, vals = [], [], []
    for f, n in zip(fens, counts):
        rs = np.random.default_rng(abs(hash_fen(f)) % (2 ** 32))
        p = rs.random(n).astype(np.float32) + 0.05
        pr += (p / p.sum()).tolist()
        q0 += (rs.random(n).astype(np.float32) * 0.4 - 0.2).tolist()
        vals.append(float(rs.random() * 1.2 - 0.6))
    return pr, q0, vals


def hash_fen(f):
    h = 1469598103934665603
    for ch in f.encode():
        h = ((h ^ ch) * 1099511628211) & (2 ** 63 - 1)
    return h


def run_tree(fen, sims, tb_pieces=None, batch=32):
    """A tree searched with fake_eval; set_tb only when tb_pieces is given (never on old builds)."""
    t = gmcore.Tree(fen, [])
    if tb_pieces is not None:
        t.set_tb(tb_pieces)
    n = len(t.root_legal())
    pr, q0, _ = fake_eval([fen], [n])
    t.expand_root(pr, q0, -1)
    done = 0
    while done < sims:
        ids, _, _, _, _, _, _, _, counts = t.select(batch, 1.8, 1.0, 65535)
        ids = np.frombuffer(ids, np.uint32).tolist()
        counts = np.frombuffer(counts, np.uint16).tolist()
        fens = [t.node_fen(i) for i in ids]
        pr, q0, vals = fake_eval(fens, counts)
        t.expand(ids, pr, q0, [-1] * len(ids), vals)
        done += batch
    return t


def dump(t):
    c, n, w = t.root_stats()
    par, code, ex, term = t.links()
    return dict(c=np.asarray(c), n=np.asarray(n), w=np.asarray(w), par=np.asarray(par),
                code=np.asarray(code), ex=np.asarray(ex), term=np.frombuffer(bytes(term), np.uint8))


def frozen_set():
    out = {}
    for k, f in enumerate(ENDGAMES + [chess.STARTING_FEN]):
        for key, v in dump(run_tree(f, 1500)).items():
            out[f"{k}_{key}"] = v
    return out


def main():
    if sys.argv[1] == "--dump":
        np.savez(sys.argv[2], **frozen_set())
        print("frozen dump written:", sys.argv[2])
        return
    if sys.argv[1] == "--frozen":
        old, new = np.load(sys.argv[2]), frozen_set()
        assert set(old.files) == set(new), "dump keys differ"
        for k in new:
            assert np.array_equal(old[k], new[k]), f"frozen tree changed: {k}"
        print(f"0. set_tb never called == the build before S3: {len(new)} arrays identical over",
              len(ENDGAMES) + 1, "trees")
        return
    tbdir = sys.argv[1]
    tb = chess.syzygy.open_tablebase(tbdir)
    n_files, mp = gmcore.syzygy_open(tbdir)
    assert mp >= 5, mp

    # 1. the Rust probe agrees with python-chess on random 3-5 piece positions (counter 0, no castling)
    rnd = random.Random(7)
    pieces = "QRBNPqrbnp"
    agree = tried = 0
    while tried < 400:
        b = chess.Board(None)
        sq = rnd.sample(range(64), 5)
        b.set_piece_at(sq[0], chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(sq[1], chess.Piece(chess.KING, chess.BLACK))
        for s in sq[2:2 + rnd.randint(1, 3)]:
            p = chess.Piece.from_symbol(rnd.choice(pieces))
            if p.piece_type == chess.PAWN and chess.square_rank(s) in (0, 7):
                continue
            b.set_piece_at(s, p)
        b.turn = rnd.random() < 0.5
        if not b.is_valid():
            continue
        tried += 1
        w_rs = gmcore.syzygy_wdl(b.fen())
        assert w_rs == tb.probe_wdl(b), (b.fen(), w_rs, tb.probe_wdl(b))
        agree += 1
    print(f"1. Rust WDL == python-chess WDL on {agree} random 3-5 piece positions")

    # 2. tb on: every node with <= 5 pieces, counter 0, no castling is an exact terminal with the
    #    tables' result; no other node is; sums exact; recompute keeps the root; tb_hits counts them
    hits_all = 0
    for f in ENDGAMES:
        t = run_tree(f, 3000, tb_pieces=5)
        par, code, ex, term = t.links()
        term = np.frombuffer(bytes(term), np.uint8)
        n_tb = 0
        for i in range(1, len(par)):
            b = chess.Board(t.node_fen(i))
            want = (len(b.piece_map()) <= 5 and b.halfmove_clock == 0 and not b.castling_rights
                    and term[i] not in (1, 2) and not b.is_game_over(claim_draw=False))
            if want:
                assert term[i] == tree_wdl(tb, b), (f, b.fen(), term[i], tree_wdl(tb, b))
                assert not ex[i], "a tablebase node was expanded"
                n_tb += 1
            else:
                assert term[i] not in TB_CODES, (b.fen(), term[i])
        assert n_tb == t.tb_hits() and n_tb > 0, (f, n_tb, t.tb_hits())
        dw, dn = t.sums_error()
        assert dw < 1e-2 and dn == 0, (dw, dn)
        before = [np.asarray(x, np.float64) for x in t.root_stats()]
        t.recompute()
        after = [np.asarray(x, np.float64) for x in t.root_stats()]
        assert np.array_equal(before[1], after[1]) and np.abs(before[2] - after[2]).max() < 1e-2
        hits_all += n_tb
    print(f"2. tb on: {hits_all} tablebase nodes over {len(ENDGAMES)} trees, each exact and never "
          "evaluated; sums exact; recompute agrees")

    # 3. a tablebase win one capture away is backed up as one: Qxd7 (KQR v Kp, a win) gets Q > 0.9
    t = run_tree(ENDGAMES[1], 3000, tb_pieces=5)
    c, n, w = (np.asarray(x, np.float64) for x in t.root_stats())
    qxd7 = chess.Move.from_uci("d1d7")
    k = [i for i, x in enumerate(c) if chess.Move.from_uci(_uci(int(x))) == qxd7][0]
    assert w[k] / n[k] > 0.9 and n[k] == n.max(), (w[k] / n[k], n[k], n.max())
    t0 = run_tree(ENDGAMES[1], 3000)
    c0, n0, w0 = (np.asarray(x, np.float64) for x in t0.root_stats())
    print(f"3. Qxd7 (tablebase win): Q {w[k] / n[k]:+.3f}, visits {int(n[k])}/{int(n.sum())} "
          f"(tb off: Q {w0[k] / max(n0[k], 1):+.3f}, visits {int(n0[k])})")

    # 4. set_tb(0) and set_tb past the tables' reach; reroot keeps tablebase terminals and the count
    t = gmcore.Tree(ENDGAMES[0], [])
    assert t.set_tb(0) == 0 and t.set_tb(9) == mp
    t = run_tree(ENDGAMES[0], 2000, tb_pieces=5)
    hits = t.tb_hits()
    pv = t.pv(2)
    t2 = t.reroot(pv, [])
    if t2 is not None:
        assert t.tb_hits() == hits
        term2 = np.frombuffer(bytes(t.links()[3]), np.uint8)
        for i in range(1, len(term2)):
            if term2[i] in TB_CODES:
                assert term2[i] == tree_wdl(tb, chess.Board(t.node_fen(i)))
    print("4. set_tb caps at the tables' reach; reroot keeps tablebase terminals exact")

    # 5. PuctRS: tb_tree=0 == the old puct_rs.py (same moves, same root statistics); tb_tree=5
    #    searches legally, reports hits, keeps sums exact, and finds the tablebase win
    import torch
    from puct_rs import PuctRS
    from test_marsT_v2 import FENS, models, stats
    dev = torch.device("cpu")
    teacher, _ = models()
    boards = [chess.Board(f) for f in FENS + ENDGAMES]
    if len(sys.argv) > 2:
        spec = importlib.util.spec_from_file_location("puct_rs_old", sys.argv[2])
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        e1 = old.PuctRS(teacher, dev, syzygy=tbdir, batch=64, graphs=False, reuse=True)
        e2 = PuctRS(teacher, dev, syzygy=tbdir, batch=64, graphs=False, reuse=True)
        for b in boards:
            m1, _ = e1.search(b.copy(), sims=800)
            m2, _ = e2.search(b.copy(), sims=800)
            assert m1 == m2 and all(np.array_equal(x, y) for x, y in zip(stats(e1), stats(e2))), b.fen()
        print(f"5a. tb_tree=0 == PuctRS before S3 on {len(boards)} positions (reuse on)")
    e = PuctRS(teacher, dev, syzygy=tbdir, batch=64, graphs=False, reuse=True, tb_tree=5)
    hits = 0
    for b in [chess.Board(f) for f in ENDGAMES]:
        mv, info = e.search(b.copy(), sims=1200)
        assert mv in b.legal_moves
        dw, dn = e.last_tree.sums_error()
        assert dw < 1e-2 and dn == 0
        hits += info.get("tb_hits", 0)
    mv, info = e.search(chess.Board(ENDGAMES[1]), sims=1200)
    assert mv == qxd7, mv
    assert hits > 0
    print(f"5b. PuctRS tb_tree=5: legal moves, sums exact, {hits} hits over {len(ENDGAMES)} searches, "
          f"plays Qxd7 (value {info['value']:+.3f})")
    print("ALL OK")


def _uci(code):
    f, t, p = code & 63, (code >> 6) & 63, code >> 12
    return chess.square_name(f) + chess.square_name(t) + ("", "n", "b", "r", "q")[p]


if __name__ == "__main__":
    main()

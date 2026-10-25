"""Tests for tactics.py against python-chess ground truth.  Run from gm/: python test_tactics.py

Every position goes through the real canonical path: FEN -> data/chessbench_map.board_key ->
loader.decode_board (black-to-move boards mirrored + colour-swapped). Ground truth is
computed with python-chess on the canonical board (board.mirror() when black is to move),
so 'ours' = WHITE there and python-chess square s == canonical square s.
"""
import os
import random
import sys
import time

import numpy as np
import torch
import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from loader import decode_board            # noqa: E402
from chessbench_map import board_key       # noqa: E402
import tactics                             # noqa: E402
from tactics import F_SQ, F_G, tactical_features, tactical_raw  # noqa: E402

TV600 = os.environ.get("TV600_BOARDS", "tv600.boards.npy")
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 10}
SYMS = "PNBRQKpnbrqk"


def keys_from_fens(fens):
    return torch.from_numpy(np.frombuffer(b"".join(board_key(f) for f in fens), dtype=np.uint8)
                            .reshape(len(fens), 35).copy())


def board_from_key(k):
    """Real-orientation python-chess board from a 35-byte key (independent of decode_board)."""
    b = chess.Board(None)
    for i in range(32):
        for j, v in enumerate((int(k[i]) & 15, int(k[i]) >> 4)):
            if v:
                b.set_piece_at(2 * i + j, chess.Piece.from_symbol(SYMS[v - 1]))
    b.turn = chess.BLACK if (int(k[32]) & 1) else chess.WHITE
    return b


def canon(board):
    return board.mirror() if board.turn == chess.BLACK else board


def xray_ref(b, s, color):
    n = 0
    f0, r0 = s % 8, s // 8
    for d, (df, dr) in enumerate(tactics.DIRS):
        seen = 0
        f, r = f0 + df, r0 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            pc = b.piece_at(f + 8 * r)
            if pc is not None:
                seen += 1
                if seen == 2:
                    kinds = (chess.ROOK, chess.QUEEN) if d < 4 else (chess.BISHOP, chess.QUEEN)
                    n += int(pc.color == color and pc.piece_type in kinds)
                    break
            f, r = f + df, r + dr
    return n


def reference(b):
    """b: canonical board, WHITE to move. Returns dict of numpy arrays matching tactical_raw."""
    W, Bk = chess.WHITE, chess.BLACK
    out = {k: np.zeros(64, dtype=np.int64) for k in
           ("our_cnt", "th_cnt", "our_lva", "th_lva", "our_x", "th_x", "our_pin", "th_pin",
            "our_hang", "th_hang", "checker")}
    for s in range(64):
        oa, ta = b.attackers(W, s), b.attackers(Bk, s)
        out["our_cnt"][s], out["th_cnt"][s] = len(oa), len(ta)
        out["our_lva"][s] = min((VAL[b.piece_type_at(a)] for a in oa), default=0)
        out["th_lva"][s] = min((VAL[b.piece_type_at(a)] for a in ta), default=0)
        out["our_x"][s], out["th_x"][s] = xray_ref(b, s, W), xray_ref(b, s, Bk)
        pc = b.piece_at(s)
        if pc is not None and pc.piece_type != chess.KING:
            v = VAL[pc.piece_type]
            if pc.color == W:
                out["our_pin"][s] = b.is_pinned(W, s)
                out["our_hang"][s] = len(ta) > 0 and (len(oa) == 0 or out["th_lva"][s] < v)
            else:
                out["th_pin"][s] = b.is_pinned(Bk, s)
                out["th_hang"][s] = len(oa) > 0 and (len(ta) == 0 or out["our_lva"][s] < v)
    for s in b.checkers():
        out["checker"][s] = 1
    out["in_check"] = int(b.is_check())
    return out


def random_fens(n, seed=1234):
    rng = random.Random(seed)
    fens = []
    while len(fens) < n:
        b = chess.Board()
        for _ in range(rng.randint(10, 220)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
            if rng.random() < 0.12:
                fens.append(b.fen())
        if not b.is_game_over() or rng.random() < 0.5:
            fens.append(b.fen())
    return fens[:n]


EXACT = ("our_cnt", "th_cnt", "our_lva", "th_lva", "our_x", "th_x", "our_pin", "th_pin",
         "our_hang", "th_hang", "checker")


def check_set(name, keys, boards):
    pieces, _, _ = decode_board(keys)
    raw = {k: v.numpy() for k, v in tactical_raw(pieces).items()}
    sq, glob = tactical_features(pieces)
    assert sq.shape == (len(boards), 64, F_SQ) and glob.shape == (len(boards), F_G)
    assert torch.isfinite(sq).all() and torch.isfinite(glob).all()
    n_check = 0
    for i, rb in enumerate(boards):
        b = canon(rb)
        ref = reference(b)
        for k in EXACT:
            got = raw[k][i].astype(np.int64)
            if not np.array_equal(got, ref[k]):
                bad = np.nonzero(got != ref[k])[0]
                raise AssertionError(f"{name}[{i}] {k} mismatch at canonical squares {bad.tolist()}: "
                                     f"got {got[bad].tolist()} want {ref[k][bad].tolist()}\n"
                                     f"orig {rb.fen()}\ncanon {b.fen()}")
        assert int(glob[i, 0]) == ref["in_check"], (name, i, rb.fen())
        assert round(float(glob[i, 1]) * 2) == len(b.checkers()), (name, i, rb.fen())
        assert abs(float(sq[i, :, 0].sum()) * 4 - np.minimum(ref["our_cnt"], 8).sum()) < 1e-3
        n_check += ref["in_check"]
        # material from python-chess
        mat = lambda c: sum(VAL[t] * len(b.pieces(t, c)) for t in (1, 2, 3, 4, 5))
        assert abs(float(glob[i, 2]) - min(mat(chess.WHITE) / 39, 2)) < 1e-6
        assert abs(float(glob[i, 3]) - min(mat(chess.BLACK) / 39, 2)) < 1e-6
    n_black = sum(rb.turn == chess.BLACK for rb in boards)
    print(f"[ok] {name}: {len(boards)} positions ({n_black} black-to-move, {n_check} in check), "
          f"exact match on {len(EXACT)} per-square fields x 64 squares + checkers/in_check/material")


def test_random_games():
    fens = random_fens(2000)
    check_set("random-games", keys_from_fens(fens), [chess.Board(f) for f in fens])


def test_tv600():
    if not os.path.exists(TV600):
        print(f"[skip] tv600 boards not found at {TV600}")
        return
    keys = torch.from_numpy(np.load(TV600))
    check_set("tv600", keys, [board_from_key(k) for k in keys.numpy()])


HAND = [
    # (fen, description, check(sq, glob)); squares are canonical (black-to-move mirrored)
    ("4k3/8/8/8/8/8/3R4/3RK3 w - - 0 1", "rook battery x-ray", lambda sq, g, r: (
        r["our_x"][0, chess.D7] == 1 and r["our_cnt"][0, chess.D7] == 1
        and r["our_x"][0, chess.D3] == 1 and r["our_x"][0, chess.D2] == 0)),
    ("4k3/8/8/8/3q4/8/8/3RK3 w - - 0 1", "x-ray through enemy queen", lambda sq, g, r: (
        r["our_x"][0, chess.D8] == 1 and r["our_cnt"][0, chess.D4] == 1
        and r["th_x"][0, chess.D1] == 0)),
    ("4k3/8/8/8/1b6/8/3N4/4K3 w - - 0 1", "pinned knight", lambda sq, g, r: (
        r["our_pin"][0, chess.D2] and r["th_x"][0, chess.E1] == 1 and not r["our_hang"][0, chess.D2])),
    ("4k3/8/8/3n4/8/8/8/3QK3 w - - 0 1", "hanging: undefended knight attacked by queen",
     lambda sq, g, r: r["th_hang"][0, chess.D5] and not r["our_hang"][0, chess.D1]),
    ("4k3/8/2p5/3q4/4P3/8/8/4K3 w - - 0 1", "hanging: defended queen attacked by pawn",
     lambda sq, g, r: r["th_hang"][0, chess.D5] and r["our_lva"][0, chess.D5] == 1
     and not r["th_hang"][0, chess.C6]),
    ("4k3/8/8/3n4/4P3/8/8/4K3 b - - 0 1", "black to move: our knight attacked by pawn (mirrored)",
     # canonical: black knight d5 -> our knight d4, white pawn e4 -> their pawn e5
     lambda sq, g, r: r["our_hang"][0, chess.D4] and r["th_lva"][0, chess.D4] == 1
     and g[0, 8] == 1 / 8),
    ("4k3/8/8/8/8/2n5/8/R3K2R w - - 0 1", "knight attacks; king-zone pressure",
     lambda sq, g, r: r["th_cnt"][0, chess.A1] == 0 and r["th_cnt"][0, chess.E2] == 1
     and sq[0, chess.E2, 12] == 0.25),
    ("4k3/8/8/1B6/8/8/8/4K3 b - - 0 1", "black in check from bishop (canonical: our king e1 vs b4)",
     lambda sq, g, r: g[0, 0] == 1 and r["checker"][0, chess.B4] and g[0, 1] == 0.5),
    ("4k3/8/5N2/8/8/8/8/4R1K1 b - - 0 1", "double check", lambda sq, g, r: g[0, 1] == 1.0),
    ("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", "same-colour bishops (c1, f8)", lambda sq, g, r: g[0, 5] == 0),
    ("2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1", "opposite-colour bishops (c1, c8)", lambda sq, g, r: g[0, 5] == 1),
    ("2b1k3/8/8/8/8/8/8/2B1K3 b - - 0 1", "opposite-colour bishops, black to move", lambda sq, g, r: g[0, 5] == 1),
    ("2b1k3/8/8/8/8/8/8/1BB1K3 w - - 0 1", "two bishops: not OCB", lambda sq, g, r: g[0, 5] == 0),
]


def test_hand():
    fens = [h[0] for h in HAND]
    pieces, _, _ = decode_board(keys_from_fens(fens))
    raw_all = tactical_raw(pieces)
    sq_all, g_all = tactical_features(pieces)
    for i, (fen, desc, fn) in enumerate(HAND):
        r = {k: v[i:i + 1] for k, v in raw_all.items()}
        assert bool(fn(sq_all[i:i + 1], g_all[i:i + 1], r)), f"hand case failed: {desc} ({fen})"
    print(f"[ok] hand-made x-ray/hanging/pin/check/bishop cases: {len(HAND)}/{len(HAND)}")


def test_compile():
    fens = random_fens(64, seed=7)
    pieces, _, _ = decode_board(keys_from_fens(fens))
    ref_sq, ref_g = tactical_features(pieces)
    for backend in ("inductor", "aot_eager"):
        torch._dynamo.reset()
        saved = dict(tactics._CACHE)
        tactics._CACHE.clear()                  # also exercise the tables-not-cached path
        try:
            fn = torch.compile(tactical_features, fullgraph=True, backend=backend)
            sq, g = fn(pieces)
            sq2, g2 = fn(pieces)
        except Exception as e:                  # noqa: BLE001  (no C++ compiler on Windows)
            print(f"[skip] torch.compile backend={backend}: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
            continue
        finally:
            tactics._CACHE.update(saved)
        assert torch.equal(sq, ref_sq) and torch.equal(g, ref_g) and torch.equal(sq2, ref_sq)
        print(f"[ok] torch.compile(fullgraph=True, backend={backend}) matches eager")


def bench():
    torch.set_num_threads(os.cpu_count())
    fens = random_fens(1024, seed=99)
    allp, _, _ = decode_board(keys_from_fens(fens))
    for B in (64, 1024):
        p = allp[:B]
        for _ in range(3):
            tactical_features(p)
        n = 50 if B == 64 else 10
        t0 = time.perf_counter()
        for _ in range(n):
            tactical_features(p)
        dt = (time.perf_counter() - t0) / n
        print(f"[bench] CPU eager B={B}: {dt * 1e3:.2f} ms/batch, {dt / B * 1e6:.1f} us/position "
              f"({torch.get_num_threads()} threads)")


if __name__ == "__main__":
    t0 = time.time()
    test_hand()
    test_random_games()
    test_tv600()
    test_compile()
    bench()
    print(f"ALL TACTICS TESTS PASSED ({time.time() - t0:.1f}s)")

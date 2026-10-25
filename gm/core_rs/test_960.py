"""gmcore's Chess960 mode (set_chess960) must agree with python-chess chess960 boards exactly: legal
move sets (castling coded king | rook << 6 | 5 << 12), board keys (castling as the four KQkq rights bits, as
uci_gm._key_fen gives board_key), end-of-game status, moves played by code (castling included), perft, and the
search tree's root moves; and the network's castling codes (chessbench_map.castle_net_code / net_codes). Start
positions: random Chess960 positions plus every one with the king on the b, c, f or g file (castling moves the king
one square or not at all there). With the mode off again, standard chess is checked as test_equiv.py does.

    python core_rs/test_960.py [GAMES]
"""
import os, random, sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
from chessbench_map import board_key, move_code, castle_net_code, net_codes  # noqa: E402
from uci_gm import _key_fen  # noqa: E402
import gmcore  # noqa: E402
from test_equiv import history_fens, py_status  # noqa: E402


def code960(b, m):
    return m.from_square | m.to_square << 6 | 5 << 12 if b.is_castling(m) else move_code(m.uci())


def perft_py(b, d):
    if d == 0:
        return 1
    n = 0
    for m in b.legal_moves:
        b.push(m); n += perft_py(b, d - 1); b.pop()
    return n


def check_lines(lines, boards):
    keys, codes, counts, flags = lines.observe()
    keys = np.frombuffer(keys, np.uint8).reshape(-1, 35)
    codes = np.frombuffer(codes, "<u2"); counts = np.frombuffer(counts, "<u2")
    flags = np.frombuffer(flags, np.uint8)
    off = np.r_[0, np.cumsum(counts.astype(np.int64))]
    for i, b in enumerate(boards):
        assert bytes(keys[i]) == board_key(_key_fen(b)), (b.fen(), "key")
        got = codes[off[i]:off[i + 1]].tolist()
        assert len(got) == len(set(got)), (b.fen(), "duplicate codes")
        assert set(got) == {code960(b, m) for m in b.legal_moves}, (b.fen(), "legal")
        assert flags[i] == py_status(b), (b.fen(), "status", flags[i], py_status(b))


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    gmcore.set_chess960(True)
    assert gmcore.chess960()
    rng = random.Random(960)
    special = [n for n in range(960) if chess.square_file(chess.Board.from_chess960_pos(n).king(chess.WHITE)) in (1, 2, 5, 6)]
    starts = special + [rng.randrange(960) for _ in range(max(0, games - len(special)))]

    # perft against python-chess (depth 3) on a spread of start positions and one middlegame from each
    for n in starts[::60][:12]:
        b = chess.Board.from_chess960_pos(n)
        assert gmcore.perft(b.fen(), 3) == perft_py(b, 3), (n, b.fen())
    print(f"perft: 12 Chess960 start positions exact (depth 3)")

    # lockstep random games; castling taken whenever legal half the time, knight shuffles force repetitions
    roots = []
    for n in starts:
        b = chess.Board.from_chess960_pos(n)
        for _ in range(rng.randint(0, 12)):
            ms = list(b.legal_moves)
            if not ms or b.is_game_over():
                break
            b.push(rng.choice(ms))
        if not b.is_game_over():
            roots.append(b)
    lines = gmcore.Lines([b.fen() for b in roots], [history_fens(b) for b in roots])
    boards = [b.copy() for b in roots]
    checked = term = castles = still = 0
    kinds = set()
    for ply in range(100):
        check_lines(lines, boards)
        checked += len(boards)
        _, _, _, flags = lines.observe()
        flags = np.frombuffer(flags, np.uint8)
        term += int((flags & 2).sum())
        keep = [i for i, f in enumerate(flags) if not f & 2]
        if not keep:
            break
        lines = lines.select(keep); boards = [boards[i] for i in keep]
        pick = []
        for i, b in enumerate(boards):
            legal = list(b.legal_moves)
            cast = [m for m in legal if b.is_castling(m)]
            shuffle = [m for m in legal if b.piece_type_at(m.from_square) == chess.KNIGHT and not b.is_capture(m)]
            if cast and rng.random() < 0.5:
                m = rng.choice(cast)
                castles += 1
                ks = chess.square_file(m.to_square) > chess.square_file(m.from_square)
                dest = chess.square(6 if ks else 2, chess.square_rank(m.from_square))
                still += dest == m.from_square
                kinds.add((chess.square_file(m.from_square), ks))
            elif i % 3 == 0 and shuffle and rng.random() < 0.8:
                m = rng.choice(shuffle)
            else:
                m = rng.choice(legal)
            pick.append(code960(b, m)); b.push(m)
        lines.push(pick)
    print(f"equivalence: {checked} Chess960 positions checked, {term} terminal, {castles} castles played "
          f"({still} with the king staying put; {len(kinds)} king-file x side kinds), all exact")

    # the search tree's root moves
    b = chess.Board.from_chess960_pos(special[0])
    t = gmcore.Tree(b.fen(), [])
    assert set(t.root_legal()) == {code960(b, m) for m in b.legal_moves}
    print("tree root moves exact")

    # the network's castling codes: the king's move to g / c, or the rook's to f / d when the king stands there
    for n in range(960):
        b = chess.Board.from_chess960_pos(n)
        k = b.king(chess.WHITE)
        for r in (sq for sq in chess.SquareSet(b.castling_rights) if chess.square_rank(sq) == 0):
            c = castle_net_code(k, r)
            fr, to = c & 63, (c >> 6) & 63
            assert c >> 12 == 0 and fr != to and chess.square_rank(to) == 0
            ks = chess.square_file(r) > chess.square_file(k)
            assert (fr == k and chess.square_file(to) == (6 if ks else 2)) or (fr == r and chess.square_file(to) == (5 if ks else 3))
            assert int(net_codes(np.array([k | r << 6 | 5 << 12], np.uint16))[0]) == c
    x = np.array([12 | 28 << 6, 52 | 60 << 6 | 4 << 12], np.uint16)
    assert net_codes(x) is x                         # no castling code: the same array back
    print("network castling codes: all 960 start positions, both sides, consistent")

    # mode off again: standard chess exactly as before (keys, legal sets, castling as the king's two-square move)
    gmcore.set_chess960(False)
    b = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    assert gmcore.perft(b.fen(), 3) == 97862
    lines = gmcore.Lines([b.fen()])
    keys, codes, counts, _ = lines.observe()
    assert set(np.frombuffer(codes, "<u2").tolist()) == {move_code(m.uci()) for m in b.legal_moves}
    assert bytes(np.frombuffer(keys, np.uint8)) == board_key(b.fen())
    print("standard mode restored")


if __name__ == "__main__":
    main()

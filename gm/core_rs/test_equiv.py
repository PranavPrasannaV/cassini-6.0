"""gmcore must agree with python-chess exactly: board keys, legal move sets, and end-of-game
status (check / mate / stalemate / insufficient material / 50 moves / two-fold repetition as
chess.Board.is_repetition(2) counts it). Also perft on standard positions and a speed check.

    python core_rs/test_equiv.py [GAMES]
"""
import os, random, sys, time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
from chessbench_map import board_key, move_code  # noqa: E402
import gmcore  # noqa: E402

PERFT = [  # (fen, depth, nodes) from the chessprogramming wiki
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487),
]


def history_fens(board):
    """FENs of the positions since the last irreversible move, oldest first, current
    excluded: what gmcore.Lines needs to count repetitions as python-chess does."""
    b = board.copy()
    out = []
    while b.move_stack:
        m = b.pop()
        if b.is_irreversible(m):
            break
        out.append(b.fen())
    return out[::-1]


def py_status(b):
    f = 1 if b.is_check() else 0
    if not any(b.generate_legal_moves()):
        f |= 2 | (4 if f & 1 else 0)
    elif b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(2):
        f |= 2
    return f


def check_lines(lines, boards):
    keys, codes, counts, flags = lines.observe()
    keys = np.frombuffer(keys, np.uint8).reshape(-1, 35)
    codes = np.frombuffer(codes, "<u2"); counts = np.frombuffer(counts, "<u2")
    flags = np.frombuffer(flags, np.uint8)
    off = np.r_[0, np.cumsum(counts.astype(np.int64))]
    for i, b in enumerate(boards):
        assert bytes(keys[i]) == board_key(b.fen()), (b.fen(), "key")
        assert set(codes[off[i]:off[i + 1]].tolist()) == {move_code(m.uci()) for m in b.legal_moves}, (b.fen(), "legal")
        assert flags[i] == py_status(b), (b.fen(), "status", flags[i], py_status(b))
    return codes, counts, flags, off


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    for fen, d, n in PERFT:
        got = gmcore.perft(fen, d)
        assert got == n, (fen, d, got, n)
    print(f"perft: {len(PERFT)} standard positions exact")

    rng = random.Random(7)
    # lockstep random games; some lines are steered into knight shuffles to force repetitions
    roots = []
    for g in range(games):
        b = chess.Board()
        for _ in range(rng.randint(0, 40)):
            ms = list(b.legal_moves)
            if not ms or b.is_game_over():
                break
            b.push(rng.choice(ms))
        if not b.is_game_over():
            roots.append(b)
    lines = gmcore.Lines([b.fen() for b in roots], [history_fens(b) for b in roots])
    boards = [b.copy() for b in roots]
    checked = term = reps = mates = 0
    for ply in range(120):
        codes, counts, flags, off = check_lines(lines, boards)
        checked += len(boards)
        term += int((flags & 2).sum()); mates += int((flags & 4).sum())
        reps += sum(1 for b, f in zip(boards, flags) if f & 2 and b.is_repetition(2))
        keep = [i for i, f in enumerate(flags) if not f & 2]
        if not keep:
            break
        lines = lines.select(keep); boards = [boards[i] for i in keep]
        _, codes, counts, _ = lines.observe()
        codes = np.frombuffer(codes, "<u2"); off = np.r_[0, np.cumsum(np.frombuffer(counts, "<u2").astype(np.int64))]
        pick = []
        for i, b in enumerate(boards):
            legal = list(b.legal_moves)
            shuffle = [m for m in legal if b.piece_type_at(m.from_square) == chess.KNIGHT and not b.is_capture(m)]
            m = rng.choice(shuffle) if (i % 3 == 0 and shuffle and rng.random() < 0.8) else rng.choice(legal)
            pick.append(move_code(m.uci())); b.push(m)
        lines.push(pick)
    print(f"equivalence: {checked} positions checked, {term} terminal ({mates} mates, {reps} repetitions), all exact")

    # speed: one observe + push per ply for 1024 lines, vs python-chess doing the same work
    N = 1024
    starts = [roots[i % len(roots)] for i in range(N)]
    lines = gmcore.Lines([b.fen() for b in starts])
    t0 = time.perf_counter(); plies = 0
    for _ in range(16):
        _, codes, counts, _ = lines.observe()
        n = np.frombuffer(counts, "<u2").astype(np.int64)
        live = np.nonzero(n > 0)[0]
        if len(live) < len(n):                      # drop finished lines, re-observe
            lines = lines.select(live.tolist())
            _, codes, counts, _ = lines.observe()
            n = np.frombuffer(counts, "<u2").astype(np.int64)
        first = np.frombuffer(codes, "<u2")[np.r_[0, np.cumsum(n)[:-1]]]
        lines.push(first.tolist()); plies += len(n)
    t_rs = (time.perf_counter() - t0) / plies
    boards = [b.copy() for b in starts]
    t0 = time.perf_counter(); plies = 0
    for _ in range(4):
        for b in boards:
            board_key(b.fen()); legal = list(b.legal_moves); [move_code(m.uci()) for m in legal]
            py_status(b)
            if legal:
                b.push(legal[0])
            plies += 1
    t_py = (time.perf_counter() - t0) / plies
    print(f"speed per line-ply: gmcore {t_rs*1e6:.2f} us, python-chess {t_py*1e6:.1f} us ({t_py/t_rs:.0f}x)")


if __name__ == "__main__":
    main()

"""Random endgames with exact tablebase labels, as a training pack (loader.py format).

Stockfish 50 ms labels map every mate score to the same win probability, which leaves the
evaluator wrong on bare-king endings and flat in won positions. These rows teach exact results
with a slope:

  per legal move a, from the mover's side, read from the Syzygy WDL/DTZ of the child:
    win   1 - EPS * min(|DTZ|, CAP)      (a faster conversion is worth more)
    draw  0.5                            (also cursed wins / blessed losses: 50-move draws)
    loss  EPS * min(|DTZ|, CAP)          (a slower loss is worth more)
    mate  1.0, stalemate / insufficient material 0.5

Positions: 1-3 pieces besides the kings (3-5 men), piece types drawn with endgame-like weights,
colours at random, pawns on ranks 2-7; illegal positions (python-chess is_valid) are redrawn.
The halfmove clock is 0.

    python tb_gen.py OUT_PREFIX N --syzygy /mnt/syzygy [--procs 16] [--seed 0]
"""
import argparse
import os
import sys
import time

import chess
import chess.syzygy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chessbench_map import board_key, move_code  # noqa: E402

EPS, CAP = 0.0005, 100
PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
WEIGHTS = np.array([0.40, 0.10, 0.12, 0.23, 0.15])
N_EXTRA = ([1, 2, 3], [0.25, 0.40, 0.35])


def random_board(rng):
    while True:
        b = chess.Board(None)
        sq = rng.permutation(64)
        b.set_piece_at(int(sq[0]), chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(int(sq[1]), chess.Piece(chess.KING, chess.BLACK))
        k = rng.choice(N_EXTRA[0], p=N_EXTRA[1])
        j = 2
        for _ in range(k):
            pt = PIECES[rng.choice(5, p=WEIGHTS)]
            while pt == chess.PAWN and chess.square_rank(int(sq[j])) in (0, 7):
                j += 1
            b.set_piece_at(int(sq[j]), chess.Piece(pt, bool(rng.integers(2))))
            j += 1
        b.turn = bool(rng.integers(2))
        b.castling_rights = 0
        if b.is_valid() and not b.is_game_over():
            return b


def label(b, tb):
    """-> (move codes, win probabilities) for every legal move of b, or None if a probe fails."""
    codes, wins = [], []
    for m in b.legal_moves:
        b.push(m)
        try:
            if b.is_checkmate():
                w = 1.0
            elif b.is_stalemate() or b.is_insufficient_material():
                w = 0.5
            else:
                wdl = -tb.probe_wdl(b)               # the child's side is the opponent
                if wdl in (-1, 0, 1):
                    w = 0.5
                else:
                    d = min(abs(tb.probe_dtz(b)), CAP)
                    w = 1.0 - EPS * d if wdl == 2 else EPS * d
        except (KeyError, chess.syzygy.MissingTableError):
            b.pop()
            return None
        b.pop()
        codes.append(move_code(m.uci())); wins.append(w)
    return codes, wins


def work(args):
    seed, n, path = args
    rng = np.random.default_rng(seed)
    tb = chess.syzygy.open_tablebase(path)
    keys, offs, moves, wins = [], [0], [], []
    while len(keys) < n:
        b = random_board(rng)
        r = label(b, tb)
        if r is None:
            continue
        keys.append(np.frombuffer(board_key(b.fen()), np.uint8))
        moves += r[0]; wins += r[1]; offs.append(len(moves))
    tb.close()
    return (np.stack(keys), np.asarray(offs, np.int64), np.asarray(moves, np.uint16),
            np.round(np.asarray(wins) * 65535).astype(np.uint16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("n", type=int)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-task", type=int, default=20000)
    a = ap.parse_args()
    from multiprocessing import Pool
    tasks, left, s = [], a.n, 0
    while left > 0:
        k = min(a.per_task, left)
        tasks.append((a.seed * 100003 + s, k, a.syzygy)); left -= k; s += 1
    t0 = time.time()
    parts = []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap(work, tasks)):
            parts.append(r)
            done = sum(len(p[0]) for p in parts)
            print(f"[{time.time() - t0:6.0f}s] {done:,}/{a.n:,} positions", flush=True)
    keys = np.concatenate([p[0] for p in parts])
    offs, mv, wn, base = [np.zeros(1, np.int64)], [], [], 0
    for p in parts:
        offs.append(p[1][1:] + base); base += int(p[1][-1]); mv.append(p[2]); wn.append(p[3])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.save(a.out + ".boards.npy", keys)
    np.save(a.out + ".offsets.npy", np.concatenate(offs))
    np.save(a.out + ".moves.npy", np.concatenate(mv))
    np.save(a.out + ".win.npy", np.concatenate(wn))
    print(f"{len(keys):,} positions, {base:,} moves in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

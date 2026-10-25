"""Count hanging-piece positions in MARS self-play and in corpora played without the guard.

A position counts when the side to move can capture something at static-exchange gain >= 3, the
criterion fidelity_study.find_blunder_cases uses, so the rates compare directly with that probe.
Corpora, all scored the same way:
  1. MARS self-play (the DAgger corpus)
  2. random legal play (no guard, policy or search)
  3. MARS self-play with one random move injected, as the training augmentation does
  4. Stockfish principal variations, if --base is given

Usage:
    python guard_census.py --selfplay ~/selfplay_dyn [--base ~/training70m_final]
                           [--sample 20000] [--random-games 300]
"""

import os
import sys
import json
import random
import argparse

import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEE_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
           chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 99}


def hangs(board, min_gain=3):
    """True when the side to move has a winning capture, i.e. the side that just moved left
    something hanging at static-exchange gain >= min_gain (the event find_blunder_cases detects).

    The victim belongs to the side not to move; the capturers are the side to move's legal
    moves. gain = victim - (cheapest attacker if defended else 0).
    """
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p is None or p.color == board.turn or p.piece_type == chess.KING:
            continue
        caps = [m for m in board.legal_moves
                if m.to_square == sq and board.is_capture(m)]
        if not caps:
            continue
        defended = bool(board.attackers(p.color, sq))
        cheapest = min(SEE_VAL[board.piece_at(m.from_square).piece_type]
                       for m in caps)
        if SEE_VAL[p.piece_type] - (cheapest if defended else 0) >= min_gain:
            return True
    return False


def rate(boards, label):
    n = len(boards)
    if n == 0:
        print(f"  {label:<44} no positions")
        return 0.0
    h = sum(1 for b in boards if hangs(b))
    pct = 100.0 * h / n
    print(f"  {label:<44} {h:6d} / {n:6d}  = {pct:5.2f}%")
    return pct


def from_selfplay(d, sample, rng):
    """Positions actually reached in MARS-vs-MARS games."""
    path = os.path.join(d, "games.jsonl")
    boards = []
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            b = chess.Board(rec["start_fen"])
            for u in rec["moves"]:
                try:
                    mv = chess.Move.from_uci(u)
                except Exception:
                    break
                if not b.is_legal(mv):
                    break
                b.push(mv)
                boards.append(b.copy(stack=False))
    rng.shuffle(boards)
    return boards[:sample]


def deviated(boards, rng, sample):
    """The same positions with one random legal move injected, as the training augmentation
    does to make off-policy states."""
    out = []
    for b in boards[:sample]:
        legal = list(b.legal_moves)
        if not legal:
            continue
        c = b.copy(stack=False)
        c.push(rng.choice(legal))
        out.append(c)
    return out


def random_play(n_games, rng, max_plies=120):
    """Random legal play: no guard, no policy, no search."""
    boards = []
    for _ in range(n_games):
        b = chess.Board()
        for _ in range(max_plies):
            legal = list(b.legal_moves)
            if not legal or b.is_game_over(claim_draw=True):
                break
            b.push(rng.choice(legal))
            boards.append(b.copy(stack=False))
    return boards


def from_pv(d, sample, rng):
    """Stockfish principal-variation positions from the training corpus."""
    fens = json.load(open(os.path.join(d, "start_fens.json")))
    pvs = json.load(open(os.path.join(d, "pv_lines.json")))
    idx = list(range(min(len(fens), len(pvs))))
    rng.shuffle(idx)
    boards = []
    for i in idx:
        b = chess.Board(fens[i])
        for u in pvs[i][:8]:
            try:
                mv = chess.Move.from_uci(u)
            except Exception:
                break
            if not b.is_legal(mv):
                break
            b.push(mv)
            boards.append(b.copy(stack=False))
        if len(boards) >= sample:
            break
    return boards[:sample]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfplay", required=True)
    ap.add_argument("--base", default=None, help="dir with the Stockfish PV corpus")
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--random-games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print("HANGING-PIECE RATE BY CORPUS (static-exchange gain >= 3)")
    print("=" * 66)

    sp = from_selfplay(os.path.expanduser(args.selfplay), args.sample, rng)
    r_sp = rate(sp, "1. MARS self-play (the DAgger corpus)")

    rp = random_play(args.random_games, rng)
    r_rp = rate(rp, "2. random legal play (no guard)")

    dv = deviated(sp, rng, args.sample)
    r_dv = rate(dv, "3. MARS self-play + 1 injected random move")

    r_pv = None
    if args.base:
        pv = from_pv(os.path.expanduser(args.base), args.sample, rng)
        r_pv = rate(pv, "4. Stockfish principal variations")

    print("=" * 66)
    if r_sp > 0:
        print(f"  random play hangs {r_rp / max(r_sp, 1e-9):.1f}x more often "
              f"than MARS's own play")
        print(f"  injecting one random move raises the on-policy rate "
              f"{r_dv / max(r_sp, 1e-9):.1f}x")
    print("\n  The fidelity probe's 93 hang cases are 100% by construction; they "
          "are\n  manufactured precisely because this rate is what it is.")
    print("\n  Read: an on-policy corpus cannot supply the failure mode the guard\n"
          "  prevents. The correction data has to be constructed, not harvested.")


if __name__ == "__main__":
    main()

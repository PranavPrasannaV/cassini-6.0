"""Round-trip test: FEN -> map record -> reduce-style bucket -> pack -> loader decode.

Checks canonical pieces, castling/ep globals and every legal move's index against an
independent python-chess construction, on random positions from random games.
"""
import os, random, sys, tempfile
import numpy as np, torch, chess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data"))
from chessbench_map import board_key, move_code
from loader import pack, GroupedLoader, decode, gather
from model import NUM_MOVES

def canon_sq(sq, black): return sq ^ 56 if black else sq
def canon_index(mv, black):
    fr, to = canon_sq(mv.from_square, black), canon_sq(mv.to_square, black)
    if mv.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        ff, tf = fr & 7, to & 7
        return 4096 + ((ff * 3 + (tf - ff + 1)) * 3 + {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}[mv.promotion])
    return fr * 64 + to

random.seed(1)
boards_ = []
while len(boards_) < 400:
    b = chess.Board()
    for _ in range(random.randint(0, 120)):
        ms = list(b.legal_moves)
        if not ms or b.is_game_over(): break
        # bias toward promotions / ep / castling to exercise edge cases
        pri = [m for m in ms if m.promotion or b.is_en_passant(m) or b.is_castling(m)]
        b.push(random.choice(pri) if pri and random.random() < 0.5 else random.choice(ms))
    if list(b.legal_moves): boards_.append(b.copy(stack=False))
# hand-made positions with a legal en-passant capture, both colours, plus under-promotions
for fen in ["rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq f3 0 3",
            "8/8/8/8/1pP5/8/8/k6K b - c3 0 1", "8/P5k1/8/8/8/8/6Kp/8 w - - 0 1",
            "8/P5k1/8/8/8/8/6Kp/8 b - - 0 1", "r3k2r/1P6/8/8/8/8/6p1/R3K2R w KQkq - 0 1"]:
    boards_.append(chess.Board(fen))
d = tempfile.mkdtemp()
keys, counts, moves, wins, expect = [], [], [], [], []
for b in boards_:
    fen = b.fen(); ms = list(b.legal_moves)
    keys.append(np.frombuffer(board_key(fen), np.uint8)); counts.append(len(ms))
    ws = [random.random() for _ in ms]
    moves += [move_code(m.uci()) for m in ms]; wins += [int(round(w * 65535)) for w in ws]
    expect.append((b, ms, ws))
np.save(f"{d}/b000.boards.npy", np.stack(keys)); np.save(f"{d}/b000.counts.npy", np.array(counts, np.uint8))
np.save(f"{d}/b000.moves.npy", np.array(moves, np.uint16)); np.save(f"{d}/b000.win.npy", np.array(wins, np.uint16))
pack(d, [0], f"{d}/all")
L = GroupedLoader(f"{d}/all", len(boards_), "cpu", prefetch=1)
idx = np.arange(len(boards_))
pieces, glob, ep_sq, win, legal = decode(*[t for t in gather(L.arrs, idx)])
L.close()
sym = {chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 3, chess.ROOK: 4, chess.QUEEN: 5, chess.KING: 6}
bad = 0
for i, (b, ms, ws) in enumerate(expect):
    black = b.turn == chess.BLACK
    for sq in range(64):
        p = b.piece_at(sq)
        e = 0 if p is None else sym[p.piece_type] + (0 if p.color == b.turn else 6)
        if pieces[i, canon_sq(sq, black)].item() != e: bad += 1; break
    us, th = b.turn, not b.turn
    exp_c = [b.has_kingside_castling_rights(us), b.has_queenside_castling_rights(us),
             b.has_kingside_castling_rights(th), b.has_queenside_castling_rights(th)]
    if [bool(x) for x in glob[i, :4].tolist()] != exp_c: bad += 1
    # FENs (ours and ChessBench's) name an ep square only when an ep capture is legal.
    eps = b.ep_square if b.has_legal_en_passant() else None
    if (eps is not None) != (ep_sq[i].item() != 64): bad += 1
    if eps is not None and ep_sq[i].item() != canon_sq(eps, black): bad += 1
    got = set(torch.nonzero(legal[i]).flatten().tolist())
    exp = {canon_index(m, black) for m in ms}
    if got != exp or len(exp) != len(ms): bad += 1
    for m, w in zip(ms, ws):
        if abs(win[i, canon_index(m, black)].item() - w) > 1e-4: bad += 1; break
print(f"{len(boards_)} positions, {sum(counts)} moves, ep positions {sum(b.has_legal_en_passant() for b in boards_)}, "
      f"promo moves {sum(1 for b in boards_ for m in b.legal_moves if m.promotion)}: {'PASS' if bad == 0 else f'FAIL ({bad})'}")

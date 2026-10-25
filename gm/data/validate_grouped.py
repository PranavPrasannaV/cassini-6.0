"""Check grouped ChessBench positions against python-chess: for a random sample, the stored
move set must equal the legal move set, and win values must lie in [0, 1].

    python validate_grouped.py BUCKET_PREFIX [N]
"""
import sys
import numpy as np, chess

PIECES = "PNBRQKpnbrqk"

def fen_of(key):
    nib = [0] * 64
    for i in range(32):
        nib[2 * i], nib[2 * i + 1] = key[i] & 15, key[i] >> 4
    rows = []
    for r in range(7, -1, -1):
        row, e = "", 0
        for f in range(8):
            p = nib[r * 8 + f]
            if p == 0: e += 1
            else:
                if e: row += str(e); e = 0
                row += PIECES[p - 1]
        rows.append(row + (str(e) if e else ""))
    stm = "b" if key[32] & 1 else "w"
    c = key[32] >> 1
    cast = "".join(ch for bit, ch in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if c & bit) or "-"
    ep = "-" if key[33] == 0 else "abcdefgh"[key[33] - 1] + ("6" if stm == "w" else "3")
    return f"{'/'.join(rows)} {stm} {cast} {ep} {key[34]} 1"

def uci_of(code):
    fr, to, pr = code & 63, (code >> 6) & 63, code >> 12
    s = chess.square_name(fr) + chess.square_name(to)
    return s + ("", "n", "b", "r", "q")[pr]

if __name__ == "__main__":
    pre = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    boards = np.load(pre + ".boards.npy"); counts = np.load(pre + ".counts.npy")
    moves = np.load(pre + ".moves.npy"); win = np.load(pre + ".win.npy")
    off = np.r_[0, np.cumsum(counts.astype(np.int64))]
    rng = np.random.default_rng(0)
    bad = missing = extra = 0
    for i in rng.choice(len(boards), N, replace=False):
        b = chess.Board(fen_of(boards[i]))
        legal = {m.uci() for m in b.legal_moves}
        stored = {uci_of(int(c)) for c in moves[off[i]:off[i + 1]]}
        if legal != stored:
            bad += 1; missing += len(legal - stored); extra += len(stored - legal)
            if bad <= 3: print("MISMATCH", b.fen(), "missing", sorted(legal - stored)[:5], "extra", sorted(stored - legal)[:5])
    print(f"{pre}: {len(boards):,} positions, {len(moves):,} moves; sample {N}: mismatched {bad} "
          f"(missing {missing}, extra {extra}); win range {win.min()/65535:.3f}..{win.max()/65535:.3f}")

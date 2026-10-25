"""UCI engine: MambaGM with no search.

Plays the legal move with the highest head output, from the action-value (Q) head by
default or the policy head with --head policy. Positions are encoded through exactly the
training path (board key -> loader.decode), so play and training see identical inputs.

    python uci_gm.py --ckpt /mnt/ckpt/RUN/latest.pt [--head q|policy] [--device cuda]
"""
import argparse, os, sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
from model import MambaGM, GMConfig, NUM_MOVES, value_from_bins, amp_dtype  # noqa: E402
from loader import decode  # noqa: E402
from chessbench_map import board_key, move_code, castle_net_code  # noqa: E402


def load(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    # the fused Triton scan also serves inference (forward kernel only); the reference scan is far too slow on GPU
    cfg = GMConfig(**{**ck["cfg"], "use_triton_scan": device.type == "cuda",
                      "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(ck["model"])
    if os.environ.get("CM_FP32_HEADS") == "1":     # fp32 heads, opt-in
        m.fp32_heads = True
    return m.to(device).eval()


def _key_fen(b):
    """board_key's FEN of a Chess960 board: the castling field as KQkq, the four rights bits the network reads
    (an X-FEN names an inner castling rook by its file, which board_key would drop)."""
    f = b.fen().split(" ")
    f[2] = "".join(c for c, on in (("K", b.has_kingside_castling_rights(chess.WHITE)),
                                    ("Q", b.has_queenside_castling_rights(chess.WHITE)),
                                    ("k", b.has_kingside_castling_rights(chess.BLACK)),
                                    ("q", b.has_queenside_castling_rights(chess.BLACK))) if on) or "-"
    return " ".join(f)


@torch.no_grad()
def evaluate(model, boards, device):
    """Head outputs over each board's legal moves: list of (moves, policy, q, value)."""
    keys, rows, codes, legal_moves = [], [], [], []
    for i, b in enumerate(boards):
        ms = list(b.legal_moves)
        legal_moves.append(ms)
        if b.chess960:                              # see _key_fen / castle_net_code
            keys.append(np.frombuffer(board_key(_key_fen(b)), np.uint8))
            codes += [castle_net_code(m.from_square, m.to_square) if b.is_castling(m) else move_code(m.uci()) for m in ms]
        else:
            keys.append(np.frombuffer(board_key(b.fen()), np.uint8))
            codes += [move_code(m.uci()) for m in ms]
        rows += [i] * len(ms)
    rows_t = torch.from_numpy(np.asarray(rows, dtype=np.int64)).to(device)
    codes_t = torch.from_numpy(np.asarray(codes, dtype=np.int32)).to(device)
    keys_t = torch.from_numpy(np.stack(keys)).to(device)
    pieces, glob, ep_sq, _, _ = decode(keys_t, rows_t, codes_t, torch.zeros_like(codes_t))
    with torch.autocast(device.type, dtype=amp_dtype(), enabled=device.type == "cuda"):
        pl, ql, vl = model(pieces, glob, ep_sq)
    from loader import move_index
    black = glob[:, 14].bool()
    idx = move_index(codes_t.long(), black[rows_t])
    # gather every board's legal-move entries on the device and copy back once; a .cpu() per board
    # dominated search time
    pol = pl[rows_t, idx].float().cpu().numpy()
    q = torch.sigmoid(ql[rows_t, idx].float()).cpu().numpy()
    v = value_from_bins(vl).cpu().numpy()
    out, off = [], 0
    for i, ms in enumerate(legal_moves):
        n = len(ms)
        out.append((ms, torch.from_numpy(pol[off:off + n]), torch.from_numpy(q[off:off + n]),
                    float(v[i])))
        off += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--head", default="q", choices=["q", "policy"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    model = load(a.ckpt, device)
    board = chess.Board()
    for line in sys.stdin:
        cmd = line.strip().split()
        if not cmd:
            continue
        if cmd[0] == "uci":
            print("id name MambaGM-nosearch"); print("id author anonymous"); print("uciok", flush=True)
        elif cmd[0] == "isready":
            print("readyok", flush=True)
        elif cmd[0] == "ucinewgame":
            board = chess.Board()
        elif cmd[0] == "position":
            if cmd[1] == "startpos":
                board = chess.Board(); rest = cmd[2:]
            else:
                fen_end = cmd.index("moves") if "moves" in cmd else len(cmd)
                board = chess.Board(" ".join(cmd[2:fen_end])); rest = cmd[fen_end:]
            if rest and rest[0] == "moves":
                for mv in rest[1:]:
                    board.push_uci(mv)
        elif cmd[0] == "go":
            ms, pol, q, v = evaluate(model, [board], device)[0]
            score = q if a.head == "q" else pol
            best = ms[int(score.argmax())]
            cp = int(round(400 * np.log10(max(1e-4, v) / max(1e-4, 1 - v))))
            print(f"info depth 1 score cp {cp}", flush=True)
            print(f"bestmove {best.uci()}", flush=True)
        elif cmd[0] == "quit":
            break


if __name__ == "__main__":
    main()

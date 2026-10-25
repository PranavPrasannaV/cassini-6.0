"""Replay the games Mamba lost in a match PGN, score every position with the Eval net on CPU, and print each
game's largest per-move value drops from Mamba's side.

Usage:
    python3 -u blunder_census.py --pgn final16.pgn [--top 3]
"""
import os, sys, argparse
import numpy as np
import chess, chess.pgn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoding import encoder
from self_play import load_model
import torch


@torch.no_grad()
def eval_boards(model, boards, sub=32):
    encs = [encoder.encode_board(b.copy(stack=False)) for b in boards]
    L = max(len(e) for e in encs)
    x = np.zeros((len(encs), L), dtype=np.int64)
    for i, e in enumerate(encs):
        x[i, :len(e)] = e
    x = torch.from_numpy(x)
    out = []
    for s in range(0, len(encs), sub):
        wdl = model(x[s:s + sub], return_dict=True)["wdl"].numpy()
        out.extend(float(w[0] - w[2]) for w in wdl)   # side-to-move W-L
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", default="final16.pgn")
    ap.add_argument("--eval", default="chess_mamba.pt")
    ap.add_argument("--eval-config", default="chess_mamba_config.json")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    model, _ = load_model(args.eval, config_path=args.eval_config, device="cpu")
    model.eval()

    with open(args.pgn) as f:
        gi = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            gi += 1
            mamba_white = game.headers.get("White") == "Mamba"
            res = game.headers.get("Result")
            lost = (res == "0-1" and mamba_white) or (res == "1-0" and not mamba_white)
            if not lost:
                continue
            board = game.board()
            boards, sans, movers = [board.copy()], [], []
            for mv in game.mainline_moves():
                sans.append(board.san(mv))
                movers.append(board.turn)
                board.push(mv)
                boards.append(board.copy())
            vals = eval_boards(model, boards)      # STM view at each node
            mamba = chess.WHITE if mamba_white else chess.BLACK
            drops = []
            for i, mover in enumerate(movers):
                if mover != mamba:
                    continue
                # Mamba's view before its move vs after (opponent to move -> negate)
                before, after = vals[i], -vals[i + 1]
                drops.append((before - after, i, before, after))
            drops.sort(reverse=True)
            side = "White" if mamba_white else "Black"
            print(f"\n=== game {gi} | Mamba={side} | LOST | {len(sans)} plies ===")
            for d, i, b_, a_ in drops[:args.top]:
                mvno = i // 2 + 1
                dots = "." if movers[i] == chess.WHITE else "..."
                print(f"  drop {d:+.3f} at move {mvno}{dots}{sans[i]:8s} "
                      f"(eval {b_:+.2f} -> {a_:+.2f})  context: "
                      f"{' '.join(sans[max(0, i - 2): i + 3])}")
    print("\n[census done]")


if __name__ == "__main__":
    main()

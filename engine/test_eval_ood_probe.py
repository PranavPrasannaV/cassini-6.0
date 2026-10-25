"""Print the eval Mamba's WDL on trivially won bare-king endgames (KRB vs K etc.).

The conversion logic is gated on v0 = W - L (> 0.15, > 0.5); these positions are
out of distribution, so check that the eval actually clears those thresholds."""
import sys
import os
import os as _os
_ENGINE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, _ENGINE)
import torch, chess
torch.set_grad_enabled(False)
from self_play import load_model
from encoding import encoder

D = _os.path.join(_ENGINE, "..", "trained_a100")
m, _ = load_model(os.path.join(D, "chess_mamba.pt"),
                  config_path=os.path.join(D, "chess_mamba_config.json"), device="cpu")
m.eval()

cases = [
    ("KRB vs K (game-1 farce, W to move, trivially won)",
     "5k2/8/5B2/2K5/8/8/5R2/8 w - - 2 69"),
    ("KBN+P vs K (game-2 farce, B to move, trivially won)",
     "4n3/8/1k6/8/4p3/2b5/8/7K b - - 0 71"),
    ("KQ vs K (W to move)", "6k1/8/8/5Q2/8/8/6K1/8 w - - 0 1"),
    ("K2R vs K (W to move)", "6k1/8/8/8/8/8/1R4K1/1R6 w - - 0 1"),
    ("startpos (sanity, ~0)", chess.STARTING_FEN),
    ("Q-up middlegame (sanity, clearly +)",
     "r1b1kbnr/pppp1ppp/2n5/8/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 4"),
]
print(f"{'position':52s} {'W':>6} {'D':>6} {'L':>6} {'v0=W-L':>8}")
for name, fen in cases:
    b = chess.Board(fen)
    x = torch.tensor([encoder.encode_board(b)], dtype=torch.long)
    wdl = m(x, return_dict=True)["wdl"][0].numpy()
    print(f"{name:52s} {wdl[0]:6.3f} {wdl[1]:6.3f} {wdl[2]:6.3f} {wdl[0]-wdl[2]:+8.3f}")
print("\ngates: winning>0.15 (draw-prune, rep2 dock) | conversion>0.5 (mat term, injection)")

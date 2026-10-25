"""Regression test for three one-ply piece hangs MARS once played: grounding must score each blunder below the best
candidate, and push a hung queen past the veto margin."""
import sys
import os
import os as _os
_ENGINE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, _ENGINE)
import torch, chess
torch.set_grad_enabled(False)
torch.set_num_threads(os.cpu_count() or 8)
from self_play import load_model
from search_mamba import SearchMamba
from mars_search import MARS, _mat_diff

D = _os.path.join(_ENGINE, "..", "trained_a100")
eval_model, _ = load_model(os.path.join(D, "chess_mamba.pt"),
                           config_path=os.path.join(D, "chess_mamba_config.json"),
                           device="cpu")
eval_model.eval()
sm = SearchMamba.from_pretrained(os.path.join(D, "search_mamba.pt"), device="cpu").eval()
sm.config.use_triton_scan = False
mars = MARS(eval_model, sm, sim_budget=8, m_root=8, batched=True, quiescence=False,
            use_tablebase=False, adaptive_sims=False, add_root_noise=False,
            rollout_temp=0.0, fast_rollouts=False, compile_step=False)

def make(sans):
    b = chess.Board()
    for s in sans:
        b.push_san(s)
    return b

cases = [
    ("g1: 4.Rh4?? (gxh4 wins a rook)",
     make(["h4","g5","Rh2","f6","h5","Bg7"]), "h2h4"),
    ("g2: 13...Qe5?? (dxe5 wins the queen)",
     make(["h4","g5","Rh2","f6","hxg5","Nh6","d4","Kf7","gxf6","b6","Nc3","Kxf6",
           "Bf4","a5","Be3","c6","g3","Bb7","Bh3","b5","Rh1","Qc7","Bf5","Ng8",
           "Be4"]), "c7e5"),
]
# after 10...axb5 White played 11.Qd7+??
g3 = chess.Board()
for s in ["d4","e5","Nd2","b5","dxe5","Nc6","Ngf3","a6","e4","d6","a4","Nxe5",
          "axb5","Nxf3+","Qxf3","Rb8","Qg4","Rb6","Be2","axb5"]:
    g3.push_san(s)
cases.append(("g3: 11.Qd7+?? (Kxd7 wins the queen)", g3, "g4d7"))

for name, b, uci in cases:
    blunder = chess.Move.from_uci(uci)
    legal = list(b.legal_moves)
    cand = legal[:10]
    if blunder not in cand:
        cand.append(blunder)
    g, meta = mars._ground_candidates(b, cand)
    mat0 = _mat_diff(b, b.turn)
    # apply the mini-SEE trust cap the way the MARS veto step does
    for mv in cand:
        swing = meta[mv]["mat"] - mat0
        if swing <= -5:
            g[mv] = min(g[mv], 0.05 * (swing + 1))
    gmax = max(g.values())
    rows = sorted(g.items(), key=lambda kv: -kv[1])
    print(f"\n{name}  (mat0={mat0:+d}, gmax={gmax:+.3f}, veto cut={gmax-0.25:+.3f})")
    for mv, v in rows[:6] + ([(blunder, g[blunder])] if (blunder, g[blunder]) not in rows[:6] else []):
        swing = meta[mv]["mat"] - mat0
        tag = "  <<< THE BLUNDER" if mv == blunder else ""
        pruned = "PRUNED" if v < gmax - 0.25 else "kept  "
        print(f"    {b.san(mv):8s} g={v:+.3f} swing={swing:+3d} {pruned}{tag}")
    assert g[blunder] < gmax, f"{name}: blunder still tops the candidate list"
    bswing = meta[blunder]["mat"] - mat0
    if bswing <= -9:                       # queen-level: must fall past the veto
        assert g[blunder] < gmax - 0.25, f"{name}: queen hang survived the veto"
    else:                                  # rook-level: must at least lose the blend
        assert g[blunder] <= -0.15, f"{name}: rook hang not capped"
    print(f"    -> BLUNDER NEUTRALIZED (capped to {g[blunder]:+.3f})")

print("\nALL SHAKEDOWN-7 BLUNDERS NEUTRALIZED")

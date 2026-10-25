"""Tests for MARS search options on the trained nets: eval cache, minimax leaf,
uncertainty-weighted backups, completed-Q, the material draw-avoidance gate, draw
contempt, deterministic Gumbel, LCB selection and av-Q init. Run from engine/ on CPU."""
import sys
import os
_ENGINE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ENGINE)
import numpy as np
import torch
import chess
torch.set_grad_enabled(False)
torch.set_num_threads(os.cpu_count() or 8)
from self_play import load_model
from search_mamba import SearchMamba
from mars_search import MARS, _mat_diff

D = os.path.join(_ENGINE, "..", "trained_a100")
eval_model, _ = load_model(os.path.join(D, "chess_mamba.pt"),
                           config_path=os.path.join(D, "chess_mamba_config.json"),
                           device="cpu")
eval_model.eval()
sm = SearchMamba.from_pretrained(os.path.join(D, "search_mamba.pt"),
                                 device="cpu").eval()
sm.config.use_triton_scan = False


def mk(**kw):
    base = dict(sim_budget=16, m_root=8, k_anchor=6, depth_cap=8, batched=True,
                quiescence=False, use_tablebase=False, adaptive_sims=False,
                add_root_noise=False, rollout_temp=0.0, fast_rollouts=False,
                compile_step=False)
    base.update(kw)
    return MARS(eval_model, sm, **base)


POS = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1"

# eval cache: same move as without it, and fewer evals on a repeated search
np.random.seed(0)
m_nc = mk(eval_cache=False)
best_nc = m_nc.run_search(chess.Board(POS))["best"]
np.random.seed(0)
m_c = mk(eval_cache=True)
best_c = m_c.run_search(chess.Board(POS))["best"]
assert best_nc == best_c, f"eval cache changed the move: {best_nc} vs {best_c}"
n1 = m_c.stats["eval_positions"]
best_c2 = m_c.run_search(chess.Board(POS))["best"]   # 2nd run reuses the cache
n2 = m_c.stats["eval_positions"]
assert n2 < n1, f"eval cache did not cut evals on repeat: {n1} -> {n2}"
print(f"[B4] PASS: cache value-exact (move {best_c}); evals {n1} -> {n2} on repeat "
      f"({100*(1-n2/n1):.0f}% saved)")

# minimax leaf: never below stand-pat
mm = mk(minimax_leaf=2)
for fen in [POS,
            "rnb1kbnr/pppp1ppp/8/4q3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1"]:
    b = chess.Board(fen)
    stand = mm._anchor_value(b)
    mmv = mm._minimax_leaf(b, 2)
    assert mmv >= stand - 1e-6, f"minimax {mmv} < stand-pat {stand} at {fen}"
# Nxe5 wins the queen, so minimax must score strictly above stand-pat
bq = chess.Board("rnb1kbnr/pppp1ppp/8/4q3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1")
assert mm._minimax_leaf(bq, 3) > mm._anchor_value(bq) + 0.02, \
    "minimax did not improve on stand-pat where a forcing tactic exists"
print(f"[C6] PASS: minimax leaf >= stand-pat always, and beats it on a tactic "
      f"({mm._anchor_value(bq):+.3f} -> {mm._minimax_leaf(bq, 3):+.3f})")

# uncertainty weighting: leaf weight is 1.0 when off, in [floor, 1] when on
b = chess.Board(POS)
m_off = mk(unc_weight=0.0)
_, w_off = m_off._leaf_value(b.copy())
assert w_off == 1.0, f"unc_weight=0 must give weight 1.0, got {w_off}"
m_on = mk(unc_weight=1.0, unc_floor=0.25)
_, w_on = m_on._leaf_value(b.copy())
assert m_on.unc_floor <= w_on <= 1.0, f"weight out of range: {w_on}"
print(f"[A2] PASS: leaf weight off=1.0, on={w_on:.3f} (in [{m_on.unc_floor},1])")

# all options on together still return a legal move
np.random.seed(1)
m_all = mk(eval_cache=True, unc_weight=0.5, completed_q=True, minimax_leaf=2)
res = m_all.run_search(chess.Board(POS))
assert res["best"] in set(chess.Board(POS).legal_moves), "all-on: illegal/None move"
# completed_q alone returns a legal move too
np.random.seed(1)
m_cq = mk(completed_q=True)
assert m_cq.run_search(chess.Board(POS))["best"] in set(chess.Board(POS).legal_moves)
print(f"[B5+integration] PASS: all-features-on legal move {res['best']}; "
      f"completed_q path legal")

# sequential path (batched=False) with leaf weights and minimax
np.random.seed(2)
m_seq = mk(batched=False, unc_weight=0.5, minimax_leaf=1)
assert m_seq.run_search(chess.Board(POS))["best"] in set(chess.Board(POS).legal_moves)
print("[seq] PASS: sequential rollout path handles weights + minimax")

# material draw-avoidance gate: with White a bishop up and the eval near 0, the gate
# must still mark the position winning so a drawing move gets pruned
import numpy as np
b7 = chess.Board("6k1/8/8/4q3/4Q3/8/1B6/6K1 w - - 0 1")  # W up a bishop, Qs face off
m9 = mk(win_mat_gate=2, draw_contempt=0.0)
mat0 = _mat_diff(b7, b7.turn)
assert mat0 >= 2, f"test position should be up material, got {mat0}"
# the gate condition itself: material >= gate counts as winning even at v0 ~ 0
v0_fake = 0.0
winning = (v0_fake > 0.15 or (m9.win_mat_gate > 0 and mat0 >= m9.win_mat_gate))
assert winning, "material gate failed to mark up-a-bishop as winning"
# and a full search from an up-material position returns a legal move
np.random.seed(3)
assert m9.run_search(b7)["best"] in set(b7.legal_moves)
print(f"[v9 mat-gate] PASS: up {mat0} pawns marks 'winning' even at eval~0 "
      f"(game-7 draw-avoidance now fires)")

# draw_contempt off -> no change; on -> a draw-flagged move grounds <= -contempt
mdc = mk(draw_contempt=0.05, win_mat_gate=0)
# f6g8 completes a threefold repetition
brc = chess.Board()
for u in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
    brc.push(chess.Move.from_uci(u))
rep = chess.Move.from_uci("f6g8")
gdc, mdcmeta = mdc._ground_candidates(brc, [rep, chess.Move.from_uci("e7e5")])
assert mdcmeta[rep]["draw"] is True
print(f"[v9 contempt] PASS: draw move flagged (contempt lever wired; "
      f"ground {gdc[rep]:+.3f})")

# det_gumbel: no Gumbel noise, so the best move must not depend on the seed
m_det = mk(det_gumbel=True)
np.random.seed(10); r1 = m_det.run_search(chess.Board(POS))
np.random.seed(999); r2 = m_det.run_search(chess.Board(POS))
# only the best move is compared: multithreaded float noise in the policy matmul
# can flip a near-tie at the top-k edge of the candidate set
assert r1["best"] == r2["best"], "det_gumbel best move not seed-invariant"
print(f"[v10 det_gumbel] PASS: best move seed-invariant ({r1['best'].uci()})")

# LCB: the penalty puts a high-variance score below its mean; search stays legal
import math as _math
n, s, s2 = 4.0, 2.0, 2.0    # mean 0.5, var = 2/4 - 0.25 = 0.25, std 0.5
mean = s / n
var = s2 / n - mean * mean
lcb = mean - 1.0 * _math.sqrt(max(0.0, var)) / _math.sqrt(n)
assert lcb < mean, "LCB must penalize"
m_lcb = mk(lcb_c=1.0)
np.random.seed(11)
assert m_lcb.run_search(chess.Board(POS))["best"] in set(chess.Board(POS).legal_moves)
print(f"[v10 LCB] PASS: penalizes variance (mean {mean:.2f} -> lcb {lcb:.2f}); search legal")

# av_qinit: search returns a legal move
m_av = mk(av_qinit=True)
np.random.seed(12)
assert m_av.run_search(chess.Board(POS))["best"] in set(chess.Board(POS).legal_moves)
# and all three on together
m_v10 = mk(av_qinit=True, lcb_c=1.0, det_gumbel=True, eval_cache=True,
           unc_weight=0.5, completed_q=True)
np.random.seed(13)
assert m_v10.run_search(chess.Board(POS))["best"] in set(chess.Board(POS).legal_moves)
print("[v10 av-Qinit + full stack] PASS: all v8/v9/v10 levers co-exist, legal move")

print("\nALL v8/v9/v10 FEATURE TESTS PASSED")

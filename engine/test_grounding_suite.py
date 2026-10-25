"""Root-grounding regression test on two blunders MARS played in test games.

Game 5: after 1.c3 e5 2.d3 d6 3.a4 d5, MARS (White) played 4.Bg5?? Qxg5.
Game 4: after 1.d4 e5 2.Nd2 b5 3.dxe5 Bb7 4.Ngf3 Be7 5.e4 g5 6.Bxb5 g4
        7.Nd4 Na6 8.Qxg4 Bb4 9.Nf5 Bf8 10.Qh4, MARS (Black) played f6?? Qh5#.

Checks: (1) _ground_candidates assigns those moves catastrophic values;
(2) a full run_search with root_ground=0.5 does not pick them.
"""
import sys
import os
import time
import os as _os
_ENGINE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, _ENGINE)
import torch, chess
torch.set_grad_enabled(False)
torch.set_num_threads(os.cpu_count() or 8)

from self_play import load_model
from search_mamba import SearchMamba
from mars_search import MARS

D = _os.path.join(_ENGINE, "..", "trained_a100")
eval_model, _ = load_model(os.path.join(D, "chess_mamba.pt"),
                           config_path=os.path.join(D, "chess_mamba_config.json"),
                           device="cpu")
eval_model.eval()
sm = SearchMamba.from_pretrained(os.path.join(D, "search_mamba.pt"), device="cpu").eval()
sm.config.use_triton_scan = False

mars = MARS(eval_model, sm, sim_budget=16, m_root=8, k_anchor=8, depth_cap=6,
            batched=True, quiescence=False, use_tablebase=False,
            adaptive_sims=False, add_root_noise=False, rollout_temp=0.0,
            fast_rollouts=False, compile_step=False, root_ground=0.5)

def make(sans):
    b = chess.Board()
    for s in sans:
        b.push_san(s)
    return b

cases = [
    ("game5 Bg5??", make(["c3","e5","d3","d6","a4","d5"]), "g5", "c1"),  # Bg5 = c1->g5
    ("game4 f6??",  make(["d4","e5","Nd2","b5","dxe5","Bb7","Ngf3","Be7","e4","g5",
                          "Bxb5","g4","Nd4","Na6","Qxg4","Bb4","Nf5","Bf8","Qh4"]),
                    None, None),
]

# test 1: grounding values directly
b5 = cases[0][1]
bg5 = chess.Move.from_uci("c1g5")
legal = list(b5.legal_moves)
t0 = time.time()
g, meta5 = mars._ground_candidates(b5, legal[:6] + [bg5])
print(f"[game5] ground values ({time.time()-t0:.1f}s):")
for mv, v in sorted(g.items(), key=lambda kv: -kv[1]):
    tag = "  <-- the shakedown blunder" if mv == bg5 else ""
    print(f"    {b5.san(mv):8s} {v:+.3f}{tag}")
assert g[bg5] < -0.5, f"Bg5 ground should be catastrophic, got {g[bg5]:+.3f}"
assert g[bg5] < max(v for m, v in g.items() if m != bg5) - 0.3, "Bg5 not separated"
print("  PASS: Bg5 grounded as losing\n")

b4 = cases[1][1]
f6 = chess.Move.from_uci("f7f6")
g2, meta4 = mars._ground_candidates(b4, [f6, chess.Move.from_uci("g8h6"),
                                  chess.Move.from_uci("d7d5")])
print("[game4] ground values:")
for mv, v in sorted(g2.items(), key=lambda kv: -kv[1]):
    tag = "  <-- allowed Qh5#" if mv == f6 else ""
    print(f"    {b4.san(mv):8s} {v:+.3f}{tag}")
assert g2[f6] == -1.0, f"f6 allows mate-in-1, ground must be exactly -1, got {g2[f6]}"
print("  PASS: mate-in-one detected exactly\n")

# test 2: the full search avoids the blunder
t0 = time.time()
res = mars.run_search(b5)
print(f"[game5] run_search best = {b5.san(res['best'])} ({time.time()-t0:.1f}s), "
      f"ground of best = {res['ground'].get(res['best'], float('nan')):+.3f}")
assert res["best"] != bg5, "search STILL plays Bg5??"
print("  PASS: search avoids Bg5")

# test 3: hard veto prunes the blunder from the candidate set
legal5 = list(b5.legal_moves)
cand5 = legal5[:6] + ([bg5] if bg5 not in legal5[:6] else [])
gv, _mv = mars._ground_candidates(b5, cand5)
gmax = max(gv.values())
keep = [m for m in cand5 if gv[m] >= gmax - mars.root_ground_veto
        and not (gv[m] <= -0.999 and gmax > -0.999)]
assert bg5 not in keep, "veto failed to prune Bg5"
assert len(keep) >= 1
print(f"[veto] Bg5 pruned pre-rollout ({len(cand5)} -> {len(keep)} candidates)")

# game4: mate-allowers pruned unconditionally (gap to best may be < margin)
gmax2 = max(g2.values())
keep2 = [m for m in g2 if g2[m] >= gmax2 - mars.root_ground_veto
         and not (g2[m] <= -0.999 and gmax2 > -0.999)]
assert f6 not in keep2, "mate-in-one allower survived the veto"
print(f"[veto] f6 (allows Qh5#) pruned; kept {[b4.san(m) for m in keep2]}")

# test 4: repetition awareness
br = chess.Board()
for u in ["g1f3","g8f6","f3g1","f6g8","g1f3","g8f6","f3g1"]:
    br.push(chess.Move.from_uci(u))
# black to move; Ng8 completes a threefold (startpos a 3rd time)
rep = chess.Move.from_uci("f6g8")
gr, metar = mars._ground_candidates(br, [rep, chess.Move.from_uci("e7e5"),
                                         chess.Move.from_uci("d7d5")])
print("[repetition] ground values:", {br.san(m): round(v, 3) for m, v in gr.items()})
assert abs(gr[rep]) < 1e-9, f"repetition candidate must ground exactly 0.0, got {gr[rep]}"
assert metar[rep]["draw"] is True, "threefold candidate not flagged as draw"
assert not metar[chess.Move.from_uci("e7e5")]["draw"]
print("  PASS: threefold-completing move grounds at 0.0 AND is flagged draw")

# test 5: twofold shuffle detector
br2 = chess.Board()
for u in ["g1f3", "g8f6", "f3g1", "f6g8"]:
    br2.push(chess.Move.from_uci(u))
# White Nf3 now revisits a position seen once; e4 is fresh
gs, metas = mars._ground_candidates(br2, [chess.Move.from_uci("g1f3"),
                                          chess.Move.from_uci("e2e4")])
assert metas[chess.Move.from_uci("g1f3")]["rep2"] is True
assert metas[chess.Move.from_uci("e2e4")]["rep2"] is False
print("[shuffle] PASS: revisiting candidate flagged rep2, fresh move not")

# test 6: 50-move decay gives quiet moves less value than resets
# K+R+P vs K at halfmove clock 60; the eval is stubbed so ground differences come
# only from the decay
bd = chess.Board("8/8/8/4k3/8/1P6/4K3/6R1 w - - 60 80")
_orig_bv = mars._batch_values
mars._batch_values = lambda encs, sub=128: [-0.4] * len(encs)  # +0.4 for mover
try:
    gd, metad = mars._ground_candidates(bd, [chess.Move.from_uci("b3b4"),
                                             chess.Move.from_uci("g1g2")])
finally:
    mars._batch_values = _orig_bv
push, quiet = gd[chess.Move.from_uci("b3b4")], gd[chess.Move.from_uci("g1g2")]
print(f"[50-move decay] pawn push {push:+.3f} vs quiet rook move {quiet:+.3f}")
assert abs(push - 0.4) < 1e-6, f"clock-resetting move must keep full value, got {push}"
assert abs(quiet - 0.4 * (1 - 61 / 100.0)) < 1e-6, f"quiet move must decay, got {quiet}"
assert push > 2 * quiet
print("  PASS: irreversible progress outscores shuffling at high clock")

# test 7: material-swing meta catches donations the saturated eval misses
# White Kg2/Qf5 vs Kg8. Qf7+?? lets Kxf7 (queen gone); Qb1 is safe.
bq = chess.Board("6k1/8/8/5Q2/8/8/6K1/8 w - - 0 1")
mars._batch_values = lambda encs, sub=128: [-0.2] * len(encs)   # saturated stub
try:
    gq, metaq = mars._ground_candidates(bq, [chess.Move.from_uci("f5f7"),
                                             chess.Move.from_uci("f5b1")])
finally:
    mars._batch_values = _orig_bv
assert metaq[chess.Move.from_uci("f5f7")]["mat"] == 0, \
    f'worst-case mat after Qf7+ must be 0 (Kxf7), got {metaq[chess.Move.from_uci("f5f7")]["mat"]}'
assert metaq[chess.Move.from_uci("f5b1")]["mat"] == 9
print("[mat-swing] PASS: Qf7+?? worst-case mat 0 vs safe move 9 "
      "(donation visible even with saturated eval)")

# promotion discrimination: a8=Q mat 9 vs a8=B mat 3
bp = chess.Board("8/P5k1/8/8/8/8/6K1/8 w - - 0 1")
mars._batch_values = lambda encs, sub=128: [-0.2] * len(encs)
try:
    gp, metap = mars._ground_candidates(bp, [chess.Move.from_uci("a7a8q"),
                                             chess.Move.from_uci("a7a8b")])
finally:
    mars._batch_values = _orig_bv
assert metap[chess.Move.from_uci("a7a8q")]["mat"] == 9
assert metap[chess.Move.from_uci("a7a8b")]["mat"] == 3
print("[mat-swing] PASS: =Q (mat 9) discriminated from =B underpromotion (mat 3)")

# test 8: bare-king regime detection + rules grounding (eval-free)
from mars_search import _bare_regime
assert _bare_regime(chess.Board("6k1/8/8/5Q2/8/8/6K1/8 w - - 0 1")) is True   # KQvK
assert _bare_regime(chess.Board("4n3/8/1k6/8/4p3/2b5/8/7K b - - 0 71")) is True  # KBN+P
assert _bare_regime(chess.Board()) is False                                   # startpos
assert _bare_regime(chess.Board(
    "r1b1kbnr/pppp1ppp/2n5/8/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 4")) is False
print("[bare-regime] PASS: detection (KQvK yes, KBN+P yes, normal positions no)")

def _no_eval(encs, sub=128):
    raise AssertionError("rules_value grounding must NOT call the eval")
mars._batch_values = _no_eval
try:
    gr6, meta6 = mars._ground_candidates(bq, [chess.Move.from_uci("f5f7"),
                                              chess.Move.from_uci("f5b1")],
                                         rules_value=True)
finally:
    mars._batch_values = _orig_bv
qf7, qb1 = gr6[chess.Move.from_uci("f5f7")], gr6[chess.Move.from_uci("f5b1")]
print(f"[rules-ground] KQvK: Qf7?? {qf7:+.3f} vs safe Qb1 {qb1:+.3f} (no eval used)")
assert qb1 > 0.4, f"safe move must ground clearly winning by RULES, got {qb1}"
assert qb1 - qf7 > mars.root_ground_veto, "donation must fall past the veto margin"

# B+N+P vs bare K at halfmove 30: the pawn push must dominate
b6r = chess.Board("4n3/8/1k6/8/4p3/2b5/8/7K b - - 30 71")
mars._batch_values = _no_eval
try:
    g6r, m6r = mars._ground_candidates(b6r, [chess.Move.from_uci("e4e3"),
                                             chess.Move.from_uci("e8g7")],
                                       rules_value=True)
finally:
    mars._batch_values = _orig_bv
push6, kn6 = g6r[chess.Move.from_uci("e4e3")], g6r[chess.Move.from_uci("e8g7")]
print(f"[rules-ground] KBN+P: e3 push {push6:+.3f} vs Ng7 shuffle {kn6:+.3f}")
assert push6 > kn6 + 0.1, "clock-resetting push must outscore the shuffle"
print("  PASS: bare-regime grounding is rules-based, donation-proof, progress-forcing")

# root_ground=0 path still works (no ground key errors)
mars0 = MARS(eval_model, sm, sim_budget=8, m_root=4, k_anchor=8, depth_cap=4,
             batched=True, quiescence=False, use_tablebase=False,
             adaptive_sims=False, add_root_noise=False, rollout_temp=0.0,
             fast_rollouts=False, compile_step=False, root_ground=0.0)
res0 = mars0.run_search(b5)
assert res0["ground"] is None and res0["best"] is not None
print("  PASS: root_ground=0 path intact")
print("\nALL GROUNDING TESTS PASSED")

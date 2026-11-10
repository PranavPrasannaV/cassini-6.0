"""PUCT with the same engineering as MARS-T.

PuctGM (puct_gm.py) walks a Python tree and evaluates leaves eagerly, 32 at a time; MARS-T
walks the Rust tree (gmcore.Tree) and expands 64 leaves per CUDA-graph replay. PuctRS is
MarsTreeRS with every node evaluated by MambaGM, through a CUDA-graphed evaluator
(eval_graph.py), on the same tree code, batch, cpuct, virtual loss, leaf rule, mate-in-one
and tablebase handling, so the world model is the only difference between it and MARS-T.

(Every node is an anchor: the Rust tree treats a node whose parent has no state slot as an
anchor, and PuctRS never allocates one.)

    python puct_rs.py --ckpt CKPT [--sims 4000 --batch 64 --timed]        # UCI engine
"""
import argparse, itertools, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402
from mars_gm import MarsGM, uci_loop  # noqa: E402
from mars_tree import MarsTreeRS  # noqa: E402
from eval_graph import GraphedEvaluator  # noqa: E402
import mars_tree  # noqa: E402


class _NoPool:
    """Stands in for the world-model state pool: never hands out a slot."""
    scratch, n = -1, 0

    def reset(self):
        pass

    def alloc(self, k):
        return None

    def alloc_range(self, k):
        return None


class PuctRS(MarsTreeRS):
    # reuse: keep the subtree of the moves played since the previous search (MarsTreeRS._reused_tree /
    # gmcore Tree.reroot). Every node is an evaluator node, so nothing is re-evaluated and no pool is
    # compacted (no slots); the kept visits count on top of this move's own budget.
    # smart (off = 0): stop a timed search once its move is decided (MarsTreeRS._decided).
    def __init__(self, model, device, sims=4000, batch=64, cpuct=1.8, vloss=1.0, syzygy=None,
                 graphs=True, leaf="q", reuse=False, smart=0.0, compile="", compile_buckets=(), lcb=0.0,
                 ptemp=1.0, tb_tree=0, nncache=0, ext=0.0, ext_mult=2.0, bt4="", q0="head", fpu=0.33,
                 nodes_total=False, rep=0, keep_special=False, topk=8, cpuct_base=38739.0, cpuct_factor=0.0,
                 collide=0, bestq=0.0, ext_dis=0.0, ext_share=0.25, ext_drop=0.0, contempt=0.0, vmean=False,
                 fpu_lc0=-1.0, popp=1.0, pmix_opp=0.0, pq_opp=0.0, pq_temp=0.1, ext_worse=0.0,
                 ens2=None, ens_pol="mean", defend=0.0, def_off=-1.0, def_contempt=None, def_popp=1.0, def_mult=0.0,
                 opp_net=None, opp_w=1.0, convert=0.0, conv_off=-1.0, conv_contempt=0.15, conv_popp=1.0,
                 conv_kappa=0.0, draw_kappa=0.0, oracle_sf="", oracle_depth=16, oracle_k=3, oracle_cpus="12-15",
                 oracle_margin=50, overlap=False, pess=0.0, def_pess=0.0, shell=0.0, shell_k=3, shell_m=4, shell_mult=1.0, shell_veto=0.0, shell_gate=None,
                 refuter="", ref_thr=0.5, ref_m=2, press=0.0, press_delta=0.08, press_min=0.2, press_nmin=16,
                 press_gate=-0.05, press_margin=1):
        # MarsTree.__init__ would build a world-model state pool; set the same fields directly
        self.reuse, self._last, self.smart = bool(reuse), None, float(smart)
        # lcb as in MarsTreeRS._best_root (0 = most visits); backup weights are a world-model option and stay
        # off here. vmean (off): virtual mean instead of virtual loss (Tree.set_vmean), Lc0's in-flight rule:
        # an in-flight selection adds to the visits in the exploration term and leaves Q alone
        self.lcb, self._wtab, self.vmean, self.drift_diag, self._last_drift = float(lcb), [], bool(vmean), False, None
        # fpu_lc0 (< 0 = off): Lc0's first-play value, computed at selection (Tree.set_fpu_lc0): an unvisited
        # move's Q = the node's live Q - fpu_lc0 x sqrt(the priors of its visited moves); needs vmean
        self.fpu_lc0 = float(fpu_lc0)
        assert self.fpu_lc0 < 0 or self.vmean, "--fpu-lc0 needs --vmean (Lc0's in-flight rule)"
        self.model, self.wm, self.device = model, None, device
        self.sims, self.batch, self.cpuct, self.vloss = sims, batch, cpuct, vloss
        self.anchor_depth = 65535
        self.pool = _NoPool()
        self.helper = MarsGM(model, device, syzygy=syzygy)
        self.amp = device.type == "cuda"
        self.anchors = self.wm_steps = 0
        self.graphs, self.leaf, self.steps = graphs, leaf, {}
        self.prof = dict.fromkeys(("select", "gpu", "expand", "batches", "leaves"), 0.0)
        # compile ("" = off): the evaluator's forward through torch.compile (eval_graph), for the
        # batch sizes in compile_buckets (() = all)
        # ptemp (1.0 = off): policy softmax temperature in the graphed evaluator; the eager reference
        # path (graphs=False) has no such knob
        assert graphs or float(ptemp) == 1.0, "ptemp needs the graphed evaluator"
        # all off by default. bt4: Leela's BT4 (lc0 .pb.gz) as the evaluator (bt4_eval.Bt4Evaluator:
        # policy and value, no per-move Q; needs --leaf v --q0 fpu). q0 "fpu": unvisited moves start at the
        # position's value - fpu (a static first-play value, Lc0's reduction with all policy visited)
        # instead of the Q head's estimate ("head"). nodes_total: a fixed-visit search stops at that many
        # visits including a reused tree's (Lc0's go nodes)
        self.q0, self.fpu, self.nodes_total = q0, float(fpu), bool(nodes_total)
        assert q0 in ("head", "fpu", "topk"), q0
        # opt-in: leaf "qk" = 2 max Q over the policy's top --topk moves - 1; q0 "topk" = moves
        # outside them start at the node's value - fpu (both inside the graphed step: eval_graph.EvalStep)
        b1 = leaf == "qk" or q0 == "topk"
        assert not b1 or (graphs and not bt4), "--leaf qk / --q0 topk need the graphed evaluator"
        # conv_kappa > 0 (off by default; needs convert and a model with the wdl aux head, B3): while
        # conversion mode is on, every evaluated position's value and move Qs drop by conv_kappa x P(draw) from our side
        # (the root's), applied after the evaluation cache. A drawish leaf, not only a draw terminal, becomes worse for us
        self.conv_kappa = float(conv_kappa)
        # draw_kappa > 0 (off by default; needs the wdl head): Lc0's WDL draw score, always on. Every
        # evaluated position's value and move Qs rise by draw_kappa x P(draw) from our side (fall from the opponent's),
        # after the evaluation cache; a drawish position, not only a draw the tree sees, is worth more to us. --contempt
        # must be -draw_kappa, so a draw terminal (P(draw) = 1) is worth the same. Not with --defend / --convert
        self.draw_kappa = float(draw_kappa)
        if self.draw_kappa:
            assert 0 < self.draw_kappa <= 0.5 and abs(float(contempt) + self.draw_kappa) < 1e-9,\
                "--draw-kappa K needs --contempt -K (0 < K <= 0.5)"
            assert not float(defend) and not float(convert), "--draw-kappa: not with --defend / --convert"
            assert graphs and not bt4 and ens2 is None, "--draw-kappa: the graphed evaluator, no --bt4 / --ens2"
            assert getattr(model, "wdl_head", None) is not None,\
                "--draw-kappa needs a checkpoint with the wdl head (aux_heads wdl)"
        self._pd = bool(self.conv_kappa or self.draw_kappa)     # the draw evaluator (P(draw) as a fourth output)
        dk = {"draw": True} if self.draw_kappa else {}
        if self.conv_kappa:
            assert float(convert) > 0 and graphs and not bt4 and ens2 is None,\
                "--conv-kappa: --convert, the graphed evaluator, no --bt4 / --ens2"
            assert getattr(model, "wdl_head", None) is not None,\
                "--conv-kappa needs a checkpoint with the wdl head (aux_heads wdl)"
            assert 0 < self.conv_kappa <= 0.5, conv_kappa
            dk = {"draw": True}
        if bt4:
            assert graphs and leaf == "v" and q0 == "fpu", "--bt4 needs the graphed path, --leaf v and --q0 fpu"
            from bt4_eval import Bt4Evaluator
            self.ev = Bt4Evaluator(bt4, ptemp=ptemp)
        else:
            self.ev = (GraphedEvaluator(model, device, graphs=graphs, leaf=leaf, compile=compile,
                                        compile_buckets=compile_buckets, ptemp=ptemp, topk=int(topk),
                                        q0k=float(fpu) if q0 == "topk" else None, **dk) if b1 else
                       GraphedEvaluator(model, device, graphs=graphs, leaf=leaf, compile=compile,
                                        compile_buckets=compile_buckets, ptemp=ptemp, **dk))
        # ens2 (None = off): a second evaluator net. Its Q values and leaf value are averaged
        # with the first net's at every evaluation; ens_pol "mean" also averages the priors (mean log-probability,
        # renormalised), "first" keeps the first net's. The evaluation cache holds the combined outputs
        self.ev2, self.ens_pol = None, str(ens_pol)
        if ens2 is not None:
            assert not bt4 and not b1 and self.ens_pol in ("mean", "first"), "--ens2: the plain graphed evaluator only"
            self.ev2 = GraphedEvaluator(ens2, device, graphs=graphs, leaf=leaf, compile=compile,
                                        compile_buckets=compile_buckets, ptemp=ptemp)
        # opp_net (None = off): the SF-reply model, a policy used only where the opponent is to move. There the
        # priors become the renormalised geometric mix p^(1 - opp_w) x p_opp^opp_w (opp_w 1 = the opp net's alone); its Q
        # and value are not used, and our own nodes keep the evaluator's priors. Its priors are cached by board key
        # (_cache3, the --nncache size, 100k without one); the mix is applied after the evaluation cache, before R1's
        self.ev3, self.opp_w, self._cache3, self.opp_evals = None, float(opp_w), {}, 0
        if opp_net is not None:
            assert not bt4 and 0.0 < self.opp_w <= 1.0, "--opp-net: the plain graphed evaluator, 0 < --opp-w <= 1"
            self.ev3 = GraphedEvaluator(opp_net, device, graphs=graphs, leaf=leaf, compile=compile,
                                        compile_buckets=compile_buckets, ptemp=ptemp)
        # tb_tree (0 = off): probe Syzygy WDL inside the tree at new nodes with at most this many
        # pieces, no castling rights and the 50-move counter just reset (gmcore Tree.set_tb); a hit is
        # an exact terminal, never evaluated. The root keeps its own tablebase move (MarsGM._tb_move)
        self.tb_tree = int(tb_tree)
        if self.tb_tree:
            assert syzygy and os.path.isdir(syzygy), f"--tb-tree needs the Syzygy directory ({syzygy})"
            mars_tree.gmcore.syzygy_open(syzygy)
        # nncache (0 = off): evaluator outputs kept by exact 35-byte board key, across moves and games
        # (an evaluation depends on the key alone), up to this many positions; a leaf already seen skips
        # the GPU, and each select takes enough leaves that ~0.92 of a batch are new, so a call still
        # carries a full compiled bucket
        self.nncache = int(nncache)
        # ext (0 = off): time extension on an unstable root (MarsTreeRS._extend)
        self.ext, self.ext_mult, self.ext_cap = float(ext), float(ext_mult), None
        # rep: gmcore Tree.set_rep_rule. 0 = any earlier occurrence since the last irreversible move is a draw
        # (python-chess is_repetition(2)); 2 = Stockfish's rule (a draw only if the earlier occurrence is inside the
        # tree after the root, else at the 3rd occurrence); 1 = Lc0's TwoFoldDraws (the root counts as inside the
        # tree). A reused tree re-checks its repetition draws at reroot
        assert int(rep) in (0, 1, 2), rep
        self.rep = int(rep)
        # keep_special: keep the reused tree across a single-reply or Syzygy move
        self.keep_special = bool(keep_special)
        # all off by default: cpuct_factor > 0 = Lc0's cpuct growth, cpuct + factor x ln((N + cpuct_base) /
        # cpuct_base), N the node's visits (gmcore Tree.set_cpuct_growth); collide 1 = Lc0's collision rule (a
        # selection that reached a leaf another selection of its batch evaluates is withdrawn, not backed up
        # with that leaf's value; Tree.set_collide); bestq > 0 = Ceres' root pick, the best Q among root moves
        # with at least bestq x the top visit count (0 = most visits)
        self.cpuct_base, self.cpuct_factor = float(cpuct_base), float(cpuct_factor)
        assert int(collide) in (0, 1), collide
        self.collide, self.bestq = int(collide), float(bestq)
        # contempt (0 = off): gmcore Tree.set_contempt, a draw terminal in the tree is worth -contempt to the side to
        # move at the root and +contempt to the other side, instead of 0
        self.contempt = float(contempt)
        assert not (self.bestq and self.lcb), "--bestq and --lcb are two root picks"
        # ext_dis / ext_drop (both 0 = off): time extensions, asked once at the deadline (or the budget), by
        # ext_mult x the time (or visits) spent so far, capped by ext_cap, which the UCI loop sets from the clock.
        # ext_dis > 0 = (i) the best-Q root move among those with >= ext_share x the top visit count is not the
        # most-visited move and beats its Q by more than ext_dis (Lc0 #1310); ext_drop > 0 = (ii) the most-visited
        # move's Q lies more than ext_drop below the value this engine reported on its previous move of the same
        # game (two plies back)
        self.ext_dis, self.ext_share, self.ext_drop = float(ext_dis), float(ext_share), float(ext_drop)
        # ext_worse > 0 (off by default) = (iii) the most-visited move's Q is below -ext_worse: we are worse, where
        # our losses start, so the move gets the extension too
        self.ext_worse = float(ext_worse)
        self.ext_b3 = bool(self.ext_dis or self.ext_drop or self.ext_worse)
        assert not (self.ext_b3 and self.ext), "--ext (C7) and --ext-dis / --ext-drop are two extension rules"
        self._prev_root, self._stack = None, None
        # R1 asymmetric reply search (all off by default): at nodes where the side to move is not the
        # root's (the opponent's replies), the priors become p^(1/popp) renormalised (popp > 1 = flatter), then
        # (1 - pmix_opp) p + pmix_opp / n (a uniform floor), then (1 - pq_opp) p + pq_opp softmax(Q head / pq_temp)
        # (the replies the Q head rates best for the opponent); our own nodes keep the net's priors. Applied to
        # the evaluator's outputs, so the evaluation cache keeps the raw ones
        self.popp, self.pmix_opp, self.pq_opp, self.pq_temp = float(popp), float(pmix_opp), float(pq_opp), float(pq_temp)
        assert self.popp > 0 and 0 <= self.pmix_opp < 1 and 0 <= self.pq_opp <= 1 and self.pq_temp > 0
        assert not self.pq_opp or q0 == "head", "--pq-opp needs the Q head's move values (--q0 head)"
        self.r1 = self.popp != 1.0 or bool(self.pmix_opp) or bool(self.pq_opp)
        # defend > 0 (off by default) = defence mode. The value this engine reported on its previous move of
        # the same game drives a state: on below -defend, off again above -def_off (def_off < 0: defend / 2). While on,
        # the search plays for the draw harder (contempt def_contempt; None = the base contempt), flattens the opponent's
        # priors (popp def_popp) and, if def_mult > 0, extends the move by def_mult x its time (or visits) when its
        # most-visited move's Q is still below -def_off. A change of state drops the reused tree (contempt is fixed per
        # tree). Our losses to SF are slow squeezes our own value already flags (plan, loss census 11-07)
        self.defend = float(defend)
        self.def_off = float(def_off) if def_off >= 0 else 0.5 * self.defend
        self.def_contempt = self.contempt if def_contempt is None else float(def_contempt)
        self.def_popp, self.def_mult = float(def_popp), float(def_mult)
        assert self.defend >= 0 and self.def_off <= self.defend and abs(self.def_contempt) <= 0.5 and self.def_popp > 0
        self._base, self._def_on, self._def_last = (self.contempt, self.popp), False, None
        # convert > 0 (off by default) = conversion mode, the mirror of defence mode: on when the value
        # this engine reported on its previous move of the same game is above +convert, off again below +conv_off
        # (conv_off < 0: convert / 2). While on, a draw in the tree is worth -conv_contempt to us (> 0: repetition, 50-move
        # and stalemate draws, and tablebase draws with --tb-tree, become bad for us) and the opponent's priors use popp
        # conv_popp. We never convert (0 wins in 267 games from SF +0.25..+1). v0 keys only the draws the tree
        # sees as terminals; the draw head (B3) adds P(draw) later. Shares the state update with defence mode
        self.convert = float(convert)
        self.conv_off = float(conv_off) if conv_off >= 0 else 0.5 * self.convert
        self.conv_contempt, self.conv_popp = float(conv_contempt), float(conv_popp)
        assert self.convert >= 0 and self.conv_off <= self.convert and abs(self.conv_contempt) <= 0.5 and self.conv_popp > 0
        self._conv_on = False
        # shell > 0 (off by default) = the Q-head reply shell, asked at the deadline (or the budget):
        # for the shell_k most visited root moves, the opponent's shell_m best replies by its own Q head at the child (plus
        # its most visited reply), and for each our best answer by our Q head at the grandchild (from the tree when that
        # node is expanded, else one batched evaluator call). Shell value of a move = min over those replies of our best
        # answer's Q (a 3-ply minimax over Q-head values, ~12 evaluations). The most visited move is flagged when its
        # search Q is >= shell above its shell value while an alternative's is not; a flag extends the move by shell_mult
        # x its time (or visits), and with shell_veto > 0 a move still flagged after the search is replaced by the best-
        # shell unflagged alternative whose search Q is within shell_veto of it. shell_gate (None = always): ask only
        # while the most visited move's Q is below it. Aimed at the surprise errors: the refuting reply is
        # one our own Q head rates, but the search has not looked at it
        self.shell, self.shell_k, self.shell_m = float(shell), int(shell_k), int(shell_m)
        self.shell_mult, self.shell_veto = float(shell_mult), float(shell_veto)
        self.shell_gate = None if shell_gate is None else float(shell_gate)
        assert self.shell >= 0 and self.shell_k >= 2 and self.shell_m >= 1 and self.shell_mult >= 0 and self.shell_veto >= 0
        if self.shell:
            assert not self.ext, "--ext (C7) and --shell are two extension rules"
            self.ext_b3 = True
        self._shell_board, self._shell_info = None, None
        # refuter ("" = off): a small net (a7_refuter.py) trained on Stockfish's score of every
        # reply to our candidate moves; it flags replies v6 underrates. Only with --shell: at each shell candidate's child,
        # up to ref_m replies with danger probability >= ref_thr join the shell's reply set (v6's raw prior and Q at the
        # child, from the evaluator, are its inputs). It never changes a value: a flagged reply is checked by our own Q head
        # in the shell's 3-ply minimax, as the shell's other replies are (plan design rule 2)
        self._ref, self._ref_n = None, 0
        self.ref_thr, self.ref_m = float(ref_thr), int(ref_m)
        if refuter:
            assert self.shell > 0, "--refuter feeds A1's shell: needs --shell"
            assert self.ref_m >= 1 and self.ref_thr >= 0          # > 1 never fires (the off-equivalence test)
            from a7_refuter import load_refuter
            self._ref = load_refuter(refuter, device)[0]
        # press (pressure selection, 0 = off): after the search, among root moves whose search Q is
        # within press of the pick's and whose visits are >= press_min x the pick's, play the one that leaves SF the
        # fewest holding replies: replies whose Q (SF's side; the search's own Q for replies with >= press_nmin visits,
        # else the Q head at that child) is within press_delta of SF's best reply there. The pick changes only for a
        # strictly smaller count, never in defence mode, and only while the pick's Q is >= press_gate. The aim (plan
        # C2, F4): give SF only-moves to find in balanced and better positions, at no cost in value
        self.press, self.press_delta, self.press_min = float(press), float(press_delta), float(press_min)
        self.press_nmin, self.press_gate = int(press_nmin), float(press_gate)
        self.press_margin = int(press_margin)          # switch only for >= press_margin fewer holding replies
        assert self.press >= 0 and self.press_delta > 0 and 0 < self.press_min <= 1 and self.press_nmin >= 1
        assert self.press_margin >= 1
        self._press_info, self.press_n, self.press_sw = None, 0, 0
        # oracle_sf ("" = off): A CEILING MEASUREMENT, NEVER A CANDIDATE ENGINE. After the search, a helper
        # Stockfish (its own process on oracle_cpus, depth oracle_depth, within a reserve of the move's time) scores the
        # oracle_k most visited root moves; the pick is replaced by SF's best of them when SF rates it >= oracle_margin cp
        # better (our side). Games with it bound what any move-verification lever (A1 shell, A7 refuter) could recover
        self.oracle_sf, self.oracle_depth, self.oracle_k = str(oracle_sf), int(oracle_depth), int(oracle_k)
        self.oracle_cpus, self.oracle_margin = str(oracle_cpus), float(oracle_margin)
        self._orc, self._orc_board, self._orc_res, self._orc_info = None, None, 0.0, None
        if self.oracle_sf:
            assert self.oracle_k >= 2 and self.oracle_depth >= 1 and self.oracle_margin >= 0
            import chess.engine, shutil as _sh
            cmd = [self.oracle_sf]
            if self.oracle_cpus and _sh.which("taskset"):
                cmd = ["taskset", "-c", self.oracle_cpus] + cmd
            self._orc = chess.engine.SimpleEngine.popen_uci(cmd)
            nth = sum((int(b) - int(a) + 1) if "-" in x else 1 for x in self.oracle_cpus.split(",") if x
                      for a, b in [x.split("-") if "-" in x else (x, x)]) if self.oracle_cpus else 1
            self._orc.configure({"Threads": max(1, nth), "Hash": 64})
        if self.defend and self.def_mult:
            assert not self.ext, "--ext (C7) and --def-mult are two extension rules"
            self.ext_b3 = True
        self._root_black = False
        # overlap (off by default): two batches in flight. A batch's leaves go to the GPU and wait in the
        # tree as deferred leaves (gmcore Tree.expand defer / resolve, virtual loss kept on their paths) while the next
        # batch is selected; the GPU then evaluates that one while the first is resolved and backed up. Selection sees
        # one batch less of results (Ceres' overlapped batches). The pending batch is resolved before any extension,
        # the root decision and the end of the search. The graphed evaluator's plain paths only
        self.overlap = bool(overlap)
        if self.overlap:
            assert graphs and not bt4 and ens2 is None and opp_net is None, "--overlap: the graphed evaluator, no --bt4 / --ens2 / --opp-net"
            assert not self.ext and not self.smart, "--overlap: no --ext (C7) / --smart (they read the tree mid-search)"
        self._inflight = {}
        self._pins = {}           # --overlap: cache keys a launched, unfinished batch will read (never trimmed)
        # pess / def_pess (both 0 = off; needs gmcore with Tree.set_pess): defender-pessimistic
        # selection. At our nodes a visited move's Q in the PUCT formula becomes (1 - a) q + a (-m), m = the opponent's
        # best visited reply Q at the child: the move is judged partly by SF's best answer found so far instead of
        # the mean over all replies. pess = always; def_pess = while defence mode is on (then it replaces pess).
        # Selection only: the statistics, the reported value and the reused tree are unchanged
        self.pess, self.def_pess = float(pess), float(def_pess)
        assert 0.0 <= self.pess <= 1.0 and 0.0 <= self.def_pess <= 1.0
        assert not self.def_pess or self.defend, "--def-pess needs --defend"
        self._cache, self._hit_ema = {}, 0.0
        self.cache_hits = self.cache_leaves = 0

    def warmup(self):
        top = next(b for b in self.ev.BUCKETS if b >= self.batch)
        for ev in (self.ev, self.ev2, self.ev3):
            for B in (ev.BUCKETS if ev is not None else ()):
                if ev.compiled and B > top:         # never used (select <= batch); each compiles
                    break
                ev._step(B)
        self.search(chess.Board(), sims=512)

    def _select_n(self):
        if not self.nncache:
            return self.batch
        return int(min(2 * self.batch, max(self.batch, round(0.92 * self.batch / max(0.05, 1.0 - self._hit_ema)))))

    def _anchor_rs(self, keys, codes, counts, chk):
        if mars_tree.CHESS960:                      # Chess960 (opt-in): castling codes -> the network's codes
            codes = mars_tree.net_codes(codes)
        if self.q0 == "fpu":                        # unvisited moves start at value - fpu
            pr, _, val, sl = self._anchor_q0(keys, codes, counts, chk)
            if self.r1 or self.ev3 is not None:
                pr = self._reshape(pr, None, keys, codes, counts)
            return pr, (np.repeat(val, counts) - self.fpu).astype(np.float32), val, sl
        if not (self.r1 or self.ev3 is not None):
            return self._anchor_q0(keys, codes, counts, chk)
        pr, qv, val, sl = self._anchor_q0(keys, codes, counts, chk)
        return self._reshape(pr, qv, keys, codes, counts), qv, val, sl

    def _reshape(self, pr, qv, keys, codes, counts):
        """The opponent's priors: --opp-net's mix, then R1's reshaping."""
        if self.ev3 is not None:
            pr = self._opp_net_priors(pr, keys, codes, counts)
        return self._opp_priors(pr, qv, keys, counts) if self.r1 else pr

    def _opp_net_priors(self, pr, keys, codes, counts):
        """--opp-net (see __init__): the priors of the leaves where the opponent is to move, mixed with the opp net's."""
        counts = np.asarray(counts, np.int64)
        keys = np.ascontiguousarray(keys)
        opp = (keys[:, 32] & 1).astype(bool) != self._root_black   # key byte 32 bit 0: black to move
        if not opp.any():
            return pr
        off = np.r_[0, np.cumsum(counts)]
        idx = np.nonzero(opp)[0]
        kb = [keys[i].tobytes() for i in idx]
        C, new, seen = self._cache3, [], set()
        for i, k in zip(idx, kb):
            if k not in C and k not in seen:
                seen.add(k); new.append(i)
        for s in range(0, len(new), self.batch):
            part = new[s:s + self.batch]
            pc = counts[part]
            p3, _, _ = self.ev3.run(keys[part], pc, np.concatenate([codes[off[i]:off[i + 1]] for i in part]))
            o = np.r_[0, np.cumsum(pc)]
            for t, i in enumerate(part):
                C[keys[i].tobytes()] = np.asarray(p3[o[t]:o[t + 1]], np.float64).copy()
        self.opp_evals += len(new)
        p, w = pr.astype(np.float64), self.opp_w
        for i, k in zip(idx, kb):
            a, b = off[i], off[i + 1]
            g = np.exp((1.0 - w) * np.log(np.maximum(p[a:b], 1e-12)) + w * np.log(np.maximum(C[k], 1e-12)))
            p[a:b] = g / g.sum()
        cap = self.nncache or 100000
        if len(C) > cap:                            # oldest first, after this batch has used its entries
            for k in list(itertools.islice(C, len(C) - int(0.9 * cap))):
                del C[k]
        return p.astype(pr.dtype)

    def _opp_priors(self, pr, qv, keys, counts):
        """R1 (see __init__): the priors of the leaves where the opponent is to move, reshaped."""
        counts = np.asarray(counts, np.int64)
        opp = (np.asarray(keys)[:, 32] & 1).astype(bool) != self._root_black   # key byte 32 bit 0: black to move
        if not opp.any():
            return pr
        seg = np.repeat(np.arange(len(counts)), counts)
        m = opp[seg]
        p = pr.astype(np.float64)
        n = len(counts)
        if self.popp != 1.0:
            t = np.where(m, np.power(np.maximum(p, 0.0), 1.0 / self.popp), p)
            s = np.bincount(seg, weights=t, minlength=n)
            p = np.where(m, t / np.maximum(s[seg], 1e-30), p)
        if self.pmix_opp:
            p = np.where(m, (1.0 - self.pmix_opp) * p + self.pmix_opp / np.maximum(counts, 1)[seg], p)
        if self.pq_opp:
            z = np.asarray(qv, np.float64) / self.pq_temp
            mx = np.full(n, -np.inf)
            np.maximum.at(mx, seg, z)
            e = np.exp(z - mx[seg])
            sq = e / np.bincount(seg, weights=e, minlength=n)[seg]
            p = np.where(m, (1.0 - self.pq_opp) * p + self.pq_opp * sq, p)
        return p.astype(pr.dtype)

    def _anchor_q0(self, keys, codes, counts, chk):
        if not self.graphs:                         # the eager reference: MarsTreeRS's anchor path
            return super()._anchor_rs(keys, codes, counts, chk)
        if self._pd:
            return self._draw_shift(keys, counts, *self._anchor_pd(keys, codes, counts))
        if self.nncache:
            return self._cached(keys, codes, counts)
        pr, qv, val = self._run(np.ascontiguousarray(keys), counts, codes)
        self.anchors += len(counts)
        return pr, qv, val, np.full(len(counts), -1, np.int32)

    def _anchor_pd(self, keys, codes, counts):
        """--conv-kappa: (priors, Q, value, slots, P(draw)), raw, through the evaluation cache when on."""
        if self.nncache:
            return self._cached(keys, codes, counts, pd=True)
        pr, qv, val, pd = self.ev.run(np.ascontiguousarray(keys), counts, codes)
        self.anchors += len(counts)
        return pr, qv, val, np.full(len(counts), -1, np.int32), pd

    def _kappa(self):
        """our side's value of P(draw) now: +draw_kappa (A6), or -conv_kappa while converting (C1 v1), else 0."""
        return self.draw_kappa if self.draw_kappa else (-self.conv_kappa if self.conv_kappa and self._conv_on else 0.0)

    def _draw_shift(self, keys, counts, pr, qv, val, sl, pd):
        """--conv-kappa (see __init__): while converting, value and Q of each position minus conv_kappa x P(draw) from the
        root side's view (a position with the opponent to move: plus), clipped to [-1, 1]."""
        k = self._kappa()
        if not k:
            return pr, qv, val, sl
        ours = (np.asarray(keys)[:, 32] & 1).astype(bool) == self._root_black   # key byte 32 bit 0: black to move
        d = np.where(ours, k, -k) * np.asarray(pd, np.float64)
        val = np.clip(np.asarray(val, np.float64) + d, -1.0, 1.0).astype(np.float32)
        qv = np.clip(np.asarray(qv, np.float64) + np.repeat(d, counts), -1.0, 1.0).astype(qv.dtype)
        return pr, qv, val, sl

    def _run(self, keys, counts, codes):
        """the evaluator, or with --ens2 both nets combined (see __init__)"""
        if self._pd:                                # the draw evaluator (no --ens2): P(draw) dropped here
            return self.ev.run(keys, counts, codes)[:3]
        pr, qv, val = self.ev.run(keys, counts, codes)
        if self.ev2 is None:
            return pr, qv, val
        p2, q2, v2 = self.ev2.run(keys, counts, codes)
        if self.ens_pol == "mean":
            seg = np.repeat(np.arange(len(counts)), counts)
            g = np.exp(0.5 * (np.log(np.maximum(pr, 1e-12)) + np.log(np.maximum(p2, 1e-12))))
            pr = (g / np.bincount(seg, weights=g, minlength=len(counts))[seg]).astype(pr.dtype)
        return pr, (0.5 * (qv + q2)).astype(qv.dtype), (0.5 * (val + v2)).astype(val.dtype)

    def _reuse_budget(self, tree, budget):
        if not self.nodes_total:
            return budget
        _, nv, _ = tree.root_stats()                # visits already below the (reused) root
        return max(1, budget - int(round(float(np.sum(nv)))))

    def _cached(self, keys, codes, counts, pd=False):
        """_anchor_rs through the evaluation cache: new keys, each once, in calls of at most a
        batch; every leaf's outputs then come from the cache. pd (--conv-kappa): entries carry P(draw), returned last."""
        n = len(counts)
        keys = np.ascontiguousarray(keys)
        off = np.r_[0, np.cumsum(counts)]
        kb = [keys[i].tobytes() for i in range(n)]
        C = self._cache
        new, seen = [], set()
        for i, k in enumerate(kb):
            if k not in C and k not in seen:
                seen.add(k); new.append(i)
        for s in range(0, len(new), self.batch):
            part = new[s:s + self.batch]
            pc = counts[part]
            if pd:
                pr, qv, val, pdv = self.ev.run(keys[part], pc, np.concatenate([codes[off[i]:off[i + 1]] for i in part]))
            else:
                pr, qv, val = self._run(keys[part], pc, np.concatenate([codes[off[i]:off[i + 1]] for i in part]))
            o = np.r_[0, np.cumsum(pc)]
            for j, i in enumerate(part):
                C[kb[i]] = ((pr[o[j]:o[j + 1]].copy(), qv[o[j]:o[j + 1]].copy(), val[j], pdv[j]) if pd else
                            (pr[o[j]:o[j + 1]].copy(), qv[o[j]:o[j + 1]].copy(), val[j]))
        self.anchors += len(new)
        hit = n - len(new)
        self.cache_hits += hit; self.cache_leaves += n
        self._hit_ema = 0.9 * self._hit_ema + 0.1 * (hit / max(n, 1))
        ent = [C[k] for k in kb]
        if len(C) > self.nncache:                   # oldest first (dicts keep insertion order)
            for k in list(itertools.islice(C, len(C) - int(0.9 * self.nncache))):
                del C[k]
        out = (np.concatenate([e[0] for e in ent]), np.concatenate([e[1] for e in ent]),
               np.array([e[2] for e in ent], np.float32), np.full(n, -1, np.int32))
        return out + (np.array([e[3] for e in ent], np.float32),) if pd else out

    def _v4_tree(self, tree):
        super()._v4_tree(tree)
        if self.tb_tree:                            # fresh or reused: before the first select
            tree.set_tb(self.tb_tree)
        if self.rep:                                # fresh: before the first select; reused: already set
            tree.set_rep_rule(self.rep)
        if self.cpuct_factor:                       # a reused tree has them already (setting again = no-op)
            tree.set_cpuct_growth(self.cpuct_base, self.cpuct_factor)
        if self.collide:
            tree.set_collide(self.collide)
        if self.contempt:                           # fresh: before the first select; reused: the same value, a no-op
            tree.set_contempt(self.contempt)
        if self.fpu_lc0 >= 0:                       # between batches; a reused tree keeps it (the same value again)
            tree.set_fpu_lc0(self.fpu_lc0)
        if self.pess or self.def_pess:              # every search, fresh or reused (the state may have changed)
            tree.set_pess(self.def_pess if (self.def_pess and self._def_on) else self.pess)

    def _best_root(self, tree, nv, wv):
        if self.shell and self.shell_veto:
            best, qb = self._best_root0(tree, nv, wv)
            best, qb = self._veto(tree, best, qb)
        else:
            best, qb = self._best_root0(tree, nv, wv)
        if self.press:
            best, qb = self._pressure(tree, best, qb)
        if self._orc is not None and self._orc_board is not None:
            best, qb = self._oracle(tree, best, qb)
        return best, qb

    def _pressure(self, tree, best, qb):
        """press (see __init__): the root pick, or the near-equal move leaving SF the fewest holding replies."""
        if qb < self.press_gate or getattr(self, "_def_on", False):
            return best, qb
        codes_r, nv, wv = tree.root_stats()
        nv = np.asarray(nv, np.float64)
        q = np.asarray(wv, np.float64) / np.maximum(nv, 1e-9)
        cands = [int(i) for i in np.nonzero((nv >= self.press_min * nv[best]) & (nv > 0) & (q >= qb - self.press))[0]]
        if best not in cands or len(cands) < 2:
            return best, qb
        par, code, expd, term = tree.links()
        par = np.asarray(par, np.int64); code = np.asarray(code, np.int64)
        expd = np.asarray(expd, bool)
        term = (np.frombuffer(term, np.uint8) if isinstance(term, (bytes, bytearray)) else np.asarray(term)).astype(np.int64)
        kid = {int(code[k]): int(k) for k in np.nonzero(par == 0)[0]}
        hold = {}
        for i in cands:
            c = kid.get(int(codes_r[i]))
            if c is None or term[c] or not expd[c]:
                continue
            _, _, rq0, rn, rw = (np.asarray(x, np.float64) for x in tree.node_edges(c))
            if len(rq0) == 0:
                continue
            qs = np.where(rn >= self.press_nmin, rw / np.maximum(rn, 1e-9), rq0)   # SF's side at the child
            hold[i] = int(np.sum(qs >= qs.max() - self.press_delta))
        self.press_n += 1
        if best not in hold or len(hold) < 2:
            return best, qb
        pick = min(hold, key=lambda i: (hold[i], -nv[i]))
        sw = hold[pick] <= hold[best] - self.press_margin
        self._press_info = {"cands": len(hold), "hold": hold[best], "hold_pick": hold[pick], "switch": int(sw)}
        if sw:
            self.press_sw += 1
            return pick, float(q[pick])
        return best, qb

    def close(self):
        """quit the oracle helper (its python-chess thread would otherwise keep the process alive after "quit")."""
        if self._orc is not None:
            try:
                self._orc.quit()
            except Exception:
                pass
            self._orc = None

    def _oracle(self, tree, best, qb):
        """oracle_sf (see __init__): SF's score of the oracle_k most visited root moves (and the pick); the pick or SF's best."""
        import chess.engine
        codes_r, nv, wv = tree.root_stats()
        nv = np.asarray(nv, np.float64)
        order = [int(i) for i in np.argsort(-nv, kind="stable")[:self.oracle_k] if nv[i] > 0]
        if best not in order:
            order = [best] + order[:self.oracle_k - 1]
        if len(order) < 2:
            return best, qb
        lim = dict(depth=self.oracle_depth)
        if self._orc_res > 0:
            lim["time"] = self._orc_res / len(order)
        cp = {}
        t0 = time.time()
        for i in order:
            b = self._orc_board.copy()
            b.push(chess.Move.from_uci(mars_tree._uci(int(codes_r[i]))))
            if b.is_game_over(claim_draw=True):
                r = b.result(claim_draw=True)
                cp[i] = 0.0 if r == "1/2-1/2" else 100000.0      # we just mated (we cannot be mated by our own move)
                continue
            try:
                sc = self._orc.analyse(b, chess.engine.Limit(**lim))["score"].pov(not b.turn)   # our side
            except Exception as e:                  # a dead helper never costs the game: the search's pick stands
                print(f"info string oracle failed ({type(e).__name__}: {e})", flush=True)
                self._orc, self._orc_info = None, {"error": type(e).__name__}
                return best, qb
            cp[i] = float(sc.score(mate_score=100000))
        top = max(order, key=lambda i: cp[i])
        sw = top != best and cp[top] - cp[best] >= self.oracle_margin
        self._orc_info = {"cp": {mars_tree._uci(int(codes_r[i])): round(cp[i]) for i in order}, "switch": int(sw),
                          "secs": round(time.time() - t0, 3)}
        if sw:
            q = float(wv[top]) / max(float(nv[top]), 1e-9)
            return top, q
        return best, qb

    def _best_root0(self, tree, nv, wv):
        if not self.bestq:
            return super()._best_root(tree, nv, wv)
        # Ceres: the best Q among root moves with at least bestq x the top visit count
        nv = np.asarray(nv, np.float64)
        wv = np.asarray(wv, np.float64)
        q = np.where(nv >= self.bestq * nv.max(), wv / np.maximum(nv, 1e-9), -np.inf)
        best = int(np.argmax(q))
        return best, float(q[best])

    def _shell_eval(self, tree):
        """A1 (see __init__) over tree's root. -> dict(cands=[(root index, search Q, shell value, worst reply code)], most
        visited first) or None (fewer than two candidates)."""
        board = self._shell_board
        codes_r, nv, wv = tree.root_stats()
        nv = np.asarray(nv, np.float64)
        q = np.asarray(wv, np.float64) / np.maximum(nv, 1e-9)
        order = [int(i) for i in np.argsort(-nv, kind="stable")[:self.shell_k] if nv[i] > 0]
        if len(order) < 2 or board is None:
            return None
        par, code, expd, term = tree.links()
        par = np.asarray(par, np.int64); code = np.asarray(code, np.int64)
        expd = np.asarray(expd, bool)
        term = (np.frombuffer(term, np.uint8) if isinstance(term, (bytes, bytearray)) else np.asarray(term)).astype(np.int64)
        kid = {int(code[k]): int(k) for k in np.nonzero(par == 0)[0]}
        flags = self._ref_flags(tree, board, codes_r, order, kid, expd, term) if self._ref is not None else {}
        cands, pend = [], []                       # pend: (candidate slot, reply code, board) to evaluate
        vals = {}                                  # (candidate slot, reply code) -> our value after the reply
        for slot, i in enumerate(order):
            c = kid.get(int(codes_r[i]))
            if c is None or term[c] or not expd[c]:
                cands.append([i, float(q[i]), float(q[i]), None])   # terminal or unexpanded: the search value stands
                continue
            rc, _, rq0, rn, rw = tree.node_edges(c)
            rc, rq0, rn, rw = (np.asarray(x) for x in (rc, rq0, rn, rw))
            pick = [int(e) for e in np.argsort(-rq0, kind="stable")[:self.shell_m]]
            if rn.max() > 0 and int(np.argmax(rn)) not in pick:
                pick.append(int(np.argmax(rn)))
            if flags.get(slot):                     # A7: the refuter's flagged replies join the shell
                ei = {int(x): k for k, x in enumerate(rc)}
                pick += [ei[r] for r in flags[slot] if r in ei and ei[r] not in pick]
            gk = {int(code[g]): int(g) for g in np.nonzero(par == c)[0]}
            b1 = board.copy(stack=False)
            b1.push(chess.Move.from_uci(mars_tree._uci(int(codes_r[i]))))
            for e in pick:
                r = int(rc[e])
                g = gk.get(r)
                if g is not None and expd[g] and not term[g]:
                    vals[(slot, r)] = float(np.max(np.asarray(tree.node_edges(g)[2])))
                    continue
                if g is not None and term[g] and rn[e] > 0:
                    vals[(slot, r)] = float(-rw[e] / rn[e])          # the reply's exact value, our side
                    continue
                b2 = b1.copy(stack=False)
                b2.push(chess.Move.from_uci(mars_tree._uci(r)))
                if b2.is_checkmate():
                    vals[(slot, r)] = -1.0
                elif b2.is_stalemate() or b2.is_insufficient_material():
                    vals[(slot, r)] = 0.0
                else:
                    pend.append((slot, r, b2))
            cands.append([i, float(q[i]), None, None])
        if pend:
            ts = [mars_tree.gmcore.Tree(b.fen(), None) for _, _, b in pend]
            lg = [np.asarray(t.root_legal(), np.int64) for t in ts]
            keys = np.ascontiguousarray(np.stack([np.frombuffer(t.root_key(), np.uint8) for t in ts]))
            counts = np.array([len(x) for x in lg], np.int64)
            chk = np.array([b.is_check() for _, _, b in pend], np.uint8)
            _, qv, _, _ = self._anchor_q0(keys, np.concatenate(lg), counts, chk)
            off = np.r_[0, np.cumsum(counts)]
            for k, (slot, r, _) in enumerate(pend):
                vals[(slot, r)] = float(np.max(qv[off[k]:off[k + 1]]))
        for slot, cd in enumerate(cands):
            if cd[2] is None:
                own = [(v, r) for (s2, r), v in vals.items() if s2 == slot]
                v, r = min(own) if own else (cd[1], None)
                cd[2], cd[3] = v, r
        return {"cands": [tuple(x) for x in cands]}

    def _ref_flags(self, tree, board, codes_r, order, kid, expd, term):
        """A7 stage 4: {candidate slot: reply codes the refuter flags (prob >= ref_thr, at most ref_m, most dangerous
        first)} over the expanded, non-terminal children of the shell's candidates. Counts flags in self._ref_n."""
        from a7_refuter import infer
        slots, bs = [], []
        for slot, i in enumerate(order):
            c = kid.get(int(codes_r[i]))
            if c is None or term[c] or not expd[c]:
                continue
            b1 = board.copy(stack=False)
            b1.push(chess.Move.from_uci(mars_tree._uci(int(codes_r[i]))))
            slots.append(slot); bs.append(b1)
        if not bs:
            return {}
        ts = [mars_tree.gmcore.Tree(b.fen(), None) for b in bs]
        lg = [np.asarray(t.root_legal(), np.int64) for t in ts]
        keys = np.ascontiguousarray(np.stack([np.frombuffer(t.root_key(), np.uint8) for t in ts]))
        counts = np.array([len(x) for x in lg], np.int64)
        chk = np.array([b.is_check() for b in bs], np.uint8)
        # the raw evaluator, not the cache: a cache read reorders its LRU and would change later searches
        pr, qv = self._run(keys, counts, np.concatenate(lg))[:2]
        off = np.r_[0, np.cumsum(counts)]
        probs = infer(self._ref, keys, lg, [pr[off[k]:off[k + 1]] for k in range(len(bs))],
                      [qv[off[k]:off[k + 1]] for k in range(len(bs))], self.device)
        out = {}
        for k, slot in enumerate(slots):
            o = np.argsort(-probs[k], kind="stable")[:self.ref_m]
            out[slot] = [int(lg[k][j]) for j in o if probs[k][j] >= self.ref_thr]
            self._ref_n += len(out[slot])
        return out

    def _shell_flag(self, sh):
        """-> (flagged, gap of the most visited move, the unflagged alternatives best shell first)"""
        top = sh["cands"][0]
        gap = top[1] - top[2]
        alts = sorted([c for c in sh["cands"][1:] if c[1] - c[2] < self.shell], key=lambda c: -c[2])
        return gap >= self.shell and bool(alts), gap, alts

    def _veto(self, tree, best, qb):
        """shell_veto (see __init__): the root pick, or the best-shell unflagged alternative when the pick is flagged."""
        if self.shell_gate is not None and qb >= self.shell_gate:
            return best, qb
        sh = self._shell_eval(tree)
        if sh is None or sh["cands"][0][0] != best:
            return best, qb
        flagged, gap, alts = self._shell_flag(sh)
        self._shell_info = dict(self._shell_info or {}, veto_gap=round(gap, 4))
        if flagged:
            alts = [c for c in alts if c[1] >= qb - self.shell_veto]
            if alts:
                self._shell_info["veto"] = 1
                return alts[0][0], alts[0][1]
        return best, qb

    def _defence(self, board):
        """Defence and conversion modes (see __init__): this move's states from the value reported on the previous move
        of the game."""
        s, last, on, con = list(board.move_stack), self._def_last, self._def_on, self._conv_on
        if last is None or not (1 <= len(s) - len(last[0]) <= 4 and s[:len(last[0])] == last[0]):
            on = con = False                        # a new game (or not the next move of this one)
        elif last[1] is not None:                   # a move played without a search keeps the states
            if self.defend:
                on = (last[1] < -self.defend) if not on else (last[1] <= -self.def_off)
            if self.convert:
                con = (last[1] > self.convert) if not con else (last[1] >= self.conv_off)
        if on != self._def_on or con != self._conv_on:
            new = ((self.def_contempt, self.def_popp) if on else
                   (self.conv_contempt, self.conv_popp) if con else self._base)
            if new != (self.contempt, self.popp) or (self.conv_kappa and con != self._conv_on):
                self._last = None                   # contempt (and the draw shift) fixed per tree: search fresh
            self._def_on, self._conv_on = on, con
            self.contempt, self.popp = new
            self.r1 = self.popp != 1.0 or bool(self.pmix_opp) or bool(self.pq_opp)

    def search(self, board, sims=None, deadline=None):
        h0, l0 = self.cache_hits, self.cache_leaves
        self._root_black = board.turn == chess.BLACK      # R1: the root's side is ours
        if self.defend or self.convert:
            self._defence(board)
        if self.ext_b3:
            self._stack = list(board.move_stack)
        if self.shell:
            self._shell_board, self._shell_info = board.copy(), None
        if self.oracle_sf:
            self._orc_info = None
        if self.press:
            self._press_info = None
        if self._orc is not None:
            self._orc_board, self._orc_res = board.copy(), 0.0
            if deadline:                            # a quarter of the move's time (0.05-1.0 s) kept for the oracle
                self._orc_res = min(1.0, max(0.05, 0.25 * (deadline - time.time())))
                deadline = deadline - self._orc_res
        mv, info = (self._search_ovl if self.overlap else super().search)(board, sims, deadline)
        if self.oracle_sf and self._orc_info:      # scores, or the helper's error once (then the oracle is off)
            info["oracle"] = self._orc_info
        if self.shell and self._shell_info:
            info["shell"] = self._shell_info
        if self.press and self._press_info:
            info["press"] = self._press_info
        if self.defend or self.convert:
            v = info.get("value")
            if self._pd and self._kappa() and v is not None and "nodes" in info:
                # the states read the raw value: the root's P(draw) shift taken out (the reported score keeps it)
                pdr = self._root_pd(self.last_tree)
                info["conv_pd"] = round(pdr, 4)
                v = float(v) - self._kappa() * pdr
            self._def_last = (list(board.move_stack), v)
            if self.defend:
                info["defend"] = int(self._def_on)
            if self.convert:
                info["convert"] = int(self._conv_on)
        if self.ev3 is not None:
            info["opp_evals"] = self.opp_evals
        if self.ext_b3:
            self._prev_root = (self._stack, info.get("value"))
        if self.tb_tree and "nodes" in info:
            info["tb_hits"] = self.last_tree.tb_hits()
        if self.collide and "nodes" in info:
            info["collisions"] = self.last_tree.collisions()
        if self.nncache and self.cache_leaves > l0:
            info["cache_hit"] = round((self.cache_hits - h0) / (self.cache_leaves - l0), 3)
        return mv, info

    def _launch_rs(self, keys, codes, counts):
        """--overlap: _anchor_rs's evaluation, started. -> a handle for _finish_rs. With the evaluation cache, keys in the
        cache or in flight in an earlier batch are not sent (an earlier batch is always finished first)."""
        if mars_tree.CHESS960:
            codes = mars_tree.net_codes(codes)
        keys = np.ascontiguousarray(keys)
        counts = np.asarray(counts, np.int64)
        if not self.nncache:
            return ("d", keys, codes, counts, self.ev.launch(keys, counts, codes))
        n = len(counts)
        off = np.r_[0, np.cumsum(counts)]
        kb = [keys[i].tobytes() for i in range(n)]
        C, F = self._cache, self._inflight
        new, seen = [], set()
        for i, k in enumerate(kb):
            if k not in C and k not in F and k not in seen:
                seen.add(k); new.append(i)
        jobs = []
        for st in range(0, len(new), self.batch):
            part = new[st:st + self.batch]
            pc = counts[part]
            jobs.append((part, pc, self.ev.launch(keys[part], pc, np.concatenate([codes[off[i]:off[i + 1]] for i in part]))))
        for i in new:
            F[kb[i]] = True
        P = self._pins
        for k in set(kb):        # every key this batch reads at its finish, hits included
            P[k] = P.get(k, 0) + 1
        hit = n - len(new)
        self.cache_hits += hit; self.cache_leaves += n
        self._hit_ema = 0.9 * self._hit_ema + 0.1 * (hit / max(n, 1))
        return ("c", keys, codes, counts, (kb, jobs, len(new)))

    def _finish_rs(self, h):
        """--overlap: -> _anchor_rs's (priors, Q, value, slots) for a _launch_rs handle."""
        kind, keys, codes, counts, x = h
        n = len(counts)
        pd = None
        if kind == "d":
            out = self.ev.collect(x)
            pr, qv, val = out[:3]
            if self._pd:
                pd = out[3]
            self.anchors += n
        else:
            kb, jobs, nnew = x
            C, F = self._cache, self._inflight
            for part, pc, hj in jobs:
                out = self.ev.collect(hj)
                o = np.r_[0, np.cumsum(pc)]
                for j, i in enumerate(part):
                    e = (out[0][o[j]:o[j + 1]].copy(), out[1][o[j]:o[j + 1]].copy(), out[2][j])
                    C[kb[i]] = e + (out[3][j],) if self._pd else e
                    F.pop(kb[i], None)
            self.anchors += nnew
            ent = [C[k] for k in kb]
            P = self._pins
            for k in set(kb):
                if P[k] == 1:
                    del P[k]
                else:
                    P[k] -= 1
            if len(C) > self.nncache:                   # oldest first (dicts keep insertion order)
                # not a key in flight, nor one a launched batch will read (the trim done by one batch's
                # finish deleted hits the next batch had counted at its launch -> KeyError on the H100)
                for k in list(itertools.islice(C, len(C) - int(0.9 * self.nncache))):
                    if k not in F and k not in P:
                        del C[k]
            pr, qv = np.concatenate([e[0] for e in ent]), np.concatenate([e[1] for e in ent])
            val = np.array([e[2] for e in ent], np.float32)
            if self._pd:
                pd = np.array([e[3] for e in ent], np.float32)
        sl = np.full(n, -1, np.int32)
        if pd is not None:
            pr, qv, val, sl = self._draw_shift(keys, counts, pr, qv, val, sl, pd)
        # _anchor_rs's post-processing
        if self.q0 == "fpu":
            if self.r1:
                pr = self._reshape(pr, None, keys, codes, counts)
            return pr, (np.repeat(val, counts) - self.fpu).astype(np.float32), val, sl
        if self.r1:
            pr = self._reshape(pr, qv, keys, codes, counts)
        return pr, qv, val, sl

    def _resolve_ovl(self, tree, pend):
        ids, h = pend
        pr, qv, val, sl = self._finish_rs(h)
        tree.resolve(ids.tolist(), pr.tolist(), qv.tolist(), sl.tolist(), val.tolist())

    def _search_ovl(self, board, sims=None, deadline=None):
        """--overlap (see __init__): MarsTreeRS.search's PUCT-RS path (every leaf an evaluator anchor, no world model,
        rescoring or bias) with two batches in flight."""
        budget = sims or self.sims
        self.anchors = self.wm_steps = 0
        self.node_drift = {}
        legal = list(board.legal_moves)
        tree = self._reused_tree(board) if self.reuse else None
        if not legal:
            return None, {}
        if len(legal) == 1:
            self._keep(tree, board)
            return legal[0], {"single": True}
        for m in legal:
            if board.gives_check(m):
                b = board.copy(stack=False); b.push(m)
                if b.is_checkmate():
                    return m, {"mate1": True, "value": 1.0}
        tbm = self.helper._tb_move(board)
        if tbm is not None:
            self._keep(tree, board)
            return tbm, {"tablebase": True}
        assert not (self.v3 or self.max_ply or self.rescore or self.bias), "--overlap: the PUCT-RS path only"
        reused = 0
        if tree is not None:
            try:
                self._reanchor(tree, tree.wm_nodes(0, 0.0, self.anchor_depth))
                tree.recompute()
                reused = len(tree)
            except Exception as e:
                print(f"info string tree reuse failed ({type(e).__name__}: {e}); fresh search", flush=True)
                tree = None
        if tree is None:
            self.pool.reset()
            tree = mars_tree.gmcore.Tree(board.fen(), mars_tree.history_fens(board))
            rc = np.asarray(tree.root_legal(), np.int64)
            rk = np.frombuffer(tree.root_key(), np.uint8).reshape(1, 35)
            pr, qv, _, sl = self._anchor_rs(rk, rc, np.array([len(rc)]), np.array([board.is_check()], np.uint8))
            tree.expand_root(pr.tolist(), qv.tolist(), int(sl[0]))
        self._v4_tree(tree)
        budget = self._reuse_budget(tree, budget)
        self.last_tree = tree
        done = 0
        t_start = time.time()
        budget0, ext_info, pend = budget, None, None
        P = self.prof
        while True:
            if done >= budget or (deadline and time.time() > deadline and done > 0):
                if pend is not None:                # the batch in flight lands before anything reads the tree
                    t0 = time.perf_counter()
                    self._resolve_ovl(tree, pend)
                    pend = None
                    P["gpu"] += time.perf_counter() - t0
                if ext_info is None and self.ext_b3:
                    ext_info = self._extend(tree, None, done, budget0, deadline, t_start)
                    if ext_info.get("on"):
                        budget, deadline = ext_info.pop("budget"), ext_info.pop("deadline")
                        continue
                break
            nb = min(self._select_n(), budget - done)
            t0 = time.perf_counter()
            ids, anc, psl, ply, keys, pkeys, chk, codes, counts = mars_tree.unpack(
                tree.select(nb, self.cpuct, self.vloss, self.anchor_depth, 65535))
            n = len(ids)
            h = self._launch_rs(keys, codes, counts) if n else None
            tree.expand([], [], [], [], [], ids.tolist())      # this batch's leaves wait; terminal selections back up now
            t1 = time.perf_counter()
            if pend is not None:
                self._resolve_ovl(tree, pend)
            pend = (ids, h) if n else None
            t2 = time.perf_counter()
            P["select"] += t1 - t0; P["gpu"] += t2 - t1
            P["batches"] += 1; P["leaves"] += n
            done += nb
        codes_r, nv, wv = tree.root_stats()
        best, qbest = self._best_root(tree, nv, wv)
        mv = chess.Move.from_uci(mars_tree._uci(codes_r[best]))
        if self.reuse:
            self._last = (tree, board.fen(), list(board.move_stack))
        info = {"value": qbest, "visits": int(nv[best]), "evals": self.anchors, "wm_steps": self.wm_steps,
                "nodes": len(tree), "overlap": 1}
        if reused:
            info.update(reused=reused, rescored=0)
        if ext_info is not None and ext_info.get("on"):
            info["ext_sims"] = done - ext_info["at"]
            info["ext_dq"] = ext_info["dq"]
            if "why" in ext_info:
                info["ext_why"] = ext_info["why"]
        return mv, info

    def _root_pd(self, tree):
        """--conv-kappa: the root position's P(draw) (side to move), from the evaluation cache when on."""
        lg = np.asarray(tree.root_legal(), np.int64)
        key = np.frombuffer(tree.root_key(), np.uint8)[None]
        if mars_tree.CHESS960:
            lg = mars_tree.net_codes(lg)
        return float(self._anchor_pd(key, lg, np.array([len(lg)], np.int64))[4][0])

    def _extend(self, tree, snap, done, budget0, deadline, t_start):
        """The ext_dis / ext_drop rules when set, else --ext (MarsTreeRS._extend). -> {"on": False} or {"on": True,
        budget, deadline, at, dq, why}; dq = the larger of the two margins that fired."""
        if not self.ext_b3:
            return super()._extend(tree, snap, done, budget0, deadline, t_start)
        _, nv, wv = tree.root_stats()
        nv = np.asarray(nv, np.float64)
        q = np.asarray(wv, np.float64) / np.maximum(nv, 1e-9)
        top, why, dq = int(np.argmax(nv)), [], 0.0
        if self.ext_dis:
            qe = np.where(nv >= self.ext_share * nv[top], q, -np.inf)
            b = int(np.argmax(qe))
            if b != top and qe[b] - q[top] > self.ext_dis:
                why.append("dis"); dq = max(dq, float(qe[b] - q[top]))
        if self.ext_drop and self._prev_root is not None:
            ps, pv = self._prev_root
            s = self._stack
            if (pv is not None and s is not None and len(s) == len(ps) + 2 and s[:len(ps)] == ps
                    and q[top] < pv - self.ext_drop):
                why.append("drop"); dq = max(dq, float(pv - q[top]))
        if self.ext_worse and q[top] < -self.ext_worse:
            why.append("worse"); dq = max(dq, float(-q[top]))
        if self.defend and self.def_mult and self._def_on and q[top] < -self.def_off:
            why.append("defend"); dq = max(dq, float(-q[top]))
        if self.shell and (self.shell_gate is None or q[top] < self.shell_gate):
            sh = self._shell_eval(tree)
            if sh is not None:
                flagged, gap, _ = self._shell_flag(sh)
                self._shell_info = {"gap": round(gap, 4), "flag": int(flagged)}
                if flagged and self.shell_mult:
                    why.append("shell"); dq = max(dq, float(gap))
        if not why:
            return {"on": False}
        mult = max([self.ext_mult] * any(w in ("dis", "drop", "worse") for w in why) + [self.def_mult] * ("defend" in why)
                   + [self.shell_mult] * ("shell" in why))
        budget = done + int(mult * budget0)
        if deadline:
            deadline = t_start + (1.0 + mult) * (deadline - t_start)
            if self.ext_cap:
                deadline = min(deadline, self.ext_cap)
            if deadline <= time.time():
                return {"on": False}
        return {"on": True, "budget": budget, "deadline": deadline, "at": done, "dq": round(dq, 4), "why": "+".join(why)}

    def _step_graph(self, *a):
        raise AssertionError("PuctRS has no world-model expansions")

    _step_rs = _step_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="our evaluator (required unless --bt4)")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cpuct", type=float, default=1.8)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--timed", action="store_true")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="keep the subtree of the moves played")
    ap.add_argument("--lcb", type=float, default=0.0, help="play the best lower confidence bound at the root, z = this (0 off)")
    ap.add_argument("--compile", default="", help="torch.compile mode for the evaluator ('' = off)")
    ap.add_argument("--smart", type=float, default=0.0,
                    help="stop when the move is decided; remaining visits divided by this (0 = off)")
    ap.add_argument("--togo", type=int, default=30, help="moves the clock is spread over without movestogo")
    ap.add_argument("--compile-buckets", default="", help="comma list of batch sizes to compile ('' = all)")
    ap.add_argument("--leaf", default="q", choices=("q", "v", "mix", "qk"),
                    help="new leaf value: 2 max Q - 1 (q, default), the value head (v), their mean (mix), "
                         "2 max Q over the policy's top --topk moves - 1 (qk)")
    ap.add_argument("--topk", type=int, default=8, help="the policy top-k of --leaf qk / --q0 topk")
    ap.add_argument("--cpuct-factor", type=float, default=0.0,
                    help="Lc0's cpuct growth, cpuct + F ln((N + base) / base) (0 = off; Lc0 3.894)")
    ap.add_argument("--cpuct-base", type=float, default=38739.0, help="the --cpuct-factor growth base (Lc0 38739)")
    ap.add_argument("--collide", type=int, default=0, choices=(0, 1),
                    help="1 = Lc0's collision rule (withdraw, do not back up, a batch's duplicate selections)")
    ap.add_argument("--bestq", type=float, default=0.0,
                    help="Ceres' root pick, the best Q among moves with >= this x the top visits (0 = most visits)")
    ap.add_argument("--ptemp", type=float, default=1.0, help="policy softmax temperature (1.0 = off)")
    ap.add_argument("--tb-tree", type=int, default=0,
                    help="probe Syzygy inside the tree at nodes with at most this many pieces (0 = off)")
    ap.add_argument("--nncache", type=int, default=0,
                    help="evaluation cache of this many positions, by exact board key (0 = off)")
    ap.add_argument("--ext", type=float, default=0.0,
                    help="search on when the root Q moved by more than this since a quarter of the budget (0 = off)")
    ap.add_argument("--ext-mult", type=float, default=2.0, help="--ext: extra visits, x the move's budget")
    ap.add_argument("--bt4", default="", help="Leela BT4 weights (.pb.gz) as the evaluator, through lc0's bindings")
    ap.add_argument("--q0", default="head", choices=("head", "fpu", "topk"),
                    help="unvisited moves' value: the Q head's (head, default) or the position's value - --fpu; topk "
                         "uses the Q head's inside the policy's top --topk moves, the position's value - --fpu outside")
    ap.add_argument("--fpu", type=float, default=0.33, help="first-play reduction for --q0 fpu (Lc0's 0.33)")
    ap.add_argument("--nodes-total", action="store_true",
                    help="--sims counts a reused tree's visits too (Lc0's go nodes); fixed-visit play only")
    ap.add_argument("--max-budget", type=int, default=100000,
                    help="timed play: the clock's ceiling on a move's visits")
    ap.add_argument("--rep", type=int, default=0, choices=(0, 1, 2),
                    help="repetition rule: 0 any earlier occurrence (default), 1 Lc0's two-fold, 2 Stockfish's")
    # clock v2: mars_gm.Clock2
    ap.add_argument("--clock", default="v1", choices=("v1", "v2"), help="v2: stop on time only and spend saved time")
    ap.add_argument("--clock-df", type=float, default=0.97, help="--clock v2: stop at this share of the move's time")
    ap.add_argument("--clock-incf", type=float, default=1.0, help="--clock v2: share of the increment spent each move")
    ap.add_argument("--clock-cap", type=float, default=0.2, help="--clock v2: cap on a move's share of the time left")
    ap.add_argument("--clock-boost", type=float, default=0.0, help="--clock v2: extra time share for full moves b0..b1")
    ap.add_argument("--clock-b0", type=int, default=20)
    ap.add_argument("--clock-b1", type=int, default=50)
    ap.add_argument("--clock-margin", type=float, default=0.1, help="--clock v2: seconds kept back each move")
    ap.add_argument("--keep-special", action="store_true", help="keep the reused tree across single-reply / Syzygy moves")
    ap.add_argument("--ext-dis", type=float, default=0.0,
                    help="extend when the best-Q root move (>= --ext-share x top visits) beats the "
                         "most-visited one's Q by more than this (0 = off)")
    ap.add_argument("--ext-share", type=float, default=0.25, help="--ext-dis: visit share a best-Q candidate needs")
    ap.add_argument("--ext-drop", type=float, default=0.0,
                    help="extend when root Q is this far below our previous move's value (0 = off)")
    ap.add_argument("--vmean", action="store_true",
                    help="Lc0's in-flight rule: virtual mean instead of virtual loss (in-flight visits leave Q alone)")
    ap.add_argument("--fpu-lc0", type=float, default=-1.0,
                    help="Lc0's first-play value at selection: node's live Q - this x sqrt(visited priors) "
                         "(Lc0 0.33; < 0 = off; needs --vmean)")
    # R1 asymmetric reply search: reshape the priors at nodes where the opponent is to move (all off by default)
    ap.add_argument("--popp", type=float, default=1.0,
                    help="policy temperature at the opponent's nodes, p^(1/T) renormalised (1.0 = off; > 1 = flatter)")
    ap.add_argument("--pmix-opp", type=float, default=0.0,
                    help="mix this share of uniform into the opponent's priors (0 = off)")
    ap.add_argument("--pq-opp", type=float, default=0.0,
                    help="mix this share of softmax(Q head / --pq-temp) into the opponent's priors (0 = off)")
    ap.add_argument("--pq-temp", type=float, default=0.1, help="--pq-opp: softmax temperature on the Q head's values")
    ap.add_argument("--ext-worse", type=float, default=0.0,
                    help="extend when the most-visited root move's Q is below -this, i.e. we are worse (0 = off)")
    ap.add_argument("--ens2", default="", help="a second evaluator checkpoint: Q and value averaged with --ckpt's (off)")
    ap.add_argument("--ens-pol", default="mean", choices=("mean", "first"),
                    help="--ens2: priors = the two nets' mean log-probability (mean) or --ckpt's alone (first)")
    ap.add_argument("--opp-think", type=float, default=0.0,
                    help="when the opponent's last move took >= this x the median of its previous moves, take "
                         "(1 + --opp-mult) x our time on this move (0 = off)")
    ap.add_argument("--opp-mult", type=float, default=1.0, help="--opp-think: the extra share of the move's time")
    ap.add_argument("--contempt", type=float, default=0.0,
                    help="a draw in the tree is worth -this to us (0 = off; < 0 = draw-seeking; |c| <= 0.5)")
    ap.add_argument("--defend", type=float, default=0.0,
                    help="defence mode: on when our previous move's value is below -this, off above -(--def-off) (0 = off)")
    ap.add_argument("--def-off", type=float, default=-1.0, help="--defend: leave defence above -this (< 0: --defend / 2)")
    ap.add_argument("--def-contempt", type=float, default=None, help="--defend: the contempt while defending (default: --contempt)")
    ap.add_argument("--def-popp", type=float, default=1.0, help="--defend: --popp while defending (1.0 = the net's priors)")
    ap.add_argument("--opp-net", default="", help="the SF-reply model: its priors at the opponent's nodes (off)")
    ap.add_argument("--opp-w", type=float, default=1.0,
                    help="--opp-net: weight of its log-priors in the geometric mix with ours (1.0 = its priors alone)")
    ap.add_argument("--def-mult", type=float, default=0.0,
                    help="--defend: extend a defending move by this x its time while its Q stays below -(--def-off) (0 = off)")
    ap.add_argument("--convert", type=float, default=0.0,
                    help="conversion mode (V10 C1): on when our previous move's value is above this, off below --conv-off (0 = off)")
    ap.add_argument("--conv-off", type=float, default=-1.0, help="--convert: leave conversion below this (< 0: --convert / 2)")
    ap.add_argument("--conv-contempt", type=float, default=0.15,
                    help="--convert: the contempt while converting (> 0 = a draw in the tree is bad for us)")
    ap.add_argument("--conv-popp", type=float, default=1.0, help="--convert: --popp while converting (1.0 = the net's priors)")
    ap.add_argument("--pess", type=float, default=0.0,
                    help="V10 A2: at our nodes, Q = (1 - this) mean + this x (-the opponent's best visited reply) in selection (0 = off)")
    ap.add_argument("--def-pess", type=float, default=0.0, help="--defend: --pess while defending (0 = off)")
    ap.add_argument("--overlap", action="store_true",
                    help="V10 D1: two batches in flight (the next is selected while the GPU evaluates one; off)")
    ap.add_argument("--conv-kappa", type=float, default=0.0,
                    help="--convert: while converting, values drop by this x P(draw) from our side (needs the wdl head; 0 = off)")
    ap.add_argument("--oracle-sf", default="",
                    help="CEILING MEASUREMENT ONLY: a helper Stockfish binary re-ranks the top root moves after the search ('' = off)")
    ap.add_argument("--oracle-depth", type=int, default=16, help="--oracle-sf: its depth")
    ap.add_argument("--oracle-k", type=int, default=3, help="--oracle-sf: root moves it scores (most visited first)")
    ap.add_argument("--oracle-cpus", default="12-15", help="--oracle-sf: its taskset CPU list (its thread count)")
    ap.add_argument("--oracle-margin", type=float, default=50, help="--oracle-sf: cp SF must prefer another move by")
    ap.add_argument("--draw-kappa", type=float, default=0.0,
                    help="V10 A6: values rise by this x P(draw) from our side, always (needs the wdl head and --contempt -this; 0 = off)")
    ap.add_argument("--shell", type=float, default=0.0,
                    help="A1 Q-head reply shell: flag the pick when its search Q is >= this above its shell value (0 = off)")
    ap.add_argument("--shell-k", type=int, default=3, help="--shell: root moves checked (most visited first)")
    ap.add_argument("--shell-m", type=int, default=4, help="--shell: opponent replies per move (best by its Q head)")
    ap.add_argument("--shell-mult", type=float, default=1.0, help="--shell: extend a flagged move by this x its time (0 = no extension)")
    ap.add_argument("--shell-veto", type=float, default=0.0,
                    help="--shell: replace a pick still flagged after the search by an unflagged move within this Q (0 = off)")
    ap.add_argument("--shell-gate", type=float, default=None, help="--shell: only while the pick's Q is below this (default: always)")
    ap.add_argument("--refuter", default="", help="A7: refuter checkpoint (a7_refuter.py); its flagged replies join --shell's")
    ap.add_argument("--ref-thr", type=float, default=0.5, help="--refuter: flag replies with danger probability >= this")
    ap.add_argument("--ref-m", type=int, default=2, help="--refuter: at most this many flagged replies per candidate")
    ap.add_argument("--press", type=float, default=0.0, help="C2 pressure selection: root moves within this Q of the pick compete (0 = off)")
    ap.add_argument("--press-delta", type=float, default=0.08, help="--press: SF replies within this Q of its best count as holding")
    ap.add_argument("--press-min", type=float, default=0.2, help="--press: candidates need >= this x the pick's visits")
    ap.add_argument("--press-nmin", type=int, default=16, help="--press: replies with >= this many visits use the search Q, else the Q head")
    ap.add_argument("--press-gate", type=float, default=-0.05, help="--press: only while the pick's Q is >= this")
    ap.add_argument("--press-margin", type=int, default=1, help="--press: switch only for >= this many fewer holding replies")
    a = ap.parse_args()
    assert bool(a.ckpt) != bool(a.bt4), "exactly one of --ckpt / --bt4"
    a.depth = 0
    device = torch.device(a.device)
    eng = PuctRS(load(a.ckpt, device) if a.ckpt else None, device, sims=a.sims, batch=a.batch, cpuct=a.cpuct,
                 syzygy=a.syzygy, graphs=not a.eager, reuse=a.reuse, lcb=a.lcb, smart=a.smart, compile=a.compile,
                 compile_buckets=tuple(int(x) for x in a.compile_buckets.split(",") if x),
                 leaf=a.leaf, ptemp=a.ptemp, tb_tree=a.tb_tree, nncache=a.nncache, ext=a.ext, ext_mult=a.ext_mult,
                 bt4=a.bt4, q0=a.q0, fpu=a.fpu, nodes_total=a.nodes_total, rep=a.rep, topk=a.topk,
                 keep_special=a.keep_special, cpuct_base=a.cpuct_base, cpuct_factor=a.cpuct_factor,
                 collide=a.collide, bestq=a.bestq, ext_dis=a.ext_dis, ext_share=a.ext_share, ext_drop=a.ext_drop,
                 vmean=a.vmean, fpu_lc0=a.fpu_lc0, popp=a.popp, pmix_opp=a.pmix_opp, pq_opp=a.pq_opp, pq_temp=a.pq_temp,
                 contempt=a.contempt, ext_worse=a.ext_worse,
                 ens2=load(a.ens2, device) if a.ens2 else None, ens_pol=a.ens_pol, defend=a.defend, def_off=a.def_off,
                 def_contempt=a.def_contempt, def_popp=a.def_popp, def_mult=a.def_mult,
                 opp_net=load(a.opp_net, device) if a.opp_net else None, opp_w=a.opp_w,
                 convert=a.convert, conv_off=a.conv_off, conv_contempt=a.conv_contempt, conv_popp=a.conv_popp,
                 conv_kappa=a.conv_kappa, draw_kappa=a.draw_kappa, oracle_sf=a.oracle_sf, oracle_depth=a.oracle_depth,
                 oracle_k=a.oracle_k, oracle_cpus=a.oracle_cpus, oracle_margin=a.oracle_margin, overlap=a.overlap, pess=a.pess, def_pess=a.def_pess, shell=a.shell, shell_k=a.shell_k, shell_m=a.shell_m, shell_mult=a.shell_mult, shell_veto=a.shell_veto,
                 shell_gate=a.shell_gate, refuter=a.refuter, ref_thr=a.ref_thr, ref_m=a.ref_m, press=a.press,
                 press_delta=a.press_delta, press_min=a.press_min, press_nmin=a.press_nmin, press_gate=a.press_gate,
                 press_margin=a.press_margin)
    try:
        uci_loop(eng, a, "PUCT-RS")
    finally:
        eng.close()


if __name__ == "__main__":
    main()

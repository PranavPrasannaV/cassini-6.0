
"""
MARS: Mamba Adversarial Recurrent Search (Cassini v4).

A learned best-first Gumbel search in place of MCTS or alpha-beta. Each node is evaluated by an O(1) recurrent
`step()` of the Search Mamba, which carries SSM state down the line without re-encoding the board; the heavy
Eval Mamba runs only at the root and at periodic re-anchor points.

Per move:
  1. Eval Mamba at the root: policy prior, value, per-move action value, uncertainty (which sets the
     simulation budget).
  2. Gumbel top-k picks at most m_root candidate root moves.
  3. Sequential halving splits the budget across candidates. Each simulation is a stochastic
     principal-variation rollout driven by the Search Mamba's continuation head, re-anchored to the
     Eval Mamba every k plies, with a captures/checks quiescence at the leaf.
  4. An MCGS transposition table shares position values across rollouts.
  5. Negamax backup to each candidate's edge; pick the Gumbel-improved best.

Rules, legality, transitions, terminals and Syzygy come from python-chess and are exact. The model only makes
per-node evaluation cheap, and re-anchoring bounds its value drift. The Search Mamba is causal, so `step()` on
the append-only `board + moves` stream is exact; the same would not hold for the board-snapshot Eval Mamba.
"""

import math
import numpy as np
import torch
import chess

from encoding import encoder, ACTION_SPACE
from mcgs import TranspositionTable, zobrist_key


def _gumbel(n):
    u = np.random.uniform(1e-9, 1.0, size=n)
    return -np.log(-np.log(u))


# encode_move builds a uci() string and does a dict lookup per call; rollouts repeat the same moves constantly
_ENC_CACHE = {}


def _enc_move(move):
    key = move.uci()
    v = _ENC_CACHE.get(key)
    if v is None:
        v = encoder.encode_move(move)
        _ENC_CACHE[key] = v
    return v


# Inference encodings must match training:
# (1) The nets never saw move-history tokens (training FENs had no move stack) and history tokens shift the
#     Eval's value, so always encode from a board without history.
# (2) The Search Mamba was primed on boards right-padded to SM_PRIME_LEN, with move tokens after the pads
#     (the DynamicsDataset layout). Priming unpadded inflates value drift (see fidelity_study.py), so every
#     prime reproduces the padded layout.
SM_PRIME_LEN = 160

# Printed at init so a log shows which search version ran; bump on any grounding or veto change.
MARS_VERSION = "grounding-v11 (v10 + TT-reuse + asymmetric-depth) [MARS-Omega]"

# Material values for the grounding material-swing term (see _ground_candidates).
_MAT_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
            chess.ROOK: 5, chess.QUEEN: 9}


def _side_mat(board, color):
    """Total non-king material for `color`, in pawns."""
    return sum(v * len(board.pieces(pt, color)) for pt, v in _MAT_VAL.items())


def _mat_diff(board, color):
    """Material balance (our minus theirs) for `color`, in pawns."""
    return _side_mat(board, color) - _side_mat(board, not color)


def _bare_regime(board):
    """True when one side is nearly bare (<= 3 points) and the gap is >= 5.

    The Eval Mamba is out of distribution here and can invert (it reads KQvK as losing for the queen side):
    Lichess games resign before such positions arise. Grounding in this regime comes from rules (material,
    terminals, 50-move decay), not the eval."""
    us, them = _side_mat(board, board.turn), _side_mat(board, not board.turn)
    return (them <= 3 and us - them >= 5) or (us <= 3 and them - us >= 5)


def _enc_infer(board):
    """Board encoding for ANY net input: history-free, like the training data."""
    return encoder.encode_board(board.copy(stack=False) if board.move_stack else board)


def _pad_prime(enc):
    """Right-pad one encoding to the Search-Mamba training prime width."""
    out = np.zeros(max(SM_PRIME_LEN, len(enc)), dtype=np.int64)
    out[:len(enc)] = enc
    return out


class MARS:
    def __init__(self, eval_model, search_model, navigator=None,
                 sim_budget=64, m_root=16, k_anchor=4, depth_cap=12,
                 rollout_temp=0.6, q_scale=4.0, use_tablebase=True,
                 quiescence=True, q_max=8, contempt=0.0,
                 adaptive_sims=True, sim_bounds=(32, 64, 128),
                 unc_bounds=(0.3, 0.6), tie_threshold=0.10,
                 add_root_noise=False, dirichlet_alpha=0.3, dirichlet_eps=0.25,
                 batched=False, use_tt=True,
                 policy_guided=True, policy_top_k=8, mate_ply_discount=0.02,
                 compile_step=False, fast_rollouts=True, root_ground=0.5,
                 root_ground_veto=0.25,
                 eval_cache=True, unc_weight=0.0, unc_floor=0.25,
                 completed_q=False, minimax_leaf=0,
                 draw_contempt=0.0, win_mat_gate=2,
                 av_qinit=False, lcb_c=0.0, det_gumbel=False,
                 tt_reuse=False, soft_depth=0, batched_det_gumbel=False):
        self.eval_model = eval_model
        self.search_model = search_model
        # With a material-residual SearchMamba (mat_scale > 0) the step value is only the positional residual;
        # the exact material term is added back from the real board. 0 = full-value head.
        self.mat_scale = float(getattr(search_model, "mat_scale", 0.0) or 0.0)
        # tt_reuse: keep the transposition table across the moves of a game, so a search starts from the last
        #   move's rollout values. Cleared when the root's halfmove clock is 0 (an irreversible move changed
        #   the repetition context) and at a size cap.
        # soft_depth: asymmetric rollout depth. A quiet line is leaf-evaluated at this soft cap; a forcing line
        #   (side to move in check, or a capture on the previous ply) runs on to depth_cap.
        self.tt_reuse = bool(tt_reuse)
        self.soft_depth = int(soft_depth)
        self._game_tt = None
        self.navigator = navigator
        self.sim_budget = sim_budget
        self.m_root = m_root
        self.k_anchor = k_anchor
        self.depth_cap = depth_cap
        self.rollout_temp = rollout_temp
        self.q_scale = q_scale
        self.use_tablebase = use_tablebase
        self.quiescence = quiescence
        self.q_max = q_max
        self.contempt = contempt
        self.adaptive_sims = adaptive_sims
        self.sim_bounds = sim_bounds
        self.unc_bounds = unc_bounds
        self.tie_threshold = tie_threshold
        self.add_root_noise = add_root_noise
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        # batched: run_search uses the lockstep batched rollout. use_tt=False disables the MCGS
        # transposition table (its cross-rollout cutoffs differ slightly between sequential and batched order).
        self.batched = batched
        self.use_tt = use_tt
        # policy_guided: skip full legal-move generation by checking the top-k continuation moves with
        # is_legal(); falls back to the full list. Every returned move is legality-checked.
        self.policy_guided = policy_guided
        self.policy_top_k = policy_top_k
        # root_ground: blend weight lambda in q_used = (1-lambda)*q_rollout + lambda*q_grounded, where
        # q_grounded is a real Eval Mamba value of each candidate's child board with the opponent's forcing
        # replies resolved (exact mates included). Comparing candidates on imagined Search Mamba values alone
        # misses one-ply blunders (hung pieces, mate-in-one allowed); one batched Eval call per move catches
        # them. 0 disables.
        self.root_ground = float(root_ground)
        # root_ground_veto: the blend alone lets hung pieces through in cluttered positions, where a -0.5 ground
        # averages to -0.25, about the rollout noise. Candidates grounding more than this margin below the
        # best are removed before any rollout budget is spent (moves allowing mate-in-one are removed whenever
        # an alternative exists). <= 0 disables the veto; the blend still applies.
        self.root_ground_veto = float(root_ground_veto)
        # Terminal mates score +-(1 - eps*ply) rather than +-1, so the backup prefers faster mates and slower
        # losses instead of shuffling in won positions until a draw rule ends the game. Applied to leaf
        # returns only; the TT stores per-ply path values.
        self.mate_ply_discount = mate_ply_discount
        # eval_cache: memoize Eval values by history-free encoding for the whole game. This move's chosen
        # child is the next root and grounding re-evaluates overlapping positions. The net is frozen, so a
        # hit differs from a fresh forward only by cross-batch last-bit cuBLAS jitter.
        self._eval_cache = {} if eval_cache else None
        self._eval_cache_cap = 400_000
        # unc_weight: uncertainty-weighted backups (as in KataGo). Each leaf backs up with weight
        # (1 - unc_weight*uncertainty), floored at unc_floor. 0 gives every weight exactly 1.0.
        self.unc_weight = float(unc_weight)
        self.unc_floor = float(unc_floor)
        # completed_q: a candidate with few rollout visits leans on its ground value, shifting toward the
        # rollout mean as visits grow (Gumbel completed-Q).
        self.completed_q = bool(completed_q)
        # minimax_leaf: replace the one-ply stand-pat leaf with an N-ply alpha-beta over forcing moves, with a
        # real eval at the horizon. Runs per leaf, unbatched, so it is slower. 0 disables.
        self.minimax_leaf = int(minimax_leaf)
        # Draw avoidance. The anti-shuffle and draw-prune logic keys on v0 > 0.15, and a damped eval can read
        # ~0 while a piece up, so the engine repeats into a draw.
        # win_mat_gate: a material lead of at least this many pawns also counts as winning, even if the eval
        #   underrates it. 0 disables.
        # draw_contempt: when not losing, ground draw-completing moves at -draw_contempt so the engine plays
        #   on in equal positions. Stays 0 when losing so defensive perpetuals are kept.
        self.win_mat_gate = int(win_mat_gate)
        self.draw_contempt = float(draw_contempt)
        # av_qinit: seed each candidate's Q from the action_value head (root perspective, like qmap's
        #   -v_after) so low-visit candidates rank by a value estimate rather than 0.
        # lcb_c: risk-averse selection; subtract c*std/sqrt(n) of a candidate's own rollout values (their
        #   spread, not the net's uncertainty) so one lucky rollout cannot win. 0 disables.
        # det_gumbel: drop the root Gumbel exploration noise, so it cannot exclude the best move; also
        #   removes gmap from the halving score.
        self.av_qinit = bool(av_qinit)
        self.lcb_c = float(lcb_c)
        self.det_gumbel = bool(det_gumbel)
        # Kept separate from det_gumbel: the batched path always sampled root noise regardless of det_gumbel,
        # and every published match ran that way. This flag (default off, batched path unchanged) turns the
        # noise off there.
        self.batched_det_gumbel = bool(batched_det_gumbel)
        self.device = next(eval_model.parameters()).device
        # The SM step is cheap in FLOPs but launch-bound (dozens of tiny kernels per layer), which CUDA graphs
        # (mode="reduce-overhead") address. Same math; opt-in.
        self._sm_step = search_model.backbone.step if search_model is not None else None
        if compile_step and search_model is not None:
            try:
                _raw = torch.compile(search_model.backbone.step,
                                     mode="reduce-overhead")

                def _graph_safe_step(token_id=None, cache=None, **kw):
                    # CUDA graphs reuse output buffers between replays, but the cache chains (step k's outputs
                    # are step k+1's inputs), so copy everything out of the graph pool. One _foreach op
                    # instead of a .clone() per tensor, which would bring the launch overhead back.
                    h, c = _raw(token_id=token_id, cache=cache, **kw)
                    flat = [h] + [t for ab in c for t in ab]
                    outs = torch._foreach_mul(flat, 1.0)
                    return outs[0], [(outs[1 + 2 * i], outs[2 + 2 * i])
                                     for i in range(len(c))]

                self._sm_step = _graph_safe_step
                print("[mars] compile_step: SM step -> CUDA graphs (reduce-overhead)")
            except Exception as e:               # pragma: no cover
                print(f"[mars] compile_step unavailable ({e}); eager step")
        # Numba (fastchess) rollout path: same search, much cheaper per-ply board ops than python-chess. Used
        # only when quiescence is off (the fast path stands pat at leaves) and after a runtime encoding check
        # against the python path (see _fc_boards_for).
        self._fc = None
        self._fc_verified = False
        if fast_rollouts:
            try:
                import fastchess as _fc_mod
                if getattr(_fc_mod, "_MOVE_TOKEN", None) is None:
                    _fc_mod.build_move_token_map(encoder)   # one-time token map
                self._fc = _fc_mod
            except Exception as e:
                print(f"[mars] fastchess unavailable ({e}); python-chess rollouts")
        # counters for speed_bench and diagnostics; never read by the search; reset in run_search()
        self.stats = {"sm_steps": 0, "anchors": 0, "eval_positions": 0,
                      "rollouts": 0, "rollout_plies": 0}
        print(f"[mars] {MARS_VERSION} | root_ground={self.root_ground} "
              f"veto={self.root_ground_veto} k_anchor={self.k_anchor} "
              f"quiescence={self.quiescence} batched={self.batched} "
              f"sims={self.sim_budget} | evalcache={self._eval_cache is not None} "
              f"unc_w={self.unc_weight} completedQ={self.completed_q} "
              f"minimax_leaf={self.minimax_leaf} "
              f"win_mat_gate={self.win_mat_gate} draw_contempt={self.draw_contempt} "
              f"av_qinit={self.av_qinit} lcb_c={self.lcb_c} det_gumbel={self.det_gumbel} "
              f"batched_det_gumbel={self.batched_det_gumbel} "
              f"tt_reuse={self.tt_reuse} soft_depth={self.soft_depth} "
              f"depth_cap={self.depth_cap}")

    @torch.no_grad()
    def _eval_root(self, board):
        enc = _enc_infer(board)
        x = torch.tensor([enc], dtype=torch.long, device=self.device)
        out = self.eval_model(x, return_dict=True)
        policy = torch.softmax(out["policy"][0], -1).cpu().numpy()
        wdl = out["wdl"][0].cpu().numpy()
        av = out["action_value"][0].cpu().numpy() if "action_value" in out else None
        unc = float(out["uncertainty"][0, 0]) if "uncertainty" in out else 0.5
        return enc, policy, wdl, av, unc

    def _value_from_wdl(self, wdl):
        v = float(wdl[0] - wdl[2]) + self.contempt * float(wdl[1])
        return max(-1.0, min(1.0, v))

    @torch.no_grad()
    def _eval_forward(self, encodings, sub=128):
        """Eval forward over `sub`-row chunks; returns (values, uncertainties) and counts the evals."""
        self.stats["eval_positions"] += len(encodings)
        maxlen = max(len(e) for e in encodings)
        arr = np.zeros((len(encodings), maxlen), dtype=np.int64)
        for i, e in enumerate(encodings):
            arr[i, :len(e)] = e
        vals, uncs = [], []
        for s in range(0, len(encodings), sub):
            x = torch.from_numpy(arr[s:s + sub]).to(self.device)
            out = self.eval_model(x, return_dict=True)
            wdl = out["wdl"].cpu().numpy()
            vals.extend(self._value_from_wdl(w) for w in wdl)
            if "uncertainty" in out:
                u = out["uncertainty"].cpu().numpy().reshape(-1)
                uncs.extend(float(x) for x in u)
            else:
                uncs.extend(0.0 for _ in wdl)
        return vals, uncs

    @torch.no_grad()
    def _batch_values(self, encodings, sub=128, want_unc=False):
        """Side-to-move Eval values for a list of encodings, through the eval cache.

        Returns the values, or (values, uncertainties) when want_unc. Only cache misses run on the GPU."""
        if not encodings:
            return ([], []) if want_unc else []
        if self._eval_cache is None:
            vals, uncs = self._eval_forward(encodings, sub)
            return (vals, uncs) if want_unc else vals
        keys = [np.asarray(e, dtype=np.int64).tobytes() for e in encodings]
        cached = [self._eval_cache.get(k) for k in keys]
        miss = [i for i, c in enumerate(cached) if c is None]
        if miss:
            mv, mu = self._eval_forward([encodings[i] for i in miss], sub)
            room = self._eval_cache_cap - len(self._eval_cache)
            for j, i in enumerate(miss):
                cached[i] = (mv[j], mu[j])
                if j < room:
                    self._eval_cache[keys[i]] = (mv[j], mu[j])
        vals = [c[0] for c in cached]
        if want_unc:
            return vals, [c[1] for c in cached]
        return vals

    @torch.no_grad()
    def _prime_batched(self, padded, sub=64):
        """Search Mamba prime over a (B, L) batch, in chunks of `sub` rows.

        The prime uses the PyTorch scan (return_state bypasses the Triton kernel), which is memory-heavy at
        large B. Rows are independent, so chunking gives the same result as one call."""
        sm = self.search_model
        if padded.shape[0] <= sub:
            return sm.prime_board(padded)
        hs, layers = [], None
        for s in range(0, padded.shape[0], sub):
            h, c = sm.prime_board(padded[s:s + sub])
            hs.append(h)
            if layers is None:
                layers = [[ch, cd] for (ch, cd) in c]
            else:
                for L, (ch, cd) in enumerate(c):
                    layers[L][0] = torch.cat([layers[L][0], ch], 0)
                    layers[L][1] = torch.cat([layers[L][1], cd], 0)
        return torch.cat(hs, 0), [(a, b) for a, b in layers]

    def _fresh_tt(self, board):
        """Per-move TT, or the persistent cross-move table when tt_reuse is on.

        Values are keyed by position hash, so no re-rooting is needed. The table is cleared after irreversible
        moves (halfmove clock 0, so the repetition context changed) and at a size cap."""
        if not self.tt_reuse:
            return TranspositionTable()
        if (self._game_tt is None or board.halfmove_clock == 0
                or len(self._game_tt.t) > 3_000_000):
            self._game_tt = TranspositionTable()
        return self._game_tt

    def _anchor_value(self, board):
        return self._batch_values([_enc_infer(board)])[0]

    def _minimax_leaf(self, board, depth):
        """Alpha-beta over forcing moves (captures, checks) at a rollout leaf, with a real Eval at the horizon.

        Returns the side-to-move value. Unbatched; enabled by minimax_leaf."""
        return self._ab_forcing(board, depth, -1.0e9, 1.0e9)

    def _ab_forcing(self, board, depth, alpha, beta):
        stand = self._anchor_value(board)          # real eval, side-to-move
        if depth <= 0:
            return stand
        forcing = [m for m in board.legal_moves
                   if board.is_capture(m) or board.gives_check(m)]
        if not forcing or stand >= beta:
            return stand
        best = stand                               # stand-pat is always an option
        if best > alpha:
            alpha = best
        for m in forcing[:self.q_max]:
            board.push(m)
            tv = self._terminal_value(board)
            score = -tv if tv is not None else \
                -self._ab_forcing(board, depth - 1, -beta, -alpha)
            board.pop()
            if score > best:
                best = score
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
        return best

    def _leaf_value(self, board):
        """(value, backup_weight) at the rollout depth cap.

        The forcing-move alpha-beta when minimax_leaf is set, else stand-pat/quiescence with the uncertainty
        weight (exactly 1.0 when unc_weight == 0)."""
        if self.minimax_leaf > 0:
            return self._minimax_leaf(board, self.minimax_leaf), 1.0
        if self.unc_weight > 0:
            sv, su = self._batch_values([_enc_infer(board)], want_unc=True)
            w = max(self.unc_floor, 1.0 - self.unc_weight * su[0])
            return self._quiescence(board, sv[0]), w
        return self._quiescence(board, self._anchor_value(board)), 1.0

    def _quiescence(self, board, static_value):
        """One-ply captures/checks search to catch hanging pieces (not alpha-beta)."""
        if not self.quiescence:
            return static_value
        forcing = [m for m in board.legal_moves
                   if board.is_capture(m) or board.gives_check(m)]
        if not forcing:
            return static_value
        encs = []
        for m in forcing[:self.q_max]:
            board.push(m)
            encs.append(_enc_infer(board))
            board.pop()
        child_vals = self._batch_values(encs)        # opponent-perspective
        best_gain = max(-v for v in child_vals)       # our perspective after the capture
        return max(static_value, best_gain)           # stand-pat vs best forcing

    def _quiescence_batch(self, boards_list, static_vals):
        """_quiescence over many boards with one chunked Eval call instead of a tiny forward per leaf.

        Same formula per board (stand-pat vs best forcing reply)."""
        if not self.quiescence or not boards_list:
            return list(static_vals)
        all_encs, spans = [], []
        for b in boards_list:
            forcing = [m for m in b.legal_moves
                       if b.is_capture(m) or b.gives_check(m)][: self.q_max]
            s = len(all_encs)
            for m in forcing:
                b.push(m)
                all_encs.append(_enc_infer(b))
                b.pop()
            spans.append((s, len(all_encs)))
        if not all_encs:
            return list(static_vals)
        vals = self._batch_values(all_encs)
        out = []
        for (s, e), sv in zip(spans, static_vals):
            gains = [-v for v in vals[s:e]]
            out.append(max(sv, max(gains)) if gains else sv)
        return out

    @torch.no_grad()
    def _ground_candidates(self, board, cand, rules_value=False):
        """Ground every root candidate with real evals.

        Runs the Eval Mamba on each actual child board, resolves the opponent's forcing replies (all captures
        and checks, no q_max cut at the root) with real evals, and detects checkmates exactly. Runs whatever
        self.quiescence says: this is root tactical safety, not a leaf policy. Costs two chunked Eval calls
        per move, independent of sim_budget.

        Children are full-history copies (unlike rollouts) so the terminal check sees the game's repetitions;
        otherwise a perpetual-check candidate looks like an ordinary check. A repetition-completing candidate
        grounds at exactly 0.0, avoided when winning and sought when losing. _enc_infer drops the history for
        the encoding.

        Returns (ground, meta): ground = {move: root-perspective value}; meta = {move: {"draw": leads to a
        claimable draw within the grounding horizon (1 ply, or 2 for check lines), "rep2": the child position
        already occurred in the game, "mat": worst-case material}}. The caller uses meta to prune draw lines
        and penalize revisits when winning."""
        us = board.turn                    # the mover being graded
        childs, meta = [], []
        for a in cand:
            b2 = board.copy()              # keep history for repetition/50-move
            b2.push(a)
            childs.append(b2)
            # "mat": worst-case material balance (ours, in pawns) over the child and its forcing replies, a
            # small SEE on real boards. In clearly won positions the eval saturates with or without our
            # queen; this term keeps the grounding discriminating.
            meta.append({"draw": False, "rep2": b2.is_repetition(2),
                         "mat": _mat_diff(b2, us)})
        vals = [None] * len(cand)          # child-STM (opponent) perspective
        static_idx, all_encs, spans, mated, tdraws, inchk = [], [], [], [], [], []
        for i, b2 in enumerate(childs):
            tv = self._terminal_value(b2)
            if tv is not None:             # candidate mates/stalemates/draws
                vals[i] = tv
                meta[i]["draw"] = (tv == 0.0)
                continue
            s = len(all_encs)
            mate, tdraw = False, False
            check = b2.is_check()
            # In check there is no stand-pat and evasions are few, so enumerate them all: the drawing evasion
            # in a perpetual is neither a capture nor a check.
            forcing = (list(b2.legal_moves) if check else
                       [m for m in b2.legal_moves
                        if b2.is_capture(m) or b2.gives_check(m)])
            for m in forcing:
                b2.push(m)
                if b2.is_checkmate():      # opponent mates in one: exact, done
                    mate = True
                    b2.pop()
                    break
                meta[i]["mat"] = min(meta[i]["mat"], _mat_diff(b2, us))
                if (b2.is_insufficient_material() or b2.halfmove_clock >= 100
                        or b2.is_repetition(3)):
                    tdraw = True           # opponent can claim a draw here
                    b2.pop()
                    continue
                all_encs.append(_enc_infer(b2))
                b2.pop()
            static_idx.append(i)
            spans.append((s, len(all_encs)))
            mated.append(mate)
            tdraws.append(tdraw)
            inchk.append(check)
        if static_idx and rules_value:
            # Bare-king regime: the eval can invert here (see _bare_regime), so value from rules instead:
            # worst-case material (already a small SEE over the forcing replies) and exact mates/draws.
            # No eval calls.
            for j, i in enumerate(static_idx):
                if mated[j]:
                    vals[i] = 1.0          # opponent perspective: it wins
                    continue
                v = max(-0.95, min(0.95, -0.06 * meta[i]["mat"]))  # opp persp
                if tdraws[j]:
                    v = max(v, 0.0)                  # opponent can take the draw
                    if v <= 1e-9:
                        meta[i]["draw"] = True
                vals[i] = v
        elif static_idx:
            statics = self._batch_values([_enc_infer(childs[i]) for i in static_idx])
            replies = self._batch_values(all_encs)
            for j, i in enumerate(static_idx):
                if mated[j]:
                    vals[i] = 1.0          # opponent perspective: it wins
                    continue
                s, e = spans[j]
                gains = [-v for v in replies[s:e]]   # opponent's view after its reply
                if tdraws[j]:
                    gains.append(0.0)                # ... or it takes the draw
                # in check: no stand-pat, the evasion list is exhaustive
                pool = gains if (inchk[j] and gains) else [statics[j]] + gains
                vals[i] = max(pool)
                if tdraws[j] and vals[i] <= 1e-9:
                    meta[i]["draw"] = True           # draw is opponent's best
        # 50-move decay: a won position with a rising halfmove clock is worth less, and at 100 halfmoves it is a
        # draw. Scaling each non-terminal ground by (1 - clock/100) gives a plateaued eval a progress gradient:
        # quiet moves inherit the clock and decay toward 0, while a capture or pawn push resets it. The losing
        # side, symmetrically, prefers running the clock.
        ground = {}
        for a, b2, v in zip(cand, childs, vals):
            g = -float(v)
            if abs(g) < 0.999:                 # never decay exact mates
                g *= max(0.2, 1.0 - b2.halfmove_clock / 100.0)
            ground[a] = g
        return ground, {a: m for a, m in zip(cand, meta)}

    def _terminal_value(self, board):
        o = board.outcome(claim_draw=True)
        if o is None:
            return None
        if o.winner is None:
            return 0.0
        return 1.0 if o.winner == board.turn else -1.0

    def _cheap_terminal(self, board):
        """Draw checks that need no legal-move generation: insufficient material, fifty-move, threefold.

        Returns 0.0 or None. Mate and stalemate show up in _select_move as an empty legal list. Threefold needs
        at least 8 reversible plies, so the stack scan is skipped below that."""
        if board.is_insufficient_material():
            return 0.0
        if board.halfmove_clock >= 100:               # fifty-move rule
            return 0.0
        if board.halfmove_clock >= 8 and board.is_repetition(3):
            return 0.0
        return None

    @torch.no_grad()
    def _tablebase_value(self, board):
        if not self.use_tablebase:
            return None
        try:
            from tablebase import can_probe, get_tablebase_wdl_probs
        except Exception:
            return None
        if not can_probe(board):
            return None
        w = get_tablebase_wdl_probs(board)
        return None if w is None else self._value_from_wdl(w)

    @staticmethod
    def _clone_cache(cache):
        return [(h.clone(), d.clone()) for (h, d) in cache]

    def _priors_to_move(self, board, cont_logits, legal=None):
        """Sample a legal move from the continuation logits. Pass `legal` to skip regenerating the move list."""
        if legal is None:
            legal = list(board.legal_moves)
        if not legal:
            return None
        ids, idxs = [], []
        for i, m in enumerate(legal):
            mid = _enc_move(m)
            if mid is not None and mid < cont_logits.shape[0]:
                ids.append(mid)
                idxs.append(i)
        if not ids:
            return legal[0]
        logits = cont_logits[ids].float().cpu().numpy()
        if self.rollout_temp <= 1e-3:
            return legal[idxs[int(logits.argmax())]]
        logits = logits / self.rollout_temp
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        return legal[idxs[int(np.random.choice(len(ids), p=p))]]

    def _select_move(self, board, cont_logits):
        """Pick the rollout move.

        With policy_guided, try the top-k continuation moves with the cheap board.is_legal(), skipping full
        legal-move generation when one is legal (usual with a trained net). Otherwise enumerate, which also
        detects mate and stalemate.

        Returns (move, had_legal): move is None only when there is no legal move; had_legal says whether full
        enumeration ran."""
        if self.policy_guided:
            ln = cont_logits.float().cpu().numpy()
            k = min(self.policy_top_k, ln.shape[0])
            top = np.argpartition(ln, -k)[-k:]
            top = top[np.argsort(ln[top])[::-1]]        # highest policy first
            cand = []
            for mid in top:
                mv = encoder.decode_move(int(mid))
                if mv is not None and board.is_legal(mv):
                    if self.rollout_temp <= 1e-3:
                        return mv, False                # greedy: highest legal
                    cand.append((mv, float(ln[mid])))
            if cand:                                    # stochastic over legal top-k
                lg = np.array([c[1] for c in cand]) / self.rollout_temp
                lg -= lg.max(); pr = np.exp(lg); pr /= pr.sum()
                return cand[int(np.random.choice(len(cand), p=pr))][0], False
        # full enumeration; also detects mate/stalemate
        legal = list(board.legal_moves)
        if not legal:
            return None, True
        return self._priors_to_move(board, cont_logits, legal), True

    @torch.no_grad()
    def _rollout(self, board, cache, cont_logits, tt):
        """
        Roll out one stochastic principal variation from `board` (a copy owned by the caller), whose Search
        Mamba `cache` matches it and whose `cont_logits` are the side-to-move priors. Returns (value, weight):
        the negamax value of the line from `board`'s side-to-move perspective, and the leaf's backup weight.
        """
        ply = 0
        leaf = None
        leaf_w = 1.0                                    # backup weight (1.0 = certain)
        path = []                                       # (key, value) visited this rollout
        self.stats["rollouts"] += 1
        while True:
            # draw-only terminal check; _select_move's fallback detects mate/stalemate
            dv = self._cheap_terminal(board)
            if dv is not None:
                leaf = dv; break
            tb = self._tablebase_value(board)
            if tb is not None:
                leaf = tb; break
            if ply > 0 and tt is not None:
                hit = tt.get_value(zobrist_key(board))
                if hit is not None:                    # transposition cutoff (MCGS)
                    leaf = hit; break
            if ply >= self.depth_cap:
                leaf, leaf_w = self._leaf_value(board); break

            move, _had_legal = self._select_move(board, cont_logits)
            if move is None:                           # no legal move -> mate/stalemate
                leaf = (-(1.0 - self.mate_ply_discount * ply)
                        if board.is_check() else 0.0); break
            mid = _enc_move(move)
            board.push(move)
            ply += 1
            self.stats["rollout_plies"] += 1

            if ply % self.k_anchor == 0:               # re-anchor on the real board
                self.stats["anchors"] += 1
                hidden, cache = self.search_model.prime_board(_pad_prime(_enc_infer(board)))
                cont_logits = self.search_model.continuation_head(hidden).squeeze(0)
                val_cur = self._quiescence(board, self._anchor_value(board))
            else:                                      # cheap O(1) step
                self.stats["sm_steps"] += 1
                val_cur, cont_logits, cache = self.search_model.eval_step(cache, mid)
                if self.mat_scale > 0:                 # add exact material to residual
                    val_cur = max(-1.0, min(1.0, val_cur + math.tanh(
                        _mat_diff(board, board.turn) / self.mat_scale)))
            path.append((zobrist_key(board), val_cur))  # TT write deferred

        # Write the TT only after the rollout ends, so the cutoff above fires only on positions an earlier
        # rollout stored. Writing mid-rollout makes every rollout cut itself off at ply 1.
        if tt is not None:
            for k, v in path:
                tt.update(k, v)

        return (leaf if ply % 2 == 0 else -leaf), leaf_w

    # Batched rollouts. _rollout runs one rollout at batch 1, which leaves the GPU idle on launch overhead.
    # _rollout_batch runs B rollouts in lockstep: each Search Mamba step, anchor prime and Eval call covers all
    # B in one GPU call. It mirrors _rollout, and with greedy moves (temp <= 0) and tt=None gives the same
    # result.

    @torch.no_grad()
    def _rollout_batch(self, boards, cache, cont, tt):
        """
        boards: list[chess.Board] owned by the caller, each already past its candidate move.
        cache:  one Search Mamba cache with (B, ...) tensors; row i is rollout i.
        cont:   (B, vocab) continuation logits; row i holds the priors for boards[i]'s side to move.
        Returns (values, weights): per-rollout negamax-signed values and backup weights.
        """
        sm = self.search_model
        B = len(boards)
        device = self.device
        active = [True] * B
        done_val = [0.0] * B          # leaf value (pre-sign)
        done_ply = [0] * B            # plies pushed in that rollout at termination
        done_w = [1.0] * B            # backup weight (1.0 = certain leaf)
        last_cap = [False] * B        # soft_depth: was the previous ply a capture
        paths = [[] for _ in range(B)]
        ply = 0
        self.stats["rollouts"] += B

        def _pad_encs(idxs):
            # pad to the training prime width (160), not the batch max, so the cache layout matches training
            encs = [_enc_infer(boards[i]) for i in idxs]
            L = max(SM_PRIME_LEN, max(len(e) for e in encs))
            arr = np.zeros((len(encs), L), dtype=np.int64)
            for j, e in enumerate(encs):
                arr[j, :len(e)] = e
            return torch.from_numpy(arr).to(device)

        while True:
            # termination checks for active rollouts
            depth_leaves = []
            for i in range(B):
                if not active[i]:
                    continue
                dv = self._cheap_terminal(boards[i])   # draws only (no legal gen)
                if dv is not None:
                    done_val[i] = dv; done_ply[i] = ply; active[i] = False; continue
                tb = self._tablebase_value(boards[i])
                if tb is not None:
                    done_val[i] = tb; done_ply[i] = ply; active[i] = False; continue
                if ply > 0 and tt is not None:
                    hit = tt.get_value(zobrist_key(boards[i]))
                    if hit is not None:
                        done_val[i] = hit; done_ply[i] = ply; active[i] = False; continue
                if ply >= self.depth_cap or (
                        self.soft_depth > 0 and ply >= self.soft_depth
                        and not last_cap[i] and not boards[i].is_check()):
                    depth_leaves.append(i); active[i] = False
            # depth-cap leaves: forcing alpha-beta, else batched stand-pat + quiescence with the uncertainty weight
            if depth_leaves:
                if self.minimax_leaf > 0:
                    for i in depth_leaves:
                        done_val[i] = self._minimax_leaf(boards[i],
                                                         self.minimax_leaf)
                        done_ply[i] = ply
                else:
                    encs = [_enc_infer(boards[i]) for i in depth_leaves]
                    if self.unc_weight > 0:
                        svals, suncs = self._batch_values(encs, want_unc=True)
                    else:
                        svals, suncs = self._batch_values(encs), None
                    qvals = self._quiescence_batch(
                        [boards[i] for i in depth_leaves], svals)
                    for j, i in enumerate(depth_leaves):
                        done_val[i] = qvals[j]
                        done_ply[i] = ply
                        if suncs is not None:
                            done_w[i] = max(self.unc_floor,
                                            1.0 - self.unc_weight * suncs[j])
            if not any(active):
                break

            # pick and push a move in each active rollout
            tokens = [0] * B
            moved = [False] * B
            for i in range(B):
                if not active[i]:
                    continue
                move, _hl = self._select_move(boards[i], cont[i])
                if move is None:                       # no legal move -> mate/stalemate
                    done_val[i] = (-(1.0 - self.mate_ply_discount * ply)
                                   if boards[i].is_check() else 0.0)
                    done_ply[i] = ply; active[i] = False; continue
                mid = _enc_move(move)
                if self.soft_depth > 0:                # forcing-context tracking
                    last_cap[i] = boards[i].is_capture(move)
                boards[i].push(move)
                tokens[i] = int(mid) if mid is not None else 0
                moved[i] = True
            ply += 1
            self.stats["rollout_plies"] += sum(moved)
            if not any(moved):
                break

            # one batched Search Mamba update for all B rows
            if ply % self.k_anchor == 0:
                # re-anchor: re-encode, prime the Search Mamba, value with the Eval
                self.stats["anchors"] += sum(moved)
                padded = _pad_encs(list(range(B)))      # all rows (done ones harmless)
                hidden, cache = self._prime_batched(padded)
                cont = sm.continuation_head(hidden)
                avals = self._batch_values([_enc_infer(boards[i])
                                            for i in range(B)])
                moved_idx = [i for i in range(B) if moved[i]]
                qmoved = self._quiescence_batch([boards[i] for i in moved_idx],
                                                [avals[i] for i in moved_idx])
                for j, i in enumerate(moved_idx):
                    paths[i].append((zobrist_key(boards[i]), qmoved[j]))
            else:
                self.stats["sm_steps"] += sum(moved)
                tok_t = torch.tensor(tokens, dtype=torch.long, device=device)
                hidden, cache = self._sm_step(token_id=tok_t, cache=cache)
                vals = sm.value_from_hidden(hidden)
                cont = sm.continuation_head(hidden)
                vlist = vals.detach().cpu().tolist()
                for i in range(B):
                    if moved[i]:
                        v = float(vlist[i])
                        if self.mat_scale > 0:         # add exact material to residual
                            v = max(-1.0, min(1.0, v + math.tanh(
                                _mat_diff(boards[i], boards[i].turn) / self.mat_scale)))
                        paths[i].append((zobrist_key(boards[i]), v))

        # deferred TT writes, as in _rollout
        if tt is not None:
            for i in range(B):
                for k, v in paths[i]:
                    tt.update(k, v)

        return ([done_val[i] if done_ply[i] % 2 == 0 else -done_val[i]
                 for i in range(B)], done_w)

    def _select_fc_move(self, fb, buf, n, cont_row_np):
        """Pick a rollout move from the n fastchess legal moves in `buf` using one numpy row of continuation
        logits (the caller copies the whole (B, vocab) array to the host once per ply)."""
        import fastchess as fc
        toks = np.empty(n, dtype=np.int64)
        idxs = np.empty(n, dtype=np.int64)
        v = 0
        vocab = cont_row_np.shape[0]
        for i in range(n):
            t = fc.move_token(buf[i])
            if 0 <= t < vocab:
                toks[v] = t; idxs[v] = i; v += 1
        if v == 0:
            return buf[0]
        lg = cont_row_np[toks[:v]]
        if self.rollout_temp <= 1e-3:
            return buf[idxs[int(lg.argmax())]]
        lg = lg / self.rollout_temp; lg = lg - lg.max()
        p = np.exp(lg); p /= p.sum()
        return buf[idxs[int(np.random.choice(v, p=p))]]

    @torch.no_grad()
    def _rollout_batch_fast(self, fboards, histories, cache, cont, tt):
        """Batched lockstep rollout on fastchess boards.

        Same search as _rollout_batch, but the per-ply board ops (legal moves, make, terminal, zobrist) run in
        Numba. The network inputs are identical via fc_encode_board. Leaves stand pat (no quiescence)."""
        import fastchess as fc
        sm = self.search_model
        B = len(fboards)
        device = self.device
        active = [True] * B
        done_val = [0.0] * B
        done_ply = [0] * B
        done_w = [1.0] * B            # backup weight
        paths = [[] for _ in range(B)]
        buf = np.empty(256, dtype=np.uint32)
        zhist = [{int(fc.zobrist(fboards[i])): 1} for i in range(B)]
        ply = 0
        self.stats["rollouts"] += B
        fc_last_cap = [False] * B     # soft_depth: was the previous ply a capture
        cont_np = cont.float().cpu().numpy()      # one host copy per ply

        def _enc(i):
            # no history and rep=0, the _enc_infer / training convention; `histories` is never encoded
            return fc.fc_encode_board(fboards[i], [], 0, encoder)

        while True:
            depth_leaves = []
            for i in range(B):
                if not active[i]:
                    continue
                a = fboards[i]
                if fc.is_insufficient(a) or int(a[fc.HALF]) >= 100:
                    done_val[i] = 0.0; done_ply[i] = ply; active[i] = False; continue
                zk = int(fc.zobrist(a))
                if zhist[i].get(zk, 0) >= 3:
                    done_val[i] = 0.0; done_ply[i] = ply; active[i] = False; continue
                if ply > 0 and tt is not None:
                    hit = tt.get_value(zk)
                    if hit is not None:
                        done_val[i] = hit; done_ply[i] = ply; active[i] = False; continue
                if ply >= self.depth_cap or (
                        self.soft_depth > 0 and ply >= self.soft_depth
                        and not fc_last_cap[i]
                        and not fc._in_check(a, a[fc.SIDE] == 0)):
                    depth_leaves.append(i); active[i] = False
            if depth_leaves:
                encs = [_enc(i) for i in depth_leaves]
                if self.unc_weight > 0:
                    svals, suncs = self._batch_values(encs, want_unc=True)
                else:
                    svals, suncs = self._batch_values(encs), None
                for j, i in enumerate(depth_leaves):
                    done_val[i] = svals[j]; done_ply[i] = ply
                    if suncs is not None:
                        done_w[i] = max(self.unc_floor,
                                        1.0 - self.unc_weight * suncs[j])
            if not any(active):
                break
            tokens = [0] * B
            moved = [False] * B
            for i in range(B):
                if not active[i]:
                    continue
                a = fboards[i]
                n = fc.gen_legal(a, buf)
                if n == 0:                              # mate / stalemate
                    done_val[i] = (-(1.0 - self.mate_ply_discount * ply)
                                   if fc._in_check(a, a[fc.SIDE] == 0) else 0.0)
                    done_ply[i] = ply; active[i] = False; continue
                mv = self._select_fc_move(a, buf, n, cont_np[i])
                tok = fc.move_token(mv)
                if self.soft_depth > 0:       # capture = piece count drops
                    before = sum(fc._popcount(a[p]) for p in range(12))
                fboards[i] = fc.make(a, mv)
                if self.soft_depth > 0:
                    fc_last_cap[i] = sum(fc._popcount(fboards[i][p])
                                         for p in range(12)) < before
                histories[i] = histories[i] + [tok]
                tokens[i] = tok if tok >= 0 else 0
                moved[i] = True
                zk = int(fc.zobrist(fboards[i]))
                zhist[i][zk] = zhist[i].get(zk, 0) + 1
            ply += 1
            self.stats["rollout_plies"] += sum(moved)
            if not any(moved):
                break
            if ply % self.k_anchor == 0:
                self.stats["anchors"] += sum(moved)
                hidden, cache = self._prime_batched(self._pad_encs_fast(
                    [_enc(i) for i in range(B)]))
                cont = sm.continuation_head(hidden)
                cont_np = cont.float().cpu().numpy()
                avals = self._batch_values([_enc(i) for i in range(B)])
                for i in range(B):
                    if moved[i]:
                        paths[i].append((int(fc.zobrist(fboards[i])), avals[i]))
            else:
                self.stats["sm_steps"] += sum(moved)
                tok_t = torch.tensor(tokens, dtype=torch.long, device=device)
                hidden, cache = self._sm_step(token_id=tok_t, cache=cache)
                vals = sm.value_from_hidden(hidden)
                cont = sm.continuation_head(hidden)
                cont_np = cont.float().cpu().numpy()
                vlist = vals.detach().cpu().tolist()
                for i in range(B):
                    if moved[i]:
                        v = float(vlist[i])
                        if self.mat_scale > 0:         # add exact material to residual
                            v = max(-1.0, min(1.0, v + math.tanh(
                                fc.material_stm(fboards[i]) / self.mat_scale)))
                        paths[i].append((int(fc.zobrist(fboards[i])), v))
        if tt is not None:
            for i in range(B):
                for k, v in paths[i]:
                    tt.update(k, v)
        return ([done_val[i] if done_ply[i] % 2 == 0 else -done_val[i]
                 for i in range(B)], done_w)

    @staticmethod
    def _pad_encs_fast(encs):
        L = max(len(e) for e in encs)
        arr = np.zeros((len(encs), L), dtype=np.int64)
        for j, e in enumerate(encs):
            arr[j, :len(e)] = e
        return arr

    @torch.no_grad()
    def run_search(self, board: chess.Board):
        if self.batched:
            return self._run_search_batched(board)
        self.stats = {"sm_steps": 0, "anchors": 0, "eval_positions": 0,
                      "rollouts": 0, "rollout_plies": 0}
        enc, policy, wdl, av, unc = self._eval_root(board)
        self.stats["eval_positions"] += 1               # the root eval
        budget = self.sim_budget
        if self.adaptive_sims:
            lo, mid, hi = self.sim_bounds
            t_lo, t_hi = self.unc_bounds
            budget = lo if unc < t_lo else (mid if unc < t_hi else hi)

        legal = list(board.legal_moves)
        if not legal:
            return {"best": None, "edges": {}, "wdl": wdl, "root_value": self._value_from_wdl(wdl)}
        if len(legal) == 1:
            return {"best": legal[0], "edges": {legal[0]: (1, 0.0)}, "wdl": wdl,
                    "root_value": self._value_from_wdl(wdl)}

        # Priors over legal moves (+ optional Dirichlet root noise).
        priors = np.array([policy[encoder.encode_move(m)]
                           if encoder.encode_move(m) is not None else 1e-8 for m in legal])
        priors = np.clip(priors, 1e-12, None)
        priors /= priors.sum()
        if self.add_root_noise:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal))
            priors = (1 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise
        logits = np.log(priors)

        # Gumbel top-k candidates. det_gumbel zeroes the noise (order becomes argsort(-logits), gmap drops out).
        g = np.zeros(len(legal)) if self.det_gumbel else _gumbel(len(legal))
        m_cand = min(self.m_root, len(legal))
        order = np.argsort(-(g + logits))[:m_cand]
        cand = [legal[i] for i in order]
        gmap = {legal[i]: g[i] for i in order}
        lmap = {legal[i]: logits[i] for i in order}
        qmap = {m: 0.0 for m in cand}
        nmap = {m: 0 for m in cand}
        q2map = {m: 0.0 for m in cand}          # LCB: sum of squared backups

        # Root grounding (see root_ground in __init__) is blended into every candidate comparison below.
        # Conversion mode: in clearly won positions the out-of-distribution policy prior can leave every
        # clock-resetting move out of the Gumbel set, so the engine shuffles. When clearly winning, add all
        # captures and pawn moves (queen promotions first) as candidates so grounding, the 50-move decay and
        # the material term can grade them.
        v0 = self._value_from_wdl(wdl)
        mat0 = _mat_diff(board, board.turn)
        # Bare-king regime: the eval can invert, so use rules grounding, material-based gates and no rollout
        # blend at the root (rollouts rely on the same eval). See _bare_regime.
        regime = _bare_regime(board)
        conv = self.root_ground > 0 and (v0 > 0.5 or (regime and mat0 >= 5))
        if conv:
            extra = [m for m in legal if m not in gmap
                     and (board.is_capture(m)
                          or board.piece_type_at(m.from_square) == chess.PAWN)]
            extra.sort(key=lambda m: (m.promotion or 0), reverse=True)
            for m in extra[:16]:
                cand.append(m)
                gmap[m] = 0.0
                lmap[m] = logits[legal.index(m)]
                qmap[m] = 0.0
                nmap[m] = 0
                q2map[m] = 0.0

        ground = gmeta = None
        if self.root_ground > 0:
            ground, gmeta = self._ground_candidates(board, cand,
                                                    rules_value=regime)
        # Tactical veto (see root_ground_veto in __init__): before any rollout budget is spent, drop candidates
        # grounding more than the margin below the best, and moves allowing mate-in-one outright. When winning,
        # also penalize candidates that revisit a position (twofold) and prune those that let the opponent
        # claim a draw, provided a sound alternative exists. When equal or losing, draws stay available.
        if ground is not None and self.root_ground_veto > 0 and len(cand) > 1:
            winning = (v0 > 0.15
                       or (self.win_mat_gate > 0 and mat0 >= self.win_mat_gate)
                       or (regime and mat0 >= 5))
            if not regime:
                # Material trust cap: the eval can also invert in chaotic middlegames, rating a move that hangs
                # the queen to a one-ply capture as good; that inflates gmax and makes the veto prune the safe
                # moves. A ground contradicting a forced loss of a rook or more is capped: a hung queen at
                # -0.40 (past the veto), a hung rook at -0.20. Even trades net about 0 in the swing, and a real
                # sacrifice can still be rescued by rollout mates inside the veto margin.
                for m in cand:
                    swing = gmeta[m]["mat"] - mat0
                    if swing <= -5:
                        ground[m] = min(ground[m], 0.05 * (swing + 1))
            if v0 > 0.5 and not regime:
                # Material-swing term: a saturated eval scores a won position the same with or without our
                # queen, so add 0.02 per pawn of swing to penalize giving material away and reward simplifying
                # and queening. Only when clearly winning, so sacrifices stay available; in the bare regime the
                # ground is already material.
                for m in cand:
                    swing = gmeta[m]["mat"] - mat0
                    ground[m] += max(-0.4, min(0.4, 0.02 * swing))
            if winning:
                for m in cand:
                    if gmeta[m]["rep2"] and not gmeta[m]["draw"]:
                        ground[m] -= 0.12
            # draw_contempt: disfavor draw-completing moves when not losing, so equal positions are played on;
            # never applied when losing, which keeps defensive perpetuals.
            if self.draw_contempt > 0 and not regime and v0 >= -0.15 and mat0 >= 0:
                for m in cand:
                    if gmeta[m]["draw"]:
                        ground[m] = min(ground[m], -self.draw_contempt)
            live_ok = [m for m in cand
                       if not gmeta[m]["draw"] and ground[m] > -0.15]
            gmax = max(ground.values())
            keep = [m for m in cand
                    if ground[m] >= gmax - self.root_ground_veto
                    and not (ground[m] <= -0.999 and gmax > -0.999)
                    and not (winning and gmeta[m]["draw"] and live_ok)]
            if keep and len(keep) < len(cand):
                cand = keep
                qmap = {m: 0.0 for m in cand}
                nmap = {m: 0 for m in cand}
                q2map = {m: 0.0 for m in cand}

        _lam = 1.0 if (regime and ground is not None) else self.root_ground

        def _qblend(m):
            q = qmap[m] / max(1, nmap[m])
            # LCB: penalize by the spread of this candidate's own rollouts
            if self.lcb_c > 0 and nmap[m] > 1:
                var = q2map[m] / nmap[m] - q * q
                q -= self.lcb_c * math.sqrt(max(0.0, var)) / math.sqrt(nmap[m])
            if ground is not None:
                lam = _lam
                # completed-Q: lam = 1 at zero visits, relaxing to the base blend as visits accumulate
                if self.completed_q and _lam < 1.0:
                    lam = _lam + (1.0 - _lam) / (1.0 + nmap[m])
                q = (1.0 - lam) * q + lam * ground[m]
            return q

        # av_qinit: seed the post-veto candidates with the action_value estimate as one virtual visit
        # (root perspective, like qmap)
        if self.av_qinit and av is not None:
            for m in cand:
                aid = encoder.encode_move(m)
                if aid is not None and aid < len(av):
                    qmap[m] = float(av[aid]); nmap[m] = 1.0
                    q2map[m] = float(av[aid]) ** 2   # zero-variance virtual visit

        _, cache0 = self.search_model.prime_board(_pad_prime(enc))

        tt = self._fresh_tt(board)
        rounds = max(1, int(math.ceil(math.log2(m_cand))))
        survivors = list(cand)

        for r in range(rounds):
            sims_each = max(1, budget // (rounds * max(1, len(survivors))))
            for a in survivors:
                mid_a = encoder.encode_move(a)
                for _ in range(sims_each):
                    val_a, cont_a, cache_a = self.search_model.eval_step(self._clone_cache(cache0), mid_a)
                    b2 = board.copy(stack=False)
                    b2.push(a)
                    # v_after is from the opponent's (side to move after a) perspective
                    v_after, w_after = self._rollout(b2, cache_a, cont_a, tt)
                    # root-perspective Q(a) = -v_after, uncertainty-weighted
                    qmap[a] += w_after * (-v_after)
                    q2map[a] += w_after * v_after * v_after   # LCB (=(-v)^2)
                    nmap[a] += w_after
            if len(survivors) <= 1:
                break

            def score(m):
                return gmap[m] + lmap[m] + self.q_scale * _qblend(m)
            survivors.sort(key=score, reverse=True)
            survivors = survivors[: max(1, len(survivors) // 2)]

        edges = {m: (nmap[m], qmap[m] / max(1, nmap[m])) for m in cand}
        best = max(cand, key=lambda m: (_qblend(m), nmap[m], lmap[m]))

        # Geometric tie-break among near-equal-Q candidates.
        if self.navigator is not None and getattr(self.navigator, "advantage_vectors", None):
            bq = _qblend(best)
            close = [m for m in cand if _qblend(m) >= bq - self.tie_threshold]
            if len(close) > 1:
                geo = self.navigator.score_moves(board, self.eval_model, close)
                best = close[int(torch.as_tensor(geo).argmax().item())]

        return {"best": best, "edges": edges, "wdl": wdl, "ground": ground,
                "root_value": self._value_from_wdl(wdl), "uncertainty": unc}

    def _fc_boards_for(self, board, moves):
        """Fastchess boards after each candidate move, or None to fall back to python-chess.

        Moves are matched through the shared action-token space (encoder id == fc.move_token), which is
        unambiguous including promotions. On first use, fc_encode_board is checked against
        encoder.encode_board on the root; a mismatch disables the fast path for good."""
        fc = self._fc
        try:
            fb0 = fc.from_pychess(board)
            if not self._fc_verified:
                ref = list(encoder.encode_board(board.copy(stack=False)))
                got = list(fc.fc_encode_board(fb0, [], 0, encoder))
                if ref != got:
                    print("[mars] fastchess encoding mismatch vs encoder — "
                          "python-chess rollouts (fast path disabled)")
                    self._fc = None
                    return None
                self._fc_verified = True
            buf = np.empty(256, dtype=np.uint32)
            n = fc.gen_legal(fb0, buf)
            tok2m = {}
            for k in range(n):
                t = fc.move_token(buf[k])
                if t >= 0:
                    tok2m[int(t)] = buf[k]
            out = []
            for a in moves:
                t = encoder.encode_move(a)
                m = tok2m.get(int(t)) if t is not None else None
                if m is None:
                    return None                # unmappable move -> fallback
                out.append(fc.make(fb0, m))
            return out
        except Exception as e:                  # any error -> python-chess fallback
            print(f"[mars] fast-rollout error ({e}); python-chess rollouts")
            self._fc = None
            return None

    @torch.no_grad()
    def _run_search_batched(self, board: chess.Board):
        """The run_search algorithm with each round's rollouts run in lockstep through _rollout_batch."""
        self.stats = {"sm_steps": 0, "anchors": 0, "eval_positions": 0,
                      "rollouts": 0, "rollout_plies": 0}
        enc, policy, wdl, av, unc = self._eval_root(board)
        self.stats["eval_positions"] += 1
        budget = self.sim_budget
        if self.adaptive_sims:
            lo, mid, hi = self.sim_bounds
            t_lo, t_hi = self.unc_bounds
            budget = lo if unc < t_lo else (mid if unc < t_hi else hi)

        legal = list(board.legal_moves)
        if not legal:
            return {"best": None, "edges": {}, "wdl": wdl,
                    "root_value": self._value_from_wdl(wdl)}
        if len(legal) == 1:
            return {"best": legal[0], "edges": {legal[0]: (1, 0.0)}, "wdl": wdl,
                    "root_value": self._value_from_wdl(wdl)}

        priors = np.array([policy[encoder.encode_move(m)]
                           if encoder.encode_move(m) is not None else 1e-8 for m in legal])
        priors = np.clip(priors, 1e-12, None); priors /= priors.sum()
        if self.add_root_noise:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal))
            priors = (1 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise
        logits = np.log(priors)

        # see batched_det_gumbel in __init__
        g = np.zeros(len(legal)) if self.batched_det_gumbel else _gumbel(len(legal))
        m_cand = min(self.m_root, len(legal))
        order = np.argsort(-(g + logits))[:m_cand]
        cand = [legal[i] for i in order]
        gmap = {legal[i]: g[i] for i in order}
        lmap = {legal[i]: logits[i] for i in order}
        qmap = {m: 0.0 for m in cand}
        nmap = {m: 0 for m in cand}
        q2map = {m: 0.0 for m in cand}          # LCB: sum of squared backups

        # Root grounding (see root_ground in __init__) is blended into every candidate comparison below.
        # Conversion mode: in clearly won positions the out-of-distribution policy prior can leave every
        # clock-resetting move out of the Gumbel set, so the engine shuffles. When clearly winning, add all
        # captures and pawn moves (queen promotions first) as candidates so grounding, the 50-move decay and
        # the material term can grade them.
        v0 = self._value_from_wdl(wdl)
        mat0 = _mat_diff(board, board.turn)
        # Bare-king regime: the eval can invert, so use rules grounding, material-based gates and no rollout
        # blend at the root (rollouts rely on the same eval). See _bare_regime.
        regime = _bare_regime(board)
        conv = self.root_ground > 0 and (v0 > 0.5 or (regime and mat0 >= 5))
        if conv:
            extra = [m for m in legal if m not in gmap
                     and (board.is_capture(m)
                          or board.piece_type_at(m.from_square) == chess.PAWN)]
            extra.sort(key=lambda m: (m.promotion or 0), reverse=True)
            for m in extra[:16]:
                cand.append(m)
                gmap[m] = 0.0
                lmap[m] = logits[legal.index(m)]
                qmap[m] = 0.0
                nmap[m] = 0
                q2map[m] = 0.0

        ground = gmeta = None
        if self.root_ground > 0:
            ground, gmeta = self._ground_candidates(board, cand,
                                                    rules_value=regime)
        # Tactical veto (see root_ground_veto in __init__): before any rollout budget is spent, drop candidates
        # grounding more than the margin below the best, and moves allowing mate-in-one outright. When winning,
        # also penalize candidates that revisit a position (twofold) and prune those that let the opponent
        # claim a draw, provided a sound alternative exists. When equal or losing, draws stay available.
        if ground is not None and self.root_ground_veto > 0 and len(cand) > 1:
            winning = (v0 > 0.15
                       or (self.win_mat_gate > 0 and mat0 >= self.win_mat_gate)
                       or (regime and mat0 >= 5))
            if not regime:
                # Material trust cap: the eval can also invert in chaotic middlegames, rating a move that hangs
                # the queen to a one-ply capture as good; that inflates gmax and makes the veto prune the safe
                # moves. A ground contradicting a forced loss of a rook or more is capped: a hung queen at
                # -0.40 (past the veto), a hung rook at -0.20. Even trades net about 0 in the swing, and a real
                # sacrifice can still be rescued by rollout mates inside the veto margin.
                for m in cand:
                    swing = gmeta[m]["mat"] - mat0
                    if swing <= -5:
                        ground[m] = min(ground[m], 0.05 * (swing + 1))
            if v0 > 0.5 and not regime:
                # Material-swing term: a saturated eval scores a won position the same with or without our
                # queen, so add 0.02 per pawn of swing to penalize giving material away and reward simplifying
                # and queening. Only when clearly winning, so sacrifices stay available; in the bare regime the
                # ground is already material.
                for m in cand:
                    swing = gmeta[m]["mat"] - mat0
                    ground[m] += max(-0.4, min(0.4, 0.02 * swing))
            if winning:
                for m in cand:
                    if gmeta[m]["rep2"] and not gmeta[m]["draw"]:
                        ground[m] -= 0.12
            # draw_contempt: disfavor draw-completing moves when not losing, so equal positions are played on;
            # never applied when losing, which keeps defensive perpetuals.
            if self.draw_contempt > 0 and not regime and v0 >= -0.15 and mat0 >= 0:
                for m in cand:
                    if gmeta[m]["draw"]:
                        ground[m] = min(ground[m], -self.draw_contempt)
            live_ok = [m for m in cand
                       if not gmeta[m]["draw"] and ground[m] > -0.15]
            gmax = max(ground.values())
            keep = [m for m in cand
                    if ground[m] >= gmax - self.root_ground_veto
                    and not (ground[m] <= -0.999 and gmax > -0.999)
                    and not (winning and gmeta[m]["draw"] and live_ok)]
            if keep and len(keep) < len(cand):
                cand = keep
                qmap = {m: 0.0 for m in cand}
                nmap = {m: 0 for m in cand}
                q2map = {m: 0.0 for m in cand}

        _lam = 1.0 if (regime and ground is not None) else self.root_ground

        def _qblend(m):
            q = qmap[m] / max(1, nmap[m])
            # LCB: penalize by the spread of this candidate's own rollouts
            if self.lcb_c > 0 and nmap[m] > 1:
                var = q2map[m] / nmap[m] - q * q
                q -= self.lcb_c * math.sqrt(max(0.0, var)) / math.sqrt(nmap[m])
            if ground is not None:
                lam = _lam
                # completed-Q: lam = 1 at zero visits, relaxing to the base blend as visits accumulate
                if self.completed_q and _lam < 1.0:
                    lam = _lam + (1.0 - _lam) / (1.0 + nmap[m])
                q = (1.0 - lam) * q + lam * ground[m]
            return q

        # av_qinit: seed the post-veto candidates with the action_value estimate as one virtual visit
        # (root perspective, like qmap)
        if self.av_qinit and av is not None:
            for m in cand:
                aid = encoder.encode_move(m)
                if aid is not None and aid < len(av):
                    qmap[m] = float(av[aid]); nmap[m] = 1.0
                    q2map[m] = float(av[aid]) ** 2   # zero-variance virtual visit

        _, cache0 = self.search_model.prime_board(_pad_prime(enc))
        tt = self._fresh_tt(board) if self.use_tt else None
        rounds = max(1, int(math.ceil(math.log2(m_cand))))
        survivors = list(cand)

        for r in range(rounds):
            sims_each = max(1, budget // (rounds * max(1, len(survivors))))
            # this round's rollouts: each survivor x sims_each
            specs = [a for a in survivors for _ in range(sims_each)]
            B = len(specs)
            # expand the root cache to B rows and step each candidate move
            cacheB = self.search_model._expand_cache(cache0, B)
            cand_tok = torch.tensor([int(encoder.encode_move(a)) for a in specs],
                                    dtype=torch.long, device=self.device)
            hB, cacheB = self._sm_step(token_id=cand_tok, cache=cacheB)
            contB = self.search_model.continuation_head(hB)
            # the fast path stands pat at leaves, so it is off with quiescence or minimax_leaf (both need
            # python-chess boards)
            fbs = (self._fc_boards_for(board, specs)
                   if (self._fc is not None and not self.quiescence
                       and self.minimax_leaf == 0) else None)
            if fbs is not None:
                leaves, lw = self._rollout_batch_fast(
                    fbs, [[] for _ in specs], cacheB, contB, tt)
            else:
                boards = []
                for a in specs:
                    b2 = board.copy(stack=False); b2.push(a); boards.append(b2)
                leaves, lw = self._rollout_batch(boards, cacheB, contB, tt)
            for j, a in enumerate(specs):
                qmap[a] += lw[j] * (-leaves[j])   # uncertainty-weighted Q(a)
                q2map[a] += lw[j] * leaves[j] * leaves[j]   # LCB (=(-leaf)^2)
                nmap[a] += lw[j]
            if len(survivors) <= 1:
                break

            def score(m):
                return gmap[m] + lmap[m] + self.q_scale * _qblend(m)
            survivors.sort(key=score, reverse=True)
            survivors = survivors[: max(1, len(survivors) // 2)]

        edges = {m: (nmap[m], qmap[m] / max(1, nmap[m])) for m in cand}
        best = max(cand, key=lambda m: (_qblend(m), nmap[m], lmap[m]))
        if self.navigator is not None and getattr(self.navigator, "advantage_vectors", None):
            bq = _qblend(best)
            close = [m for m in cand if _qblend(m) >= bq - self.tie_threshold]
            if len(close) > 1:
                geo = self.navigator.score_moves(board, self.eval_model, close)
                best = close[int(torch.as_tensor(geo).argmax().item())]
        return {"best": best, "edges": edges, "wdl": wdl, "ground": ground,
                "root_value": self._value_from_wdl(wdl), "uncertainty": unc}

    def search(self, board: chess.Board, temperature: float = 0.0):
        res = self.run_search(board)
        if res["best"] is None:
            return None
        if temperature <= 1e-3:
            return res["best"]
        moves = list(res["edges"].keys())
        visits = np.array([res["edges"][m][0] for m in moves], dtype=np.float64)
        p = visits ** (1.0 / temperature)
        p /= p.sum()
        return moves[int(np.random.choice(len(moves), p=p))]

    def get_policy_target(self, res, temperature=1.0):
        """Dense visit distribution over the action space (for self-play)."""
        pi = np.zeros(ACTION_SPACE, dtype=np.float32)
        items = [(encoder.encode_move(m), n) for m, (n, q) in res["edges"].items()
                 if encoder.encode_move(m) is not None and encoder.encode_move(m) < ACTION_SPACE]
        if not items:
            return pi
        ids = [i for i, _ in items]
        visits = np.array([n for _, n in items], dtype=np.float64)
        if temperature <= 1e-3:
            pi[ids[int(visits.argmax())]] = 1.0
        else:
            v = visits ** (1.0 / temperature)
            v = v / v.sum() if v.sum() > 0 else np.ones_like(v) / len(v)
            for i, p in zip(ids, v):
                pi[i] = p
        return pi

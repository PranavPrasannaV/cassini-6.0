"""
Alpha-beta baseline over the same frozen evaluator used by MARS and MCTS.

The engines are meant to differ only in search, so this one reuses:
  * the same stackless board encoding (encoding.encoder, no history tokens),
  * the same frozen evaluator and side-to-move value convention
    (v = wdl[win] - wdl[loss], clamped to [-1, 1]),
  * the policy head MCTS uses as its prior, here for move ordering,
  * the same Syzygy tablebase probe,
  * the same wall-clock budget per move.

Alpha-beta acts on each evaluation before deciding whether to search the next
node, so it is sequential: with a GPU evaluator it pays one kernel launch and
one round trip per position, where MCTS batches its leaves and MARS batches
whole rollouts.

Usage mirrors the other two engines:
    ab = AlphaBetaSearch(eval_model, device=..., time_budget_ms=1112)
    result = ab.run_search(board)     # -> {"best": Move, "depth": int, ...}
"""

import time
import math

import numpy as np
import torch
import chess
import chess.polyglot

from encoding import encoder

# piece values for MVV-LVA ordering; same table as mars_search._MAT_VAL
_MAT_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
            chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 99}

MATE_VALUE = 1.0
EXACT, LOWER, UPPER = 0, 1, 2


def _enc(board):
    """Stackless encoding, as in mars_search._enc_infer and MCTS: the evaluator
    was trained without history tokens."""
    b = board.copy(stack=False) if board.move_stack else board
    return encoder.encode_board(b)


class ABTranspositionTable:
    """Depth-and-bound transposition table.

    Unlike the averaging MCGS table in mcgs.py, this stores the depth a value
    was searched to and whether it is exact, a lower bound (fail-high) or an
    upper bound (fail-low)."""

    def __init__(self, cap=2_000_000):
        self.t = {}
        self.cap = cap

    def get(self, key, depth, alpha, beta):
        e = self.t.get(key)
        if e is None or e[0] < depth:
            return None, (e[3] if e else None)
        value, flag = e[1], e[2]
        if flag == EXACT:
            return value, e[3]
        if flag == LOWER and value >= beta:
            return value, e[3]
        if flag == UPPER and value <= alpha:
            return value, e[3]
        return None, e[3]

    def put(self, key, depth, value, flag, best_move):
        if len(self.t) >= self.cap:
            self.t.clear()          # cheap replacement policy
        self.t[key] = (depth, value, flag, best_move)


class _Timeout(Exception):
    pass


class AlphaBetaSearch:
    """Iterative-deepening alpha-beta with a neural evaluator at the leaves."""

    def __init__(self, eval_model, device="cpu", time_budget_ms=1000,
                 max_depth=64, quiescence=True, q_max=8, use_tablebase=True,
                 contempt=0.0, use_policy_ordering=True,
                 eval_batch=32):
        self.model = eval_model
        self.device = device
        self.time_budget = time_budget_ms / 1000.0
        self.max_depth = max_depth
        self.quiescence = quiescence
        self.q_max = q_max
        self.use_tablebase = use_tablebase
        self.contempt = contempt
        self.use_policy_ordering = use_policy_ordering
        self.eval_batch = eval_batch
        self.tt = ABTranspositionTable()
        # killer moves per ply; history heuristic keyed by (from, to)
        self._killers = {}
        self._history = {}
        self.stats = {"nodes": 0, "evals": 0, "tt_hits": 0, "cutoffs": 0,
                      "q_nodes": 0, "depth_reached": 0}
        self._deadline = None
        self._policy_cache = {}

    @torch.no_grad()
    def _evaluate(self, boards):
        """Side-to-move values and policy vectors for a list of boards, in batches of eval_batch."""
        if not boards:
            return [], []
        self.stats["evals"] += len(boards)
        encs = [_enc(b) for b in boards]
        L = max(len(e) for e in encs)
        x = np.zeros((len(encs), L), dtype=np.int64)
        for i, e in enumerate(encs):
            x[i, :len(e)] = e
        vals, pols = [], []
        xt = torch.from_numpy(x).to(self.device)
        for s in range(0, len(encs), self.eval_batch):
            out = self.model(xt[s:s + self.eval_batch], return_dict=True)
            wdl = out["wdl"].float().cpu().numpy()
            pol = torch.softmax(out["policy"].float(), dim=-1).cpu().numpy()
            for i in range(wdl.shape[0]):
                v = float(wdl[i][0] - wdl[i][2]) + self.contempt * float(wdl[i][1])
                vals.append(max(-1.0, min(1.0, v)))
                pols.append(pol[i])
        return vals, pols

    def _static_eval(self, board):
        v, p = self._evaluate([board])
        self._policy_cache[chess.polyglot.zobrist_hash(board)] = p[0]
        return v[0]

    def _terminal(self, board, ply):
        if board.is_checkmate():
            return -(MATE_VALUE - 0.001 * ply)          # mated side to move
        if (board.is_stalemate() or board.is_insufficient_material()
                or board.is_repetition(3) or board.halfmove_clock >= 100):
            return 0.0
        return None

    def _tb(self, board):
        """Syzygy probe through the same tablebase API mars_search uses."""
        if not self.use_tablebase:
            return None
        try:
            from tablebase import can_probe, get_tablebase_wdl_probs
        except Exception:
            return None
        if not can_probe(board):
            return None
        w = get_tablebase_wdl_probs(board)
        if w is None:
            return None
        v = float(w[0] - w[2]) + self.contempt * float(w[1])
        return max(-1.0, min(1.0, v))

    def _order(self, board, moves, tt_move, ply):
        """TT move, then captures by MVV-LVA, then killers, then quiet moves by
        the evaluator's policy prior plus their history score."""
        pol = self._policy_cache.get(chess.polyglot.zobrist_hash(board))
        killers = self._killers.get(ply, ())
        scored = []
        for m in moves:
            s = 0.0
            if tt_move is not None and m == tt_move:
                s = 1e9
            elif board.is_capture(m):
                victim = board.piece_at(m.to_square)
                attacker = board.piece_at(m.from_square)
                vv = _MAT_VAL.get(victim.piece_type, 0) if victim else 1  # en passant
                av = _MAT_VAL.get(attacker.piece_type, 0) if attacker else 0
                s = 1e6 + 100 * vv - av
            elif m in killers:
                s = 5e5
            else:
                if pol is not None and self.use_policy_ordering:
                    mid = encoder.encode_move(m)
                    if mid is not None and int(mid) < len(pol):
                        s = 1e3 * float(pol[int(mid)])
                s += self._history.get((m.from_square, m.to_square), 0.0)
            scored.append((s, m))
        scored.sort(key=lambda t: -t[0])
        return [m for _, m in scored]

    def _quiesce(self, board, alpha, beta, ply, depth_left=4):
        """Stand-pat plus up to q_max captures and checks, like mars_search._quiescence."""
        self.stats["q_nodes"] += 1
        t = self._terminal(board, ply)
        if t is not None:
            return t
        stand = self._static_eval(board)
        if not self.quiescence or depth_left <= 0:
            return stand
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        forcing = [m for m in board.legal_moves
                   if board.is_capture(m) or board.gives_check(m)][:self.q_max]
        if not forcing:
            return stand
        best = stand
        for m in self._order(board, forcing, None, ply):
            board.push(m)
            try:
                score = -self._quiesce(board, -beta, -alpha, ply + 1, depth_left - 1)
            finally:
                board.pop()
            if score > best:
                best = score
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
        return best

    def _negamax(self, board, depth, alpha, beta, ply):
        if time.perf_counter() > self._deadline:
            raise _Timeout()
        self.stats["nodes"] += 1

        t = self._terminal(board, ply)
        if t is not None:
            return t
        tb = self._tb(board)
        if tb is not None:
            return tb

        key = chess.polyglot.zobrist_hash(board)
        alpha_orig = alpha
        hit, tt_move = self.tt.get(key, depth, alpha, beta)
        if hit is not None:
            self.stats["tt_hits"] += 1
            return hit

        if depth <= 0:
            return self._quiesce(board, alpha, beta, ply)

        moves = list(board.legal_moves)
        if not moves:
            return self._terminal(board, ply) or 0.0
        # a static eval here populates the policy cache used for ordering
        if self.use_policy_ordering and key not in self._policy_cache:
            self._static_eval(board)
        ordered = self._order(board, moves, tt_move, ply)

        best = -math.inf
        best_move = None
        for i, m in enumerate(ordered):
            board.push(m)
            try:
                if i == 0:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
                else:
                    # null-window scout, re-search on failure
                    score = -self._negamax(board, depth - 1, -alpha - 1e-6, -alpha, ply + 1)
                    if alpha < score < beta:
                        score = -self._negamax(board, depth - 1, -beta, -score, ply + 1)
            finally:
                board.pop()
            if score > best:
                best, best_move = score, m
            if best > alpha:
                alpha = best
            if alpha >= beta:
                self.stats["cutoffs"] += 1
                if not board.is_capture(m):
                    k = self._killers.setdefault(ply, [])
                    if m not in k:
                        k.insert(0, m)
                        del k[2:]
                    self._history[(m.from_square, m.to_square)] = \
                        self._history.get((m.from_square, m.to_square), 0.0) + depth * depth
                break

        flag = EXACT if alpha_orig < best < beta else (LOWER if best >= beta else UPPER)
        self.tt.put(key, depth, best, flag, best_move)
        return best

    def run_search(self, board, time_budget_ms=None):
        """Iterative deepening until the wall-clock budget is spent.

        Returns a dict shaped like the other engines' results, so tournament.py
        can drive all three the same way."""
        budget = (time_budget_ms / 1000.0) if time_budget_ms else self.time_budget
        self._deadline = time.perf_counter() + budget
        self.stats = {k: 0 for k in self.stats}
        self._killers.clear()
        self._policy_cache.clear()

        root_moves = list(board.legal_moves)
        if not root_moves:
            return {"best": None, "depth": 0, "value": 0.0, "stats": dict(self.stats)}
        best_move = root_moves[0]
        best_value = 0.0
        completed = 0

        for depth in range(1, self.max_depth + 1):
            try:
                alpha, beta = -math.inf, math.inf
                local_best, local_val = None, -math.inf
                key = chess.polyglot.zobrist_hash(board)
                _, tt_move = self.tt.get(key, depth, alpha, beta)
                if self.use_policy_ordering:
                    self._static_eval(board)
                for i, m in enumerate(self._order(board, root_moves,
                                                  tt_move or best_move, 0)):
                    board.push(m)
                    try:
                        score = -self._negamax(board, depth - 1, -beta, -alpha, 1)
                    finally:
                        board.pop()
                    if score > local_val:
                        local_val, local_best = score, m
                    if local_val > alpha:
                        alpha = local_val
                # only accept a fully completed iteration
                if local_best is not None:
                    best_move, best_value, completed = local_best, local_val, depth
            except _Timeout:
                break
            if time.perf_counter() > self._deadline:
                break

        self.stats["depth_reached"] = completed
        return {"best": best_move, "depth": completed, "value": best_value,
                "stats": dict(self.stats)}

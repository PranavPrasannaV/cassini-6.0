"""Alpha-beta search on the MambaGM evaluator, a baseline for MARS-T and PUCT-RS. It shares their evaluator
(CUDA-graphed, eval_graph.py), leaf rule, rules and root handling (mate in one, tablebase); only the search differs.

Adapted to a GPU evaluator that alpha-beta cannot batch freely:
  * one evaluation of a position gives Q for every legal move, a free 1-ply lookahead: a node
    with one ply left scores max Q (= PUCT's and MARS-T's leaf value) without evaluating its
    children, so a depth-d search evaluates positions only down to depth d-1;
  * a node evaluates all the children it will search in one batch before searching them
    (sibling batching); cut-offs waste a few, but extra batch rows are cheap on a GPU;
  * iterative deepening, transposition table (depth + bound), principal-variation search with
    null windows, moves ordered TT move first then by Q;
  * late-move reductions: from the lmr_k-th move on, one ply less at depth >= 3 (re-searched at
    full depth if it raises alpha);
  * late-move pruning: from the lmp_k-th move on, a move with policy prior < lmp_p is not
    searched; it keeps its Q-head score (a 1-ply estimate) instead of being dropped.
The budget is in evaluated positions, as for PUCT (sims); a deadline stops it in games, with the
best move of the last finished iteration (or of the current one, once its first move is done).

    python ab_gm.py --ckpt CKPT [--sims 4000 --timed]        # UCI engine
"""
import argparse, math, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from mars_gm import MarsGM, uci_loop  # noqa: E402
from eval_graph import GraphedEvaluator  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402

EXACT, LOWER, UPPER = 0, 1, 2
MATE = 1.0
EPS = 1e-4                       # null-window width; values are win-prob differences in [-1, 1]


class _Stop(Exception):
    pass


class ABGM:
    def __init__(self, model, device, sims=4000, syzygy=None, graphs=True,
                 lmr_k=3, lmp_k=3, lmp_p=0.02, max_depth=64):
        self.ev = GraphedEvaluator(model, device, graphs=graphs)
        self.helper = MarsGM(model, device, syzygy=syzygy)       # tablebase + quick()
        self.sims, self.lmr_k, self.lmp_k, self.lmp_p = sims, lmr_k, lmp_k, lmp_p
        self.max_depth = max_depth

    # evaluation cache: transposition key -> (legal moves, priors, Q in [-1, 1])
    def _prefetch(self, b, moves):
        """Evaluate, in one batch, the positions after each of moves that are not cached yet."""
        keys, legal_l, tkeys = [], [], []
        for m in moves:
            b.push(m)
            tk = b._transposition_key()
            if tk not in self.cache and tk not in tkeys:
                legal = list(b.legal_moves)
                if legal:
                    tkeys.append(tk); legal_l.append(legal)
                    keys.append(board_key(b.fen()))
                else:
                    self.cache[tk] = ((), None, None)          # mate or stalemate: no evaluation
            b.pop()
        if keys:
            self._run(tkeys, keys, legal_l)

    def _run(self, tkeys, keys, legal_l):
        counts = np.array([len(l) for l in legal_l])
        codes = np.array([move_code(m.uci()) for l in legal_l for m in l], np.int64)
        kb = np.frombuffer(b"".join(keys), np.uint8).reshape(-1, 35)
        pr, qv, _ = self.ev.run(kb, counts, codes)
        off = np.r_[0, np.cumsum(counts)]
        for j, tk in enumerate(tkeys):
            self.cache[tk] = (legal_l[j], pr[off[j]:off[j + 1]].astype(np.float64),
                              qv[off[j]:off[j + 1]].astype(np.float64))
        self.evals += len(tkeys)
        if self.evals >= self.budget or (self.deadline and time.time() > self.deadline):
            raise _Stop

    def _get(self, b):
        tk = b._transposition_key()
        e = self.cache.get(tk)
        if e is None:
            legal = list(b.legal_moves)
            if not legal:
                e = self.cache[tk] = ((), None, None)
            else:
                self._run([tk], [board_key(b.fen())], [legal])
                e = self.cache[tk]
        return tk, e

    def _plan(self, legal, prior, qv, tt_i):
        """Move order (TT move, then Q) and which moves get a search (the rest keep Q)."""
        order = list(np.argsort(-qv, kind="stable"))
        if tt_i is not None and tt_i < len(legal):
            order.remove(tt_i); order.insert(0, tt_i)
        searched = [r < self.lmp_k or prior[i] >= self.lmp_p or i == tt_i
                    for r, i in enumerate(order)]
        return order, searched

    def _negamax(self, b, depth, alpha, beta, ply):
        # the deadline is also checked here, not only on evaluator calls: a subtree served from
        # the cache makes no calls and could otherwise run past the move's time
        self.nodes += 1
        if self.deadline and not self.nodes & 255 and time.time() > self.deadline:
            raise _Stop
        if b.halfmove_clock >= 100 or b.is_insufficient_material() or b.is_repetition(2):
            return 0.0
        tk, (legal, prior, qv) = self._get(b)
        if not legal:
            return -(MATE - EPS * ply) if b.is_check() else 0.0
        if depth <= 1:
            return float(qv.max())
        a0 = alpha
        e = self.tt.get(tk)
        tt_i = None
        if e is not None:
            d, v, flag, tt_i = e
            if d >= depth:
                if flag == EXACT or (flag == LOWER and v >= beta) or (flag == UPPER and v <= alpha):
                    return v
        order, searched = self._plan(legal, prior, qv, tt_i)
        self._prefetch(b, [legal[i] for i, s in zip(order, searched) if s])
        best, best_i, first = -2.0, order[0], True
        for r, (i, s) in enumerate(zip(order, searched)):
            if not s:
                score = float(qv[i])
            else:
                b.push(legal[i])
                if first:
                    score = -self._negamax(b, depth - 1, -beta, -alpha, ply + 1)
                    first = False
                else:
                    red = 1 if (r >= self.lmr_k and depth >= 3) else 0
                    score = -self._negamax(b, depth - 1 - red, -alpha - EPS, -alpha, ply + 1)
                    if score > alpha and (red or score < beta):
                        score = -self._negamax(b, depth - 1, -beta, -alpha, ply + 1)
                b.pop()
            if score > best:
                best, best_i = score, i
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        flag = UPPER if best <= a0 else LOWER if best >= beta else EXACT
        self.tt[tk] = (depth, best, flag, best_i)
        return best

    def _root(self, b, depth, prev_i):
        tk, (legal, prior, qv) = self._get(b)
        order, _ = self._plan(legal, prior, qv, prev_i)       # every root move gets a search
        self._prefetch(b, [legal[i] for i in order])
        alpha, best_i = -2.0, order[0]
        for r, i in enumerate(order):
            b.push(legal[i])
            if r == 0:
                score = -self._negamax(b, depth - 1, -2.0, 2.0, 1)
            else:
                red = 1 if (r >= self.lmr_k and depth >= 3) else 0
                score = -self._negamax(b, depth - 1 - red, -alpha - EPS, -alpha, 1)
                if score > alpha:
                    score = -self._negamax(b, depth - 1, -2.0, -alpha, 1)
            b.pop()
            if score > alpha:
                alpha, best_i = score, i
                self.partial = (legal[i], score)        # usable once the first move is done
        self.tt[tk] = (depth, alpha, EXACT, best_i)
        return legal[best_i], alpha, best_i

    def quick(self, board):
        return self.helper.quick(board)

    def warmup(self):
        for B in self.ev.BUCKETS:
            self.ev._step(B)
        self.search(chess.Board(), sims=256)

    def search(self, board, sims=None, deadline=None):
        self.budget, self.deadline = sims or self.sims, deadline
        self.evals = self.nodes = 0
        self.cache, self.tt = {}, {}
        legal = list(board.legal_moves)
        if not legal:
            return None, {}
        if len(legal) == 1:
            return legal[0], {"single": True}
        for m in legal:
            if board.gives_check(m):
                c = board.copy(stack=False); c.push(m)
                if c.is_checkmate():
                    return m, {"mate1": True, "value": 1.0}
        tbm = self.helper._tb_move(board)
        if tbm is not None:
            return tbm, {"tablebase": True}
        b = board.copy()                            # keep the move stack for repetition checks
        self.budget = max(self.budget, 1)
        try:
            _, (lg, pr, qv) = self._get(b)
        except _Stop:
            _, (lg, pr, qv) = self._get(b)
        i = int(qv.argmax())
        best, value, depth = lg[i], float(qv[i]), 1
        for d in range(2, self.max_depth + 1):
            self.partial = None
            try:
                best, value, i = self._root(b, d, i)
                depth = d
            except _Stop:
                if self.partial is not None:
                    best, value = self.partial
                break
        return best, {"value": value, "depth": depth, "evals": self.evals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--timed", action="store_true")
    ap.add_argument("--eager", action="store_true")
    a = ap.parse_args()
    a.depth = 0
    device = torch.device(a.device)
    eng = ABGM(load(a.ckpt, device), device, sims=a.sims, syzygy=a.syzygy, graphs=not a.eager)
    uci_loop(eng, a, "AB-GM")


if __name__ == "__main__":
    main()

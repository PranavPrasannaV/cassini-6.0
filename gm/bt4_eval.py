"""Leela's BT4 network as a PUCT-RS evaluator, to separate search strength from evaluator strength.

Implements the evaluator interface GraphedEvaluator gives PuctRS (run(keys, counts, codes) -> priors, per-move
Q, leaf values), computed by BT4 through lc0's python bindings (the Lc0 adapter in data/bt4_label.py). Each
position is evaluated from its FEN with no move history (lc0's FEN_ONLY history fill) and the halfmove clock
from the key.

BT4 has no per-move Q, so the Q returned for every move is the position's value (W - L, side to move); PuctRS
--q0 fpu turns that into the first-play value of unvisited moves (value - fpu), and the leaf value is BT4's
value (--leaf v). Priors are the softmax of BT4's policy logits over the legal moves / ptemp (lc0's search
uses 1.359).
"""
import os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "data"))
from bt4_label import Lc0, key_to_fen, uci_code  # noqa: E402

# lc0 writes castling as king-takes-rook; our codes (python-chess UCI) as the king's two-square move
_CASTLE = {"e1g1": "e1h1", "e1c1": "e1a1", "e8g8": "e8h8", "e8c8": "e8a8"}


class Bt4Evaluator:
    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    compiled = False

    def __init__(self, net, gpu=0, ptemp=1.0, max_batch=512, backend="cuda-fp16"):
        self.lc = Lc0(net, backend, gpu, max_batch)
        self.ptemp = float(ptemp)
        self.calls = self.positions = 0
        self.castle_alias = self.missing = 0
        self._cc = {u: uci_code(u) for u in list(_CASTLE) + list(_CASTLE.values())}

    def _step(self, n):
        """PuctRS.warmup hook: there is no graph to capture, so run one batch of n start positions to warm lc0."""
        k = np.zeros((n, 35), np.uint8)
        import chess
        from chessbench_map import board_key
        k[:] = np.frombuffer(board_key(chess.Board().fen()), np.uint8)
        c = np.array([uci_code(m.uci()) for m in chess.Board().legal_moves], np.int64)
        self.run(k, np.full(n, len(c)), np.tile(c, n))
        return None

    def run(self, keys, counts, codes):
        n = len(counts)
        self.calls += 1; self.positions += n
        fens = [key_to_fen(k) for k in np.asarray(keys)]
        ins, lm, li = [], [], []
        for f in fens:
            gs = self.lc.state(f)
            ins.append(gs.as_input(self.lc.be)); lm.append(gs.moves()); li.append(gs.policy_indices())
        outs = self.lc.evaluate(ins)
        off = np.r_[0, np.cumsum(counts)]
        codes = np.asarray(codes)
        pr = np.zeros(len(codes), np.float32)
        val = np.zeros(n, np.float32)
        for i, o in enumerate(outs):
            val[i] = o.q()
            lo, hi = int(off[i]), int(off[i + 1])
            if hi == lo:
                continue
            raw = np.asarray(self.lc.p_raw(o, li[i]), np.float64) / self.ptemp
            e = np.exp(raw - raw.max())
            p = e / e.sum()
            pm = dict(zip((uci_code(u) for u in lm[i]), p))
            row = np.empty(hi - lo, np.float64)
            for j, c in enumerate(codes[lo:hi].tolist()):
                x = pm.get(c)
                if x is None:
                    u = next((k for k, v in self._cc.items() if v == c and k in _CASTLE), None)
                    x = pm.get(self._cc[_CASTLE[u]]) if u else None
                    if x is not None:
                        self.castle_alias += 1
                if x is None:
                    self.missing += 1
                    x = 0.0
                row[j] = x
            s = row.sum()
            pr[lo:hi] = row / s if s > 0 else 1.0 / (hi - lo)
        return pr, np.repeat(val, counts).astype(np.float32), val


"""Transposition table for Monte-Carlo graph search in MARS (Cassini v4).

Positions are keyed by Zobrist hash, so a value estimated on one rollout line is shared with every
other line that reaches the same board. Values depend only on the board and are safe to cache. The
recurrent SSM rollout state depends on the path, so it is not stored here; it travels with the live
rollout and is corrected by MARS's periodic re-anchoring.
"""

import chess
import chess.polyglot


def zobrist_key(board: chess.Board) -> int:
    """Transposition key (incremental Zobrist hash from python-chess)."""
    return chess.polyglot.zobrist_hash(board)


class TranspositionTable:
    """key -> [visits, value_sum] in that position's side-to-move perspective."""

    def __init__(self):
        self.t = {}

    def get_value(self, key):
        e = self.t.get(key)
        if e is None or e[0] == 0:
            return None
        return e[1] / e[0]

    def visits(self, key) -> int:
        e = self.t.get(key)
        return e[0] if e else 0

    def update(self, key, value: float):
        e = self.t.get(key)
        if e is None:
            self.t[key] = [1, float(value)]
        else:
            e[0] += 1
            e[1] += float(value)

    def clear(self):
        self.t.clear()

    def __len__(self):
        return len(self.t)

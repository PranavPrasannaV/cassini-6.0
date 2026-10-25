"""Tablebase regression test on endgames MARS once mishandled (it shuffled KPvK into a threefold): tablebase.py must
return a move for each, and tablebase-only playouts must end in a White win."""
import sys
import os as _os
_ENGINE = _os.path.dirname(_os.path.abspath(__file__))

sys.path.insert(0, _ENGINE)
import chess
import tablebase as T

TB_DIR = _os.path.join(_ENGINE, "..", "trained_a100", "syzygy_mini")
ok = T.init_tablebase(TB_DIR)
assert ok, "tablebase failed to load"

cases = [
    # (name, fen)
    ("KPvK move-72 (shuffled to draw in the game)",
     "7k/8/8/1PK5/8/8/8/8 w - - 3 72"),
    ("KRPvK move-71 (played Rg7?? losing the rook)",
     "7k/5R2/8/1PK5/8/8/8/8 w - - 1 71"),
    ("KQvK (eval says -0.63 here; tablebase must just win)",
     "6k1/8/8/5Q2/8/8/6K1/8 w - - 0 1"),
    ("KRBvK (the shakedown-5 farce family)",
     "5k2/8/5B2/2K5/8/8/5R2/8 w - - 2 69"),
]
for name, fen in cases:
    b = chess.Board(fen)
    cp = T.can_probe(b)
    dtz = T.probe_dtz(b) if cp else None
    mv = T.get_tablebase_move(b) if cp else None
    print(f"{name}\n  can_probe={cp} dtz={dtz} tb_move={b.san(mv) if mv else None}")
    assert cp and mv is not None, f"tablebase must produce a move for {name}"

# full playouts with game history: both sides play tablebase moves, and White must win rather than repeat
for name, fen in [("KPvK (drew by threefold in the game)",
                   "7k/8/8/1PK5/8/8/8/8 w - - 3 72"),
                  ("KRPvK (played Rg7?? in the game)",
                   "7k/5R2/8/1PK5/8/8/8/8 w - - 1 71"),
                  ("KQvK", "6k1/8/8/5Q2/8/8/6K1/8 w - - 0 1")]:
    b = chess.Board(fen)
    line = []
    for _ in range(120):
        if b.is_game_over(claim_draw=True):
            break
        mv = T.get_tablebase_move(b)
        assert mv is not None, f"{name}: no tb move at {b.fen()}"
        line.append(b.san(mv))
        b.push(mv)
    out = b.outcome(claim_draw=True)
    assert out is not None and out.winner == chess.WHITE, \
        f"{name}: playout did not WIN: {out and out.termination} | {' '.join(line)}"
    print(f"  {name}: WON by {out.termination.name} in {len(line)} plies "
          f"({' '.join(line[:8])} ...)")

print("\n5-men-with-missing-table behavior (only <=4-man files here):")
b5 = chess.Board("7k/5R2/8/1PK5/3B4/8/8/8 w - - 0 1")   # 5 men
print(f"  can_probe(5 men)={T.can_probe(b5)}  (False = no futile probing)")
print("\nALL TABLEBASE TESTS PASSED")

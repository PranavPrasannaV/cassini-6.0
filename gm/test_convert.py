"""V10 C1 v0 conversion mode checks (CPU, small random model).

    python test_convert.py [OLD_PUCT_RS]    # OLD_PUCT_RS: puct_rs.py before conversion mode (default puct_rs.py.pre_c1)

1. conversion off == the frozen source: identical moves, values and root statistics over a game, with defaults and with
   defence mode at tiny thresholds (its state flips often, exercising the fresh-tree path), reuse on.
2. the state machine: on above +convert, held down to +conv_off, off below it; a new game resets it; contempt and popp
   follow the state and a change of contempt drops the reused tree; defence wins over conversion.
3. a game with conversion live (tiny threshold): legal moves, exact sums, info["convert"] reported and flipping.
"""
import importlib.machinery, importlib.util, os, random, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import models, stats  # noqa: E402


def game(eng, plies, sims, seed, black=False, shift=0.0):
    """eng plays one side (White, or Black after a seeded random first move); the other side's moves are seeded random.
    -> per searched ply (move, value, root stats, info)."""
    rng = random.Random(seed)
    b, out = chess.Board(), []
    if black:
        b.push(rng.choice(list(b.legal_moves)))
    for ply in range(plies):
        if b.is_game_over():
            break
        mv, info = eng.search(b.copy(), sims=sims)
        assert mv in b.legal_moves
        out.append((mv.uci(), info.get("value"), stats(eng), dict(info)))
        if shift and getattr(eng, "_def_last", None) and eng._def_last[1] is not None:
            eng._def_last = (eng._def_last[0], eng._def_last[1] + shift)   # the state machine sees value + shift
        b.push(mv)
        if b.is_game_over():
            break
        b.push(rng.choice(list(b.legal_moves)))
    return out


def same(r1, r2):
    assert len(r1) == len(r2), (len(r1), len(r2))
    for k, (a, b) in enumerate(zip(r1, r2)):
        assert a[0] == b[0] and a[1] == b[1], (k, a[:2], b[:2])
        assert all(np.array_equal(x, y) for x, y in zip(a[2], b[2])), k


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "puct_rs.py.pre_c1")
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=False, reuse=True)

    # 1. conversion off == frozen source
    # (the random net's values are small and positive, so the defence run hands the state machine value - 0.12, the same
    # for both sources: its state then flips both ways)
    for name, kw in (("defaults", {}),
                     ("defence", dict(contempt=-0.15, defend=0.05, def_off=0.02, def_contempt=-0.3, def_popp=1.5))):
        sh = -0.12 if name == "defence" else 0.0
        r_old = game(old.PuctRS(teacher, dev, **base, **kw), 12, 300, seed=7, shift=sh)
        r_new = game(PuctRS(teacher, dev, **base, **kw), 12, 300, seed=7, shift=sh)
        r_new0 = game(PuctRS(teacher, dev, **base, convert=0.0, **kw), 12, 300, seed=7, shift=sh)
        same(r_old, r_new); same(r_old, r_new0)
        flips = sum(1 for a, b in zip(r_new, r_new[1:]) if a[3].get("defend") != b[3].get("defend"))
        assert "convert" not in r_new[-1][3]
        print(f"1. conversion off == frozen source ({name}): {len(r_new)} searched plies identical"
              + (f", defence state flipped {flips} times" if name == "defence" else ""))
        if name == "defence":
            assert flips >= 1, ("the defence config never exercised a state change", [x[1] for x in r_new])

    # 2. the state machine
    e = PuctRS(teacher, dev, **base, convert=0.1, conv_contempt=0.15, conv_popp=1.3)
    assert e.conv_off == 0.05 and e.contempt == 0.0 and e.popp == 1.0
    b = chess.Board()
    for m in ("e2e4", "e7e5", "g1f3", "b8c6"):
        b.push_uci(m)
    s = list(b.move_stack)

    def step(value, k=2):
        nonlocal s
        e._def_last = (list(s), value)
        nb = chess.Board()
        for m in s:
            nb.push(m)
        for m in list(nb.legal_moves)[:1] * 0:
            pass
        for _ in range(k):
            nb.push(next(iter(nb.legal_moves)))
        e._last = ("sentinel",)
        e._defence(nb)
        s = list(nb.move_stack)
        return e._conv_on, e.contempt, e.popp, e._last is None

    assert step(0.2) == (True, 0.15, 1.3, True)        # on above +0.1, fresh tree
    assert step(0.07) == (True, 0.15, 1.3, False)      # held between +0.05 and +0.1, tree kept
    assert step(0.05) == (True, 0.15, 1.3, False)      # still held at exactly conv_off
    assert step(0.04) == (False, 0.0, 1.0, True)       # off below +0.05, base contempt again, fresh tree
    assert step(0.09) == (False, 0.0, 1.0, False)      # not on until above +0.1
    assert step(0.11)[0] and step(None)[0]             # a move played without a search keeps the state
    e._def_last = ([chess.Move.from_uci("d2d4")], 0.5)  # a different game
    e._defence(chess.Board())
    assert not e._conv_on and e.contempt == 0.0
    # defence and conversion together: defence's parameters win, and the two never hold at once
    e2 = PuctRS(teacher, dev, **base, contempt=-0.15, defend=0.115, def_contempt=-0.3, def_popp=1.5,
                convert=0.1, conv_contempt=0.15)
    e2._def_last = (s, -0.2)
    nb = chess.Board()
    for m in s:
        nb.push(m)
    nb.push(next(iter(nb.legal_moves))); nb.push(next(iter(nb.legal_moves)))
    e2._defence(nb)
    assert e2._def_on and not e2._conv_on and e2.contempt == -0.3 and e2.popp == 1.5
    s2 = list(nb.move_stack)
    e2._def_last = (s2, 0.2)
    nb.push(next(iter(nb.legal_moves))); nb.push(next(iter(nb.legal_moves)))
    e2._defence(nb)
    assert not e2._def_on and e2._conv_on and e2.contempt == 0.15 and e2.popp == 1.0
    print("2. state machine: on > +convert, held to +conv_off, off below; new game resets; contempt/popp follow; "
          "a contempt change drops the reused tree; defence and conversion exclusive")

    # 3. a game with conversion live
    e = PuctRS(teacher, dev, **base, convert=0.1, conv_off=0.09, conv_contempt=0.3)
    r = game(e, 14, 300, seed=7)
    conv = [x[3].get("convert") for x in r]
    dw, dn = e.last_tree.sums_error()
    assert all(c in (0, 1) for c in conv) and dw < 1e-2 and dn == 0
    print(f"3. live game: {len(r)} searched plies, convert states {conv}, values "
          f"{[round(x[1], 3) for x in r][:10]}...")
    assert any(conv), "conversion never switched on in the live game"
    print("all conversion checks passed")


if __name__ == "__main__":
    main()

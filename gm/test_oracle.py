"""Oracle ceiling arm checks (CPU, small random model, a local Stockfish): --oracle-sf.

    python test_oracle.py SF_BINARY [OLD_PUCT_RS]    # default puct_rs.py.pre_orc

1. off == the frozen source: identical games (defaults; nncache).
2. --oracle-sf with an unreachable margin: every search scores the top moves (info["oracle"]) and the game is identical
   to the plain engine's (visit budget, no deadline: the oracle only reads the tree).
3. margin 0: the played move is always SF's best of the scored candidates; switches happen.
4. a dead helper mid-game: the engine keeps playing (the search's pick), the error reported once.
5. the process exits (every engine closed: the helper's thread must not keep it alive).
"""
import importlib.machinery, importlib.util, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402


def main():
    sf = sys.argv[1]
    dev = torch.device("cpu")
    teacher, _ = models()
    path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "puct_rs.py.pre_orc")
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True, nncache=5000)
    ok = dict(oracle_sf=sf, oracle_depth=6, oracle_cpus="")

    # 1
    for name, kw in (("defaults", dict(nncache=0)), ("nncache", {})):
        r_old = game(old.PuctRS(teacher, dev, **dict(base, **kw)), 10, 256, seed=13)
        r_new = game(PuctRS(teacher, dev, **dict(base, **kw)), 10, 256, seed=13)
        same(r_old, r_new)
        print(f"1. --oracle-sf off == frozen source ({name}): {len(r_new)} plies identical")

    # 2
    r0 = game(PuctRS(teacher, dev, **base), 12, 300, seed=13)
    e = PuctRS(teacher, dev, **base, **ok, oracle_margin=1e12)
    r1 = game(e, 12, 300, seed=13)
    e.close()
    same(r0, r1)
    orc = [x[3].get("oracle") for x in r1]
    assert all(o and o["switch"] == 0 and len(o["cp"]) >= 2 for o in orc), orc[:3]
    print(f"2. unreachable margin: {len(r1)} plies identical to the plain engine, oracle scored on every search "
          f"({np.mean([o['secs'] for o in orc]):.3f} s a move at depth 6)")

    # 3
    e = PuctRS(teacher, dev, **base, **ok, oracle_margin=0)
    r3 = game(e, 12, 300, seed=13)
    e.close()
    sw = 0
    for mv, _, _, info in r3:
        o = info["oracle"]
        best = max(o["cp"].values())
        assert o["cp"][mv.uci() if hasattr(mv, "uci") else str(mv)] == best, (mv, o)
        sw += o["switch"]
    assert sw >= 1, "margin 0 never switched"
    print(f"3. margin 0: the played move is SF's best candidate on all {len(r3)} plies ({sw} switches)")

    # 4
    e = PuctRS(teacher, dev, **base, **ok, oracle_margin=0)
    b = chess.Board()
    mv, info = e.search(b, sims=200)
    e._orc.quit()                                   # the helper dies
    b.push(mv); b.push(next(iter(b.legal_moves)))
    mv2, info2 = e.search(b, sims=200)
    assert mv2 in b.legal_moves and info2.get("oracle", {}).get("error"), info2.get("oracle")
    b.push(mv2); b.push(next(iter(b.legal_moves)))
    mv3, info3 = e.search(b, sims=200)
    assert mv3 in b.legal_moves and "oracle" not in info3
    e.close()
    print("4. dead helper: the engine kept playing, the error reported once, the oracle off afterwards")
    print("all oracle checks passed")


if __name__ == "__main__":
    main()

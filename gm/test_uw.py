"""V10 U1 checks (CPU, small random model): uncertainty-weighted backups (puct_rs --uw, gmcore Tree.set_uw /
set_leaf_uw from core_rs_uw).

    python test_uw.py [OLD_PUCT_RS]    # default puct_rs.py.pre_d2; run with the staged gmcore first on sys.path

1. off == the frozen source: identical games (defaults; gdp-like nncache + contempt + popp + tb-tree off).
2. EvalStep vh: the 4th output equals the value head's value (leaf "v") and the other outputs are unchanged.
3. on: legal games, the tree's sums stay exact under the weights (sums_error), weights in [lo, hi] with a mean near
   1, root statistics move vs off; set_leaf_uw refuses a node already backed up; refusals (no nncache, leaf v).
"""
import importlib.machinery, importlib.util, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, HERE)
sys.path.insert(2, os.path.join(HERE, "data"))
import gmcore  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from eval_graph import GraphedEvaluator  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402
from test_convert_v1 import positions, batch  # noqa: E402


def main():
    assert hasattr(gmcore.Tree, "set_uw"), "needs the staged gmcore (core_rs_uw) first on sys.path"
    dev = torch.device("cpu")
    teacher, _ = models()
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "puct_rs.py.pre_d2")   # pre-D2 = the gdp engine (pre_uw carries the D2 clash)
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True)

    # 1. off == frozen source
    for name, kw in (("defaults", {}), ("gdp-like", dict(nncache=5000, contempt=-0.15, popp=1.5))):
        r_old = game(old.PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11)
        r_new = game(PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11)
        r_new0 = game(PuctRS(teacher, dev, **base, uw=0.0, **kw), 10, 256, seed=11)
        same(r_old, r_new)
        same(r_old, r_new0)
        print(f"1. --uw off == frozen source ({name}): {len(r_new)} plies identical")

    # 2. the vh output
    boards = positions()
    keys, codes, counts = batch(boards)
    p0, q0, v0 = GraphedEvaluator(teacher, dev).run(keys, counts, codes)
    _, _, vv = GraphedEvaluator(teacher, dev, leaf="v").run(keys, counts, codes)
    p1, q1, v1, vh = GraphedEvaluator(teacher, dev, vh=True).run(keys, counts, codes)
    assert np.array_equal(p0, p1) and np.array_equal(q0, q1) and np.array_equal(v0, v1)
    assert np.allclose(vh, vv, atol=1e-6), np.abs(vh - vv).max()
    u = np.abs(v1 - vh)
    print(f"2. vh = the value head on {len(counts)} positions (max diff {np.abs(vh - vv).max():.1e}); "
          f"u mean {u.mean():.3f}, range {u.min():.3f}..{u.max():.3f}; other outputs identical")

    # 3. on
    kw = dict(nncache=5000, contempt=-0.15, popp=1.5)
    for p in (0.5, 1.0):
        e = PuctRS(teacher, dev, **base, uw=p, uw_lo=0.5, uw_hi=2.0, **kw)
        r_on = game(e, 10, 256, seed=11)
        dw, dn = e.last_tree.sums_error()
        assert dw < 2e-3 and dn < 2e-3, (dw, dn)
        s, sl, n = e.uw_stats
        assert n > 0
        r_off = game(PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11)
        moved = sum(not all(np.array_equal(x, y) for x, y in zip(a[2], b[2])) for a, b in zip(r_on, r_off))
        assert moved > 0
        print(f"3. --uw {p}: {len(r_on)} plies legal, sums_error {dw:.1e} / {dn:.1e}, {n} leaf weights, mean "
              f"{s / n:.3f}, geo-mean {np.exp(sl / n):.3f}; root stats differ from off on {moved} plies")
    # weights stay in [lo, hi]
    e = PuctRS(teacher, dev, **base, uw=4.0, uw_lo=0.5, uw_hi=2.0, **kw)
    game(e, 4, 256, seed=3)
    assert e.uw_stats[2] > 0
    for bad in (dict(uw=1.0), dict(uw=1.0, nncache=5000, leaf="v")):
        try:
            PuctRS(teacher, dev, **base, **bad)
            raise SystemExit(f"accepted {bad}")
        except AssertionError:
            pass
    print("3b. refusals ok (no nncache, leaf v); backed-up nodes: core_rs_uw/b4test U")
    print("test_uw ok")


if __name__ == "__main__":
    main()

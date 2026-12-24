"""V10 A6 checks (CPU, small random model): --draw-kappa (Lc0's WDL draw score, always on).

    python test_draw_kappa.py [OLD_PUCT_RS]    # default puct_rs.py.pre_a6

1. off == the frozen source: identical games with defaults, the evaluation cache, gd15's contempt, and C1 v1
   (--conv-kappa live, the generalised shift must give the same numbers).
2. the shift: value and every Q rise by kappa x P(draw) where we are to move and fall by it where the opponent is, on
   every position, on the plain path and the cache path; priors untouched.
3. a live game (contempt -kappa, nncache, reuse): legal moves, exact sums, the tree reused; refusals: --draw-kappa
   without --contempt -kappa, with --defend, with a model without the wdl head.
"""
import importlib.machinery, importlib.util, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from puct_rs import PuctRS  # noqa: E402
from eval_graph import GraphedEvaluator  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402
from test_convert_v1 import wdl_model, positions, batch  # noqa: E402


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    tw = wdl_model(teacher)
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "puct_rs.py.pre_a6")
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True)

    # 1. off == frozen source
    for name, net, kw, sh in (("defaults", teacher, {}, 0.0), ("nncache", teacher, dict(nncache=5000), 0.0),
                              ("gd15 contempt", teacher, dict(nncache=5000, contempt=-0.15), 0.0),
                              ("C1 v1 live", tw, dict(convert=0.1, conv_off=0.09, conv_contempt=0.3, conv_kappa=0.15,
                                                      nncache=5000), 0.2)):
        r_old = game(old.PuctRS(net, dev, **base, **kw), 10, 256, seed=11, shift=sh)
        r_new = game(PuctRS(net, dev, **base, **kw), 10, 256, seed=11, shift=sh)
        same(r_old, r_new)
        extra = ""
        if "conv_kappa" in kw:
            pds = [x[3].get("conv_pd") for x in r_new if "conv_pd" in x[3]]
            assert pds and pds == [x[3].get("conv_pd") for x in r_old if "conv_pd" in x[3]]
            extra = f", conv_pd on {len(pds)} plies identical"
        print(f"1. --draw-kappa off == frozen source ({name}): {len(r_new)} plies identical{extra}")

    # 2. the shift
    boards = positions()
    keys, codes, counts = batch(boards)
    p0, q0, v0 = GraphedEvaluator(tw, dev).run(keys, counts, codes)
    _, _, _, pd = GraphedEvaluator(tw, dev, draw=True).run(keys, counts, codes)
    k = 0.15
    for nn in (0, 5000):
        e = PuctRS(tw, dev, **base, contempt=-k, draw_kappa=k, nncache=nn)
        for root_black in (False, True):
            e._root_black = root_black
            pr, qv, val, _ = e._anchor_q0(keys, codes, counts, None)
            ours = np.array([b.turn == (chess.BLACK if root_black else chess.WHITE) for b in boards])
            d = np.where(ours, k, -k) * pd.astype(np.float64)
            assert ours.any() and (~ours).any()
            assert np.array_equal(pr, p0)
            assert np.allclose(val, np.clip(v0 + d, -1, 1), atol=1e-6)
            assert np.allclose(qv, np.clip(q0 + np.repeat(d, counts), -1, 1), atol=1e-6)
    print(f"2. shift: value and Q +/- {k} x P(draw) on our / their positions, always; cache path the same; priors untouched")

    # 3. live game + refusals
    e = PuctRS(tw, dev, **base, contempt=-k, draw_kappa=k, nncache=5000)
    r = game(e, 14, 256, seed=11)
    dw, dn = e.last_tree.sums_error()
    assert dw < 1e-2 and dn == 0 and len(r) >= 10
    r0 = game(PuctRS(tw, dev, **base, contempt=-k, nncache=5000), 14, 256, seed=11)
    moved = sum(1 for a, b in zip(r, r0) if not all(np.array_equal(x, y) for x, y in zip(a[2], b[2])))
    assert moved >= 1
    for bad, kw in (("no contempt", dict(draw_kappa=k)), ("contempt mismatch", dict(draw_kappa=k, contempt=-0.1)),
                    ("defend", dict(draw_kappa=k, contempt=-k, defend=0.1)),
                    ("no wdl head", dict(draw_kappa=k, contempt=-k, net=teacher))):
        net = kw.pop("net", tw)
        try:
            PuctRS(net, dev, **base, **kw)
            raise SystemExit(f"FAIL: --draw-kappa accepted with {bad}")
        except AssertionError:
            pass
    print(f"3. live game: {len(r)} plies, sums exact, root statistics differ from gd15's on {moved} plies; "
          f"refused without --contempt -kappa, with a mismatch, with --defend, without the wdl head")
    print("all draw-kappa checks passed")


if __name__ == "__main__":
    main()

"""Checks for the PuctRS / eval_graph search options (CPU, small random model).
1. puct_rs / eval_graph with their defaults == saved older copies of their sources: identical root
   statistics on FENS (PuctRS, eager path) and identical evaluator outputs (EvalStep, ptemp 1).
2. ptemp: priors == softmax(policy logits / ptemp) over the legal moves; Q and leaf values unchanged.
3. leaf=mix runs through PuctRS and differs from leaf=q.
    python test_custom_w1.py OLD_DIR   # OLD_DIR holds eval_graph.pre_w1.py and puct_rs.pre_w1.py
"""
import importlib.util, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import eval_graph  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import FENS, models, stats  # noqa: E402
import gmcore  # noqa: E402


def load_old(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def batch_inputs():
    keys, counts, codes = [], [], []
    for f in FENS:
        t = gmcore.Tree(f, [])
        keys.append(np.frombuffer(t.root_key(), np.uint8)); rc = np.asarray(t.root_legal(), np.int64)
        counts.append(len(rc)); codes.append(rc)
    return np.stack(keys), np.array(counts), np.concatenate(codes)


def main():
    old = sys.argv[1]
    dev = torch.device("cpu")
    teacher, _ = models()
    boards = [chess.Board(f) for f in FENS]

    # 1a. PuctRS defaults vs the saved older PuctRS: identical root statistics
    old_pr = load_old(os.path.join(old, "puct_rs.pre_w1.py"), "puct_rs_old")
    for b in boards:
        e_new = PuctRS(teacher, dev, sims=256, syzygy=None, graphs=False)
        e_old = old_pr.PuctRS(teacher, dev, sims=256, syzygy=None, graphs=False)
        m1, i1 = e_new.search(b.copy(), sims=256); m2, i2 = e_old.search(b.copy(), sims=256)
        if not hasattr(e_new, "last_tree"):          # mate in one / single move: no tree
            assert m1 == m2 and i1 == i2 and not hasattr(e_old, "last_tree"), b.fen()
            continue
        s1, s2 = stats(e_new), stats(e_old)
        assert m1 == m2 and all(np.array_equal(x, y) for x, y in zip(s1, s2)), b.fen()
    print("1a ok: PuctRS defaults identical to the pre-change source on", len(boards), "positions")

    # 1b. EvalStep ptemp 1 vs the saved older EvalStep: identical outputs
    old_eg = load_old(os.path.join(old, "eval_graph.pre_w1.py"), "eval_graph_old")
    keys, counts, codes = batch_inputs()
    for leaf in ("q", "mix"):
        a = eval_graph.GraphedEvaluator(teacher, dev, graphs=False, leaf=leaf).run(keys, counts, codes)
        b_ = old_eg.GraphedEvaluator(teacher, dev, graphs=False, leaf=leaf).run(keys, counts, codes)
        assert all(np.array_equal(x, y) for x, y in zip(a, b_)), leaf
    print("1b ok: evaluator outputs identical to the pre-change source (leaf q and mix)")

    # 2. ptemp: priors = softmax(logits / t); Q and leaf values unchanged
    base = eval_graph.GraphedEvaluator(teacher, dev, graphs=False).run(keys, counts, codes)
    for t in (0.7, 1.4, 2.0):
        pr, qv, val = eval_graph.GraphedEvaluator(teacher, dev, graphs=False, ptemp=t).run(keys, counts, codes)
        assert np.array_equal(qv, base[1]) and np.array_equal(val, base[2])
        off = np.r_[0, np.cumsum(counts)]
        for i in range(len(counts)):
            p0 = base[0][off[i]:off[i + 1]].astype(np.float64); p1 = pr[off[i]:off[i + 1]].astype(np.float64)
            want = np.exp(np.log(p0) / t); want /= want.sum()       # softmax(l/t) from softmax(l)
            assert np.allclose(p1, want, atol=2e-5), (t, i, np.abs(p1 - want).max())
    print("2 ok: ptemp rescales the priors exactly; Q and leaf values untouched")

    # 3. leaf=mix through PuctRS
    b = boards[3]
    eq = PuctRS(teacher, dev, sims=256, syzygy=None, graphs=False, leaf="q"); eq.search(b.copy(), sims=256)
    em = PuctRS(teacher, dev, sims=256, syzygy=None, graphs=False, leaf="mix"); em.search(b.copy(), sims=256)
    assert not np.array_equal(stats(eq)[2], stats(em)[2]), "leaf=mix changed nothing"
    print("3 ok: leaf=mix runs and changes the search")
    print("ALL OK")


if __name__ == "__main__":
    main()

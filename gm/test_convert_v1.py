"""V10 C1 v1 checks (CPU, small random model): the draw evaluator (eval_graph draw=True) and --conv-kappa.

    python test_convert_v1.py [OLD_PUCT_RS]    # default puct_rs.py.pre_c1v1 (before --conv-kappa)

1. --conv-kappa off == the frozen source on the graphed path: identical moves, values and root statistics over a game,
   with defaults, with the evaluation cache, and with conversion v0 live; a model carrying the wdl head plays the same.
2. the draw evaluator: priors, Q and value bit-identical to the plain evaluator; P(draw) = softmax of the wdl head.
3. the shift: while converting, value and every Q of a position drop by kappa x P(draw) where we are to move and rise by
   it where the opponent is; nothing changes while conversion is off; the cache path gives the same numbers.
4. a live game with --conv-kappa: legal moves, exact sums, conv_pd reported while converting, and the state machine
   reads the raw value (reported value + kappa x root P(draw)); emit_draw is left off on the model.
"""
import importlib.machinery, importlib.util, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from puct_rs import PuctRS  # noqa: E402
import mars_tree  # noqa: E402
from eval_graph import GraphedEvaluator  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402


def wdl_model(teacher):
    from model import MambaGM, GMConfig
    cfg = dict(teacher.cfg.__dict__) if hasattr(teacher, "cfg") else None
    assert cfg is not None, "MambaGM keeps its cfg"
    cfg["aux_heads"] = "wdl"
    m = MambaGM(GMConfig(**cfg)).eval()
    missing, unexpected = m.load_state_dict(teacher.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("wdl_head.") for k in missing), (missing, unexpected)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in m.wdl_head.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.5)     # a head whose P(draw) varies by position
    return m


def positions():
    rng = np.random.default_rng(5)
    out, b = [], chess.Board()
    for _ in range(40):
        if b.is_game_over():
            b = chess.Board()
        out.append(b.copy())
        ms = list(b.legal_moves)
        b.push(ms[int(rng.integers(len(ms)))])
    return out


def batch(boards):
    ts = [mars_tree.gmcore.Tree(b.fen(), None) for b in boards]
    lg = [np.asarray(t.root_legal(), np.int64) for t in ts]
    keys = np.ascontiguousarray(np.stack([np.frombuffer(t.root_key(), np.uint8) for t in ts]))
    return keys, np.concatenate(lg), np.array([len(x) for x in lg], np.int64)


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    tw = wdl_model(teacher)
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "puct_rs.py.pre_c1v1")
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True)

    # 1. off == frozen source (graphed path)
    for name, kw, sh in (("defaults", {}, 0.0), ("nncache", dict(nncache=5000), 0.0),
                         ("convert v0", dict(convert=0.1, conv_off=0.09, conv_contempt=0.3), 0.2)):
        r_old = game(old.PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11, shift=sh)
        r_new = game(PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11, shift=sh)
        r_w = game(PuctRS(tw, dev, **base, **kw), 10, 256, seed=11, shift=sh)
        same(r_old, r_new); same(r_old, r_w)
        extra = ""
        if "convert" in kw:
            conv = [x[3].get("convert") for x in r_new]
            assert any(conv), conv
            extra = f", convert states {conv}"
        print(f"1. --conv-kappa off == frozen source ({name}): {len(r_new)} plies identical, wdl-head model too{extra}")
    assert tw.emit_draw is False

    # 2. the draw evaluator
    boards = positions()
    keys, codes, counts = batch(boards)
    p0, q0, v0 = GraphedEvaluator(tw, dev).run(keys, counts, codes)
    p1, q1, v1, pd = GraphedEvaluator(tw, dev, draw=True).run(keys, counts, codes)
    assert np.array_equal(p0, p1) and np.array_equal(q0, q1) and np.array_equal(v0, v1)
    from loader import decode  # noqa: F401  (the evaluator decodes keys itself; reference via the extras forward)
    from mars_tree import decode_board_graph
    with torch.no_grad():
        pieces, glob, ep = decode_board_graph(torch.from_numpy(keys.astype(np.int64)))
        ref = torch.softmax(tw(pieces, glob, ep, extras=True)["wdl"].float(), 1)[:, 1].numpy()
    assert np.allclose(pd, ref, atol=1e-5), np.abs(pd - ref).max()
    assert tw.emit_draw is False and pd.std() > 0.01, pd.std()
    print(f"2. draw evaluator: priors / Q / value bit-identical; P(draw) = softmax(wdl head) "
          f"(range {pd.min():.3f}..{pd.max():.3f})")

    # 3. the shift
    k = 0.2
    for nn in (0, 5000):
        e = PuctRS(tw, dev, **base, convert=0.1, conv_kappa=k, nncache=nn)
        e._root_black = False
        e._conv_on = False
        a = e._anchor_q0(keys, codes, counts, None)
        assert np.array_equal(a[0], p0) and np.array_equal(a[1], q0) and np.array_equal(a[2], v0)
        for root_black in (False, True):
            e._root_black, e._conv_on = root_black, True
            pr, qv, val, _ = e._anchor_q0(keys, codes, counts, None)
            ours = np.array([b.turn == (chess.BLACK if root_black else chess.WHITE) for b in boards])
            d = np.where(ours, -k, k) * pd.astype(np.float64)
            assert np.array_equal(pr, p0)
            assert np.allclose(val, np.clip(v0 + d, -1, 1), atol=1e-6)
            assert np.allclose(qv, np.clip(q0 + np.repeat(d, counts), -1, 1), atol=1e-6)
            assert ours.any() and (~ours).any()
        e._conv_on = False
        a = e._anchor_q0(keys, codes, counts, None)
        assert np.array_equal(a[1], q0) and np.array_equal(a[2], v0)
    print(f"3. shift: value and Q -/+ {k} x P(draw) on our / their positions while converting, raw otherwise; "
          f"cache path the same")

    # 4. live game
    e = PuctRS(tw, dev, **base, convert=0.1, conv_off=0.09, conv_contempt=0.3, conv_kappa=0.15, nncache=5000)
    r = game(e, 14, 256, seed=11, shift=0.2)
    conv = [x[3].get("convert") for x in r]
    dw, dn = e.last_tree.sums_error()
    assert all(c in (0, 1) for c in conv) and dw < 1e-2 and dn == 0
    assert any(conv), conv
    with_pd = [x for x in r if "conv_pd" in x[3]]
    assert with_pd and all(x[3]["convert"] == 1 for x in with_pd)
    # the raw value of the last searched move is what the state machine holds
    last = r[-1][3]
    if "conv_pd" in last:
        assert abs(e._def_last[1] - (last["value"] + 0.15 * e._root_pd(e.last_tree) + 0.2)) < 1e-6   # + game()'s shift
    assert tw.emit_draw is False
    print(f"4. live game: {len(r)} plies, convert {conv}, conv_pd {[x[3]['conv_pd'] for x in with_pd][:6]}...")
    print("all conversion v1 checks passed")


if __name__ == "__main__":
    main()

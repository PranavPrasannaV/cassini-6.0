"""Evaluator v3 loader checks (CPU): bt4_merge with the --topk arrays, and Bt4Loader's
q_src / v_src teacher modes on a real train slice with synthetic BT4 labels.

    python test_bt4_v3.py SLICE_PREFIX WORKDIR      # e.g. scratch/slt/tr scratch/v3test

Checks: (1) the default loader is unchanged, bit for bit, whether or not the pack carries the
extra arrays; (2) q_src=bt4 puts BT4's Q exactly on BT4's moves and nothing else; (3) q_src=mix
is the stated arithmetic where BT4 looked and Stockfish elsewhere, with every legal move masked
in; (4) v_src=bt4 / mix; (5) packs without the arrays refuse the new modes, parts with different
arrays refuse to merge; (6) train.py's losses run on every mode with a small model.
"""
import argparse, os, shutil, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from loader import Bt4Loader, bt4_merge, load_packed, move_index  # noqa: E402

TOPK = 8
BT4_DTYPE = np.dtype([("wdl", "<f4", (3,)), ("q", "<f4"), ("m", "<f4")])   # data/bt4_label.py BT4_DTYPE


def make_parts(src, out, with_k, rng):
    """Two tiling parts of the slice [1000, 4500) with a policy; with_k adds BT4's top-8 Q, qmask
    and the per-position struct. Returns the dense ground truth per source move / position."""
    boards, offsets, moves, win = load_packed(src)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    truth = {}
    for s, n in ((1000, 2000), (3000, 1500)):
        lo, hi = int(offsets[s]), int(offsets[s + n])
        o = np.asarray(offsets[s:s + n + 1]) - lo
        pol = rng.integers(1, 65535, hi - lo).astype(np.uint16)
        qmask = np.zeros(hi - lo, np.uint8)
        bwin = np.zeros(hi - lo, np.uint16)
        for i in range(n):
            a, b = int(o[i]), int(o[i + 1])
            k = min(TOPK, b - a)
            pick = a + rng.permutation(b - a)[:k]
            qmask[pick] = 1
            bwin[pick] = rng.integers(0, 65536, k)
        bt4 = np.zeros(n, BT4_DTYPE)
        bt4["q"] = rng.uniform(-1, 1, n).astype(np.float32)
        bt4["m"] = rng.uniform(0, 200, n).astype(np.float32)
        tag = f"p{s}_{n}" + (f"_k{TOPK}" if with_k else "")
        np.save(os.path.join(out, tag + ".offsets.npy"), o)
        np.save(os.path.join(out, tag + ".pol.npy"), pol)
        if with_k:
            np.save(os.path.join(out, tag + ".win.npy"), bwin)
            np.save(os.path.join(out, tag + ".qmask.npy"), qmask)
            np.save(os.path.join(out, tag + ".bt4.npy"), bt4)
        for i in range(n):
            a, b = int(o[i]), int(o[i + 1])
            truth[s + i] = (np.asarray(moves[lo + a:lo + b]), np.asarray(win[lo + a:lo + b]),
                            bwin[a:b], qmask[a:b], float(bt4["q"][i]))
    return truth


def same_batch(x, y):
    for k in x:
        a, b = x[k], y[k]
        if a is None or b is None:
            assert a is None and b is None, k
        else:
            assert torch.equal(a, b), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("work")
    a = ap.parse_args()
    dev = torch.device("cpu")
    rng = np.random.default_rng(7)
    shutil.rmtree(a.work, ignore_errors=True)
    pa, pb = os.path.join(a.work, "plain"), os.path.join(a.work, "topk")
    make_parts(a.slice, pa, False, np.random.default_rng(7))
    truth = make_parts(a.slice, pb, True, np.random.default_rng(7))     # same policy as the plain parts
    ma = bt4_merge(pa, os.path.join(a.work, "A"))
    mb = bt4_merge(pb, os.path.join(a.work, "B"))
    assert ma["keys"] == [] and mb["keys"] == ["win", "qmask", "bt4"], (ma, mb)
    assert ma["start"] == mb["start"] == 1000 and ma["n"] == mb["n"] == 3500
    # merged arrays are the parts in order
    o = np.load(os.path.join(a.work, "B.offsets.npy")); bw = np.load(os.path.join(a.work, "B.win.npy"))
    qm = np.load(os.path.join(a.work, "B.qmask.npy")); bt = np.load(os.path.join(a.work, "B.bt4.npy"))
    assert len(bt) == 3500 and len(bw) == len(qm) == int(o[-1])
    for i in (0, 1999, 2000, 3499):
        mv, w, tw, tq, q = truth[1000 + i]
        s, e = int(o[i]), int(o[i + 1])
        assert np.array_equal(bw[s:e], tw) and np.array_equal(qm[s:e], tq) and bt["q"][i] == np.float32(q), i
    print("1. bt4_merge: plain and --topk parts merge; keys recorded; arrays tile in order")

    B = 128
    A, Bp = os.path.join(a.work, "A"), os.path.join(a.work, "B")
    la = Bt4Loader(A, a.slice, B, dev, start=0)
    lb = Bt4Loader(Bp, a.slice, B, dev, start=0)
    for _ in range(4):
        same_batch(next(la), next(lb))
    la.close(); lb.close()
    print("2. default (sf/sf) batches identical with and without the extra arrays")

    def check(mode_q, mode_v, mix, n_batches=3):
        L = Bt4Loader(Bp, a.slice, B, dev, q_src=mode_q, v_src=mode_v, mix=mix, start=0)
        ref = Bt4Loader(Bp, a.slice, B, dev, start=0)
        perm = np.random.default_rng(0).permutation(3500)
        for bi in range(n_batches):
            b, r = next(L), next(ref)
            idx = np.sort(perm[bi * B:(bi + 1) * B])
            for k in ("pieces", "glob", "ep_sq", "legal", "pol", "ptgt", "pmask"):
                assert torch.equal(b[k], r[k]), k
            black = b["glob"][:, 14].bool()
            for rrow, pos in enumerate(idx):
                mv, w, tw, tq, q = truth[1000 + int(pos)]
                mi = move_index(torch.from_numpy(mv.astype(np.int64)), black[rrow].expand(len(mv)))
                legal = b["legal"][rrow]
                assert legal.sum().item() == len(mv) and legal[mi].all()
                sf = torch.from_numpy(w.astype(np.float32)) / 65535.0
                bq = torch.from_numpy(tw.astype(np.float32)) / 65535.0
                m = torch.from_numpy(tq.astype(bool))
                if mode_q == "bt4":
                    exp_w = torch.where(m, bq, torch.zeros_like(bq))
                    assert torch.equal(b["qmask"][rrow][mi], m) and b["qmask"][rrow].sum() == m.sum()
                elif mode_q == "mix":
                    exp_w = torch.where(m, mix * bq + (1 - mix) * sf, sf)
                    assert torch.equal(b["qmask"][rrow], legal)
                else:
                    exp_w = sf
                    assert torch.equal(b["qmask"][rrow], legal)
                assert torch.allclose(b["win"][rrow][mi], exp_w, atol=1e-6), (mode_q, rrow)
                assert b["win"][rrow][~legal].abs().sum() == 0
                vb = min(max((1 + q) / 2, 0.0), 1.0); vs = float(r["vt"][rrow])
                exp_v = {"sf": vs, "bt4": vb, "mix": mix * vb + (1 - mix) * vs}[mode_v]
                assert abs(float(b["vt"][rrow]) - exp_v) < 1e-6, (mode_v, rrow)
        L.close(); ref.close()

    check("bt4", "sf", 0.5)
    print("3. q_src=bt4: BT4's Q exactly on BT4's moves, qmask = BT4's, value untouched")
    check("mix", "sf", 0.3)
    print("4. q_src=mix: mix * BT4 + (1 - mix) * Stockfish on BT4's moves, Stockfish elsewhere, all legal masked in")
    check("sf", "bt4", 0.5); check("mix", "mix", 0.25); check("bt4", "bt4", 0.5)
    print("5. v_src=bt4 / mix and the combined modes")

    for kw in (dict(q_src="bt4"), dict(v_src="mix"), dict(q_src="mix", v_src="bt4")):
        try:
            Bt4Loader(A, a.slice, B, dev, **kw); raise SystemExit(f"FAIL: plain pack accepted {kw}")
        except ValueError as e:
            assert "needs" in str(e), e
    for kw in (dict(q_src="x"), dict(mix=1.5)):
        try:
            Bt4Loader(Bp, a.slice, B, dev, **kw); raise SystemExit(f"FAIL: accepted {kw}")
        except ValueError:
            pass
    mixed = os.path.join(a.work, "mixed"); os.makedirs(mixed)
    for f in os.listdir(pa):
        if f.startswith("p1000_"):
            shutil.copy(os.path.join(pa, f), mixed)
    for f in os.listdir(pb):
        if f.startswith("p3000_"):
            shutil.copy(os.path.join(pb, f), mixed)
    try:
        bt4_merge(mixed, os.path.join(a.work, "M")); raise SystemExit("FAIL: parts with different arrays merged")
    except SystemExit as e:
        assert "arrays" in str(e), e
    print("6. refusals: new modes on a plain pack, bad mode / mix, parts with different arrays")

    sys.path.insert(0, HERE)
    from test_marsT_v2 import models
    from train import losses
    model, _ = models()
    args = argparse.Namespace(tau=0.03, w_q=1.0, w_v=1.0, w_ml=0.1, overest=1.0, q_bins=0)
    for mq, mv_ in (("sf", "sf"), ("bt4", "bt4"), ("mix", "mix")):
        L = Bt4Loader(Bp, a.slice, 32, dev, q_src=mq, v_src=mv_, start=0)
        res = losses(model, next(L), args)
        out = next(x for x in (res if isinstance(res, tuple) else (res,)) if isinstance(x, dict))
        L.close()
        assert all(torch.isfinite(v).all() for v in out.values() if torch.is_tensor(v)), (mq, mv_)
        print(f"   losses {mq}/{mv_}: " + " ".join(f"{k}={float(v):.4f}" for k, v in out.items() if k.startswith("l_")))
    print("7. train.py losses finite on every mode")
    print("all evaluator v3 loader checks passed")


if __name__ == "__main__":
    main()

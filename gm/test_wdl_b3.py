"""V10 B3 draw-head checks (CPU, 2026-11-07): BT4's win / draw / loss through Bt4Loader (wdl_src), the model's wdl
aux head (extras and the opt-in emit_draw plain forward) and train.py's l_wdl, on a real packed slice with
synthetic BT4 labels.

    python test_wdl_b3.py SLICE_PREFIX WORKDIR

Checks: (1) wdl_src=bt4 leaves every other batch key bit-identical to the default loader; (2) b["wdlt"] is BT4's
wdl of that position, normalised, and b["wdlmask"] marks the rows whose three sum to more than 0.5; (3) refusals
(bad mode, a pack without the bt4 array); (4) a model with aux_heads="wdl" has the default model's other parameters
bit for bit and the same plain forward; emit_draw adds the (B, 3) logits and leaves the first three outputs alone;
(5) losses adds a finite l_wdl and leaves l_pol / l_q / l_v unchanged; (6) a step on l_wdl alone moves only the
wdl head.
"""
import argparse, os, shutil, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from loader import Bt4Loader, bt4_merge, load_packed  # noqa: E402

TOPK = 8
BT4_DTYPE = np.dtype([("wdl", "<f4", (3,)), ("q", "<f4"), ("m", "<f4")])   # data/bt4_label.py BT4_DTYPE
S, N = 500, 2000


def make_part(src, out, with_bt4, rng):
    boards, offsets, moves, win = load_packed(src)
    os.makedirs(out, exist_ok=True)
    lo, hi = int(offsets[S]), int(offsets[S + N])
    o = np.asarray(offsets[S:S + N + 1]) - lo
    pol = rng.integers(1, 65535, hi - lo).astype(np.uint16)
    qmask = np.zeros(hi - lo, np.uint8)
    bwin = np.zeros(hi - lo, np.uint16)
    for i in range(N):
        a, b = int(o[i]), int(o[i + 1])
        k = min(TOPK, b - a)
        pick = a + rng.permutation(b - a)[:k]
        qmask[pick] = 1
        bwin[pick] = rng.integers(0, 65536, k)
    bt4 = np.zeros(N, BT4_DTYPE)
    w = rng.dirichlet([1.0, 1.0, 1.0], N).astype(np.float32)
    w[rng.random(N) < 0.1] = 0.0                     # rows without a wdl label: masked out
    bt4["wdl"] = w
    bt4["q"] = (w[:, 0] - w[:, 2]).astype(np.float32)
    bt4["m"] = rng.uniform(0, 200, N).astype(np.float32)
    tag = f"p{S}_{N}" + (f"_k{TOPK}" if with_bt4 else "")
    np.save(os.path.join(out, tag + ".offsets.npy"), o)
    np.save(os.path.join(out, tag + ".pol.npy"), pol)
    if with_bt4:
        np.save(os.path.join(out, tag + ".win.npy"), bwin)
        np.save(os.path.join(out, tag + ".qmask.npy"), qmask)
        np.save(os.path.join(out, tag + ".bt4.npy"), bt4)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slice")
    ap.add_argument("work")
    a = ap.parse_args()
    dev = torch.device("cpu")
    shutil.rmtree(a.work, ignore_errors=True)
    pa, pb = os.path.join(a.work, "plain"), os.path.join(a.work, "topk")
    make_part(a.slice, pa, False, np.random.default_rng(7))
    truth = make_part(a.slice, pb, True, np.random.default_rng(7))
    bt4_merge(pa, os.path.join(a.work, "A"))
    mb = bt4_merge(pb, os.path.join(a.work, "B"))
    assert "bt4" in mb["keys"], mb
    A, Bp = os.path.join(a.work, "A"), os.path.join(a.work, "B")

    B = 128
    perm = np.random.default_rng(0).permutation(N)          # the loader's epoch-0 order (test_bt4_v3)
    L = Bt4Loader(Bp, a.slice, B, dev, wdl_src="bt4", start=0)
    ref = Bt4Loader(Bp, a.slice, B, dev, start=0)
    n_mask = 0
    for bi in range(4):
        b, r = next(L), next(ref)
        assert set(b) - set(r) == {"wdlt", "wdlmask"}, set(b) ^ set(r)
        for k in r:
            if r[k] is None:
                assert b[k] is None, k
            else:
                assert torch.equal(b[k], r[k]), k
        idx = np.sort(perm[bi * B:(bi + 1) * B])
        w = torch.from_numpy(truth[idx])
        m = w.sum(-1) > 0.5
        assert torch.equal(b["wdlmask"], m), bi
        exp = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
        assert torch.allclose(b["wdlt"][m], exp[m], atol=1e-6), bi
        assert torch.allclose(b["wdlt"][m].sum(-1), torch.ones(int(m.sum())), atol=1e-5)
        n_mask += int((~m).sum())
    L.close(); ref.close()
    assert n_mask > 0, "the synthetic labels should include masked rows"
    print(f"1-2. wdl_src=bt4: other keys bit-identical; wdlt = BT4's wdl normalised; {n_mask} unlabelled rows masked")

    for path, kw in ((A, dict(wdl_src="bt4")), (Bp, dict(wdl_src="sf"))):
        try:
            Bt4Loader(path, a.slice, B, dev, **kw)
            raise SystemExit(f"FAIL: accepted {kw} on {os.path.basename(path)}")
        except ValueError:
            pass
    print("3. refusals: wdl_src=bt4 on a pack without bt4, an unknown wdl_src")

    from model import MambaGM, GMConfig
    from train import losses
    cfg = dict(d_model=64, n_layer=2, d_state=8, mimo_p=1, d_head=16)
    torch.manual_seed(0)
    m0 = MambaGM(GMConfig(**cfg)).eval()
    torch.manual_seed(0)
    m1 = MambaGM(GMConfig(aux_heads="wdl", **cfg)).eval()
    s0, s1 = m0.state_dict(), m1.state_dict()
    assert set(s1) - set(s0) == {k for k in s1 if k.startswith("wdl_head.")} and set(s0) <= set(s1)
    assert all(torch.equal(s0[k], s1[k]) for k in s0)
    L = Bt4Loader(Bp, a.slice, 16, dev, wdl_src="bt4", start=0)
    b = next(L)
    L.close()
    with torch.no_grad():
        o0 = m0(b["pieces"], b["glob"], b["ep_sq"])
        o1 = m1(b["pieces"], b["glob"], b["ep_sq"])
        assert len(o0) == len(o1) == 3 and all(torch.equal(x, y) for x, y in zip(o0, o1))
        m1.emit_draw = True
        o2 = m1(b["pieces"], b["glob"], b["ep_sq"])
        m1.emit_draw = False
        assert len(o2) == 4 and o2[3].shape == (16, 3) and all(torch.equal(x, y) for x, y in zip(o0, o2[:3]))
        ex = m1(b["pieces"], b["glob"], b["ep_sq"], extras=True)
        assert ex["wdl"].shape == (16, 3) and torch.allclose(ex["wdl"], o2[3], atol=1e-5)
        m0.emit_draw = True                         # no head: emit_draw is inert
        assert len(m0(b["pieces"], b["glob"], b["ep_sq"])) == 3
        m0.emit_draw = False
    print("4. aux wdl head: other parameters and plain forward bit-identical; emit_draw adds (B, 3) logits")

    args = argparse.Namespace(tau=0.03, w_q=1.0, w_v=1.0, w_ml=0.1, overest=1.0, q_bins=0, w_wdl=1.0)
    with torch.no_grad():
        r0 = losses(m0, b, args)
        r1 = losses(m1, b, args)
    d0 = next(x for x in (r0 if isinstance(r0, tuple) else (r0,)) if isinstance(x, dict))
    d1 = next(x for x in (r1 if isinstance(r1, tuple) else (r1,)) if isinstance(x, dict))
    assert "l_wdl" not in d0 and "l_wdl" in d1 and torch.isfinite(d1["l_wdl"])
    assert 0.3 < float(d1["l_wdl"]) < 3.0, float(d1["l_wdl"])     # ~ln 3 for a fresh head
    for k in ("l_pol", "l_q", "l_v"):
        assert torch.equal(d0[k], d1[k]), k
    print(f"5. losses: l_wdl = {float(d1['l_wdl']):.4f} (fresh head, ln 3 = 1.0986); l_pol / l_q / l_v unchanged")

    m1.train()
    before = {k: v.clone() for k, v in m1.state_dict().items()}
    opt = torch.optim.SGD(m1.parameters(), lr=0.5)
    for _ in range(20):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ex = m1(b["pieces"], b["glob"], b["ep_sq"], extras=True)
        wm = b["wdlmask"].float()
        l = (-(b["wdlt"] * ex["wdl"].float().log_softmax(-1)).sum(-1) * wm).sum() / wm.sum()
        opt.zero_grad()
        l.backward()
        for k, p in m1.named_parameters():
            if not k.startswith("wdl_head."):
                p.grad = None                        # --train-only wdl_head.
        opt.step()
    after = m1.state_dict()
    moved = {k for k in after if not torch.equal(before[k], after[k])}
    assert moved and all(k.startswith("wdl_head.") for k in moved), moved
    print(f"6. frozen-trunk steps: l_wdl {float(d1['l_wdl']):.4f} -> {float(l):.4f}; only wdl_head moved")
    print("all B3 draw-head checks passed")


if __name__ == "__main__":
    main()

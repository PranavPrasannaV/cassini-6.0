"""BT4 labels on positions of another pack (bt4_label.py run on a slice of an Lc0 pack) -> one Lc0-layout pack that
train.py mixes into every batch with --lc0b /mnt/data/c4m_NAME --lc0b-frac F --lc0b-root-w 1.0 (V10, 2026-11-20).

Why: v6 learned BT4 only on ChessBench (Lichess) positions; this carries the same teacher (BT4-it332, the same
labeller, top-K child Q) to engine-like positions (Lc0 self-play, lc7merged/*), as loader.Lc0Loader rows:

  boards / offsets / moves   the source slice (slice_pack.py), unchanged
  win      zeros (Lc0 convention; qall / qmask carry the Q targets)
  pol      BT4's policy (softmax of the raw logits over the legal moves, T = 1)  = the label's pol
  qall     BT4's child-evaluated expected score of the top-K moves (round(Q * 65535)) = the label's win
  qmask    1 on those K moves                                                     = the label's qmask
  lc0      root_q = BT4 q (W - L), root_d = BT4 D; best = BT4's highest-policy move with q / d of the root;
           played = best; result_q / result_d = root (so any --lc0b-root-w gives BT4's value); plies_left = BT4 m

With --lc0b-root-w 1.0 the value target is (1 + q) / 2, BT4's expected score, the target of v6's own BT4 rows
(Bt4Loader v_src=bt4); policy and Q are the same arrays Bt4Loader reads. Only the position source differs.

    python xbt4_pack.py OUT_PREFIX SLICE_PREFIX:LABEL_PREFIX [SLICE_PREFIX:LABEL_PREFIX ...]
    python xbt4_pack.py --selfcheck
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lc0_v6 import LC0_DTYPE, _NpyAppender  # noqa: E402

BT4_DTYPE = np.dtype([("wdl", "<f4", (3,)), ("q", "<f4"), ("m", "<f4")])     # = bt4_label.BT4_DTYPE
STEP = 1 << 22          # positions per block (RAM bound)


def convert(pairs, out):
    f = {"boards": _NpyAppender(out + ".boards.npy", np.uint8, (35,)),
         "offsets": _NpyAppender(out + ".offsets.npy", np.int64),
         "moves": _NpyAppender(out + ".moves.npy", np.uint16),
         "win": _NpyAppender(out + ".win.npy", np.uint16),
         "pol": _NpyAppender(out + ".pol.npy", np.uint16),
         "qall": _NpyAppender(out + ".qall.npy", np.uint16),
         "qmask": _NpyAppender(out + ".qmask.npy", np.uint8),
         "lc0": _NpyAppender(out + ".lc0.npy", LC0_DTYPE)}
    f["offsets"].append(np.zeros(1, np.int64))
    base, stats = 0, {"parts": [], "positions": 0, "moves": 0}
    for sp, lp in pairs:
        boards = np.load(sp + ".boards.npy", mmap_mode="r")
        so = np.load(sp + ".offsets.npy", mmap_mode="r")
        mv = np.load(sp + ".moves.npy", mmap_mode="r")
        lo_ = np.load(lp + ".offsets.npy", mmap_mode="r")
        pol = np.load(lp + ".pol.npy", mmap_mode="r")
        win = np.load(lp + ".win.npy", mmap_mode="r")
        qm = np.load(lp + ".qmask.npy", mmap_mode="r")
        bt4 = np.load(lp + ".bt4.npy", mmap_mode="r")
        n = len(boards)
        # the label part must be exactly this slice: same position count, same move lists
        if not (len(so) == n + 1 == len(lo_) and len(bt4) == n and int(so[0]) == 0 and int(lo_[0]) == 0
                and int(so[-1]) == len(mv) == len(pol) == len(win) == len(qm)):
            raise ValueError(f"{lp}: sizes do not match {sp}")
        for a in range(0, n + 1, STEP):
            b = min(a + STEP, n + 1)
            if not np.array_equal(np.asarray(so[a:b]), np.asarray(lo_[a:b])):
                raise ValueError(f"{lp}: move lists differ from {sp} near position {a}")
        nz = 0
        for a in range(0, n, STEP):
            b = min(a + STEP, n)
            o = np.asarray(so[a:b + 1], np.int64)
            m0, m1 = int(o[0]), int(o[-1])
            cnt = np.diff(o)
            if (cnt <= 0).any():
                raise ValueError(f"{sp}: a position without legal moves near {a}")
            p = np.asarray(pol[m0:m1])
            # each position's highest-policy move (the first on ties): segment argmax via a stable sort
            seg = np.repeat(np.arange(b - a), cnt)
            order = np.lexsort((-p.astype(np.int64), seg))
            first = np.r_[0, np.cumsum(cnt)[:-1]]
            best = order[first]
            mvs = np.asarray(mv[m0:m1])
            bb = np.asarray(bt4[a:b])
            lc = np.zeros(b - a, LC0_DTYPE)
            q, d = bb["q"].astype(np.float32), bb["wdl"][:, 1].astype(np.float32)
            nz += int((np.abs(bb["wdl"].sum(1) - 1.0) > 1e-2).sum())
            for k in ("root_q", "best_q", "played_q", "result_q"):
                lc[k] = q
            for k in ("root_d", "best_d", "result_d"):
                lc[k] = d
            lc["plies_left"] = bb["m"]
            lc["best_code"] = mvs[best]
            lc["played_code"] = mvs[best]
            f["boards"].append(np.asarray(boards[a:b]))
            f["offsets"].append(o[1:] - m0 + base)
            f["moves"].append(mvs)
            f["win"].append(np.zeros(m1 - m0, np.uint16))
            f["pol"].append(p)
            f["qall"].append(np.asarray(win[m0:m1]))
            f["qmask"].append(np.asarray(qm[m0:m1]))
            f["lc0"].append(lc)
            base += m1 - m0
        if nz > n // 1000:
            raise ValueError(f"{lp}: {nz} of {n} positions have W + D + L far from 1")
        stats["parts"].append({"slice": os.path.basename(sp), "label": os.path.basename(lp), "positions": n,
                               "moves": int(so[-1]), "bad_wdl": nz})
        stats["positions"] += n
        stats["moves"] += int(so[-1])
        print(f"{os.path.basename(lp)}: {n:,} positions, total {stats['positions']:,}", flush=True)
    for v in f.values():
        v.close()
    json.dump(stats, open(out + ".json", "w"), indent=1)
    return stats


def selfcheck():
    import tempfile
    rng = np.random.default_rng(0)
    d = tempfile.mkdtemp()
    pairs, ref = [], []
    for part in range(2):
        n = 7 + part
        cnt = rng.integers(1, 6, n)
        o = np.r_[0, np.cumsum(cnt)].astype(np.int64)
        M = int(o[-1])
        sp, lp = os.path.join(d, f"s{part}"), os.path.join(d, f"l{part}")
        np.save(sp + ".boards.npy", rng.integers(0, 255, (n, 35)).astype(np.uint8))
        np.save(sp + ".offsets.npy", o)
        np.save(sp + ".moves.npy", rng.integers(0, 4000, M).astype(np.uint16))
        np.save(sp + ".win.npy", np.zeros(M, np.uint16))
        np.save(lp + ".offsets.npy", o)
        np.save(lp + ".pol.npy", rng.integers(0, 65535, M).astype(np.uint16))
        np.save(lp + ".win.npy", rng.integers(0, 65535, M).astype(np.uint16))
        np.save(lp + ".qmask.npy", rng.integers(0, 2, M).astype(np.uint8))
        bt = np.zeros(n, BT4_DTYPE)
        w = rng.dirichlet([1, 1, 1], n).astype(np.float32)
        bt["wdl"] = w; bt["q"] = w[:, 0] - w[:, 2]; bt["m"] = rng.uniform(0, 80, n)
        np.save(lp + ".bt4.npy", bt)
        pairs.append((sp, lp))
    out = os.path.join(d, "out")
    st = convert(pairs, out)
    L = {k: np.load(out + f".{k}.npy") for k in ("boards", "offsets", "moves", "win", "pol", "qall", "qmask", "lc0")}
    assert st["positions"] == 15 and len(L["boards"]) == 15 and len(L["offsets"]) == 16
    assert L["offsets"][0] == 0 and L["offsets"][-1] == len(L["moves"]) == len(L["pol"]) == len(L["qall"])
    k = 0
    for sp, lp in pairs:
        so = np.load(sp + ".offsets.npy"); mv = np.load(sp + ".moves.npy"); p = np.load(lp + ".pol.npy")
        w = np.load(lp + ".win.npy"); bt = np.load(lp + ".bt4.npy"); qm = np.load(lp + ".qmask.npy")
        for i in range(len(so) - 1):
            a, b = so[i], so[i + 1]
            A, B = L["offsets"][k], L["offsets"][k + 1]
            assert np.array_equal(L["moves"][A:B], mv[a:b]) and np.array_equal(L["pol"][A:B], p[a:b])
            assert np.array_equal(L["qall"][A:B], w[a:b]) and np.array_equal(L["qmask"][A:B], qm[a:b])
            assert not L["win"][A:B].any()
            r = L["lc0"][k]
            assert r["best_code"] == mv[a + int(np.argmax(p[a:b]))] == r["played_code"]
            assert abs(r["root_q"] - bt["q"][i]) < 1e-6 and abs(r["result_q"] - bt["q"][i]) < 1e-6
            assert abs(r["root_d"] - bt["wdl"][i][1]) < 1e-6 and abs(r["plies_left"] - bt["m"][i]) < 1e-5
            k += 1
    # a label part that does not match its slice is refused
    np.save(pairs[1][1] + ".bt4.npy", np.zeros(3, BT4_DTYPE))
    try:
        convert(pairs, out + "2")
        raise AssertionError("mismatch not caught")
    except ValueError:
        pass
    print("selfcheck ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selfcheck"]:
        selfcheck()
    else:
        convert([tuple(x.split(":", 1)) for x in sys.argv[2:]], sys.argv[1])

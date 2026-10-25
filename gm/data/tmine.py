"""Teacher-conflict mining: find positions where the two teachers, BT4 and Stockfish, disagree by a lot, using the
labels already packed, as candidates for a much deeper relabelling.

Over the BT4-labelled train positions (loader.bt4_merge pack, --topk 8: BT4's policy over every legal move and its
child-evaluated Q of its top 8) and the same positions' Stockfish-16 50 ms labels (ChessBench win% of every legal
move, packed train), per position:
    sf_best   the move Stockfish-50ms rates highest;  bt4_top  BT4's policy argmax
    r_sf      Stockfish-50ms's regret of BT4's move = win[sf_best] - win[bt4_top]
    r_bt4     BT4's regret of Stockfish's move = max BT4 Q - BT4 Q[sf_best] (NaN if BT4 never evaluated sf_best)
CONFLICT = bt4_top != sf_best, r_sf > R_SF, and BT4 rejects sf_best too (unevaluated, or r_bt4 > R_BT4), on
positions with >= 6 men (the engine probes 5-men tablebases) that are not decided for both moves. At least one
teacher is wrong by a lot there. RANDOM = uniform over positions with >= 6 men and a move spread >= .02 (the
filter of the relabelled val set, search_diag.positions). Output: --n-conf CONFLICT and --n-rand RANDOM positions
(fixed seed) with both teachers' labels, interleaved so that any k::K shard holds both sets; and a summary of the
whole pool (rates, quantiles).

    python tmine.py --train /mnt/data_p8/train --bt4 /mnt/data/bt4 --out pos.json --summary sum.json
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from validate_grouped import fen_of, uci_of  # noqa: E402
from loader import load_packed  # noqa: E402

R_SF, R_BT4, MIN_MEN = 0.05, 0.03, 6


def seg_argmax(vals, starts, counts):
    """first index (global row) of each segment's max; segments [starts[i], starts[i] + counts[i]), all non-empty"""
    seg = np.repeat(np.arange(len(counts)), counts)
    mx = np.maximum.reduceat(vals, starts)
    hit = np.flatnonzero(vals == mx[seg])
    first = np.unique(seg[hit], return_index=True)[1]
    return hit[first], mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--bt4", required=True)
    ap.add_argument("--n-conf", type=int, default=2000)
    ap.add_argument("--n-rand", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261016)
    ap.add_argument("--chunk", type=int, default=1 << 20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args()
    t0 = time.time()
    meta = json.load(open(a.bt4 + ".meta.json"))
    s0, n = int(meta["start"]), int(meta["n"])
    assert all(k in meta.get("keys", []) for k in ("win", "qmask")), f"{a.bt4}: needs a --topk pack, keys {meta.get('keys')}"
    boards, offsets, moves, win = load_packed(a.train)
    o = np.load(a.bt4 + ".offsets.npy", mmap_mode="r")
    pol = np.load(a.bt4 + ".pol.npy", mmap_mode="r")
    bw = np.load(a.bt4 + ".win.npy", mmap_mode="r")
    bm = np.load(a.bt4 + ".qmask.npy", mmap_mode="r")
    base = int(offsets[s0])
    conf, rand_ok = [], []
    stats = {"pool": 0, "men6": 0, "disagree": 0, "conflict": 0, "rand_ok": 0}
    rs_all = []
    for c0 in range(0, n, a.chunk):
        c1 = min(n, c0 + a.chunk)
        off = np.asarray(offsets[s0 + c0:s0 + c1 + 1]).astype(np.int64)
        lo, hi = int(off[0]), int(off[-1])
        oo = np.asarray(o[c0:c1 + 1]).astype(np.int64)
        assert int(oo[0]) == lo - base and int(oo[-1]) == hi - base, "BT4 pack rows do not line up with the train pack"
        cnt = np.diff(off)
        keep = cnt > 0
        st = (off[:-1] - lo)
        sf = np.asarray(win[lo:hi]).astype(np.float32) / 65535.0
        p = np.asarray(pol[lo - base:hi - base]).astype(np.float32)
        q = np.asarray(bw[lo - base:hi - base]).astype(np.float32) / 65535.0
        m = np.asarray(bm[lo - base:hi - base]).astype(bool)
        assert keep.all(), "a position without legal moves in the pack"
        sf_best, sf_max = seg_argmax(sf, st, cnt)
        bt_top, _ = seg_argmax(p, st, cnt)
        qm = np.where(m, q, -1.0)
        q_best, q_max = seg_argmax(qm, st, cnt)
        sf_min = np.minimum.reduceat(sf, st)
        r_sf = sf_max - sf[bt_top]
        in_q = m[sf_best]
        r_bt4 = np.where(in_q, q_max - q[sf_best], np.nan)
        bk = np.asarray(boards[s0 + c0:s0 + c1])
        nib = np.concatenate([bk[:, :32] & 15, bk[:, :32] >> 4], 1)
        men = (nib > 0).sum(1)
        decided = (sf[bt_top] >= 0.95) | (sf_max <= 0.05)
        ok6 = (men >= MIN_MEN) & (cnt >= 2)
        dis = ok6 & (bt_top != sf_best)
        cf = dis & (r_sf > R_SF) & (~in_q | (r_bt4 > R_BT4)) & ~decided
        rk = ok6 & (sf_max - sf_min >= 0.02)
        stats["pool"] += c1 - c0; stats["men6"] += int(ok6.sum()); stats["disagree"] += int(dis.sum())
        stats["conflict"] += int(cf.sum()); stats["rand_ok"] += int(rk.sum())
        rs_all.append(r_sf[ok6])
        for i in np.flatnonzero(cf):
            conf.append((c0 + int(i), float(r_sf[i]), float(r_bt4[i]) if in_q[i] else None))
        rand_ok.append(c0 + np.flatnonzero(rk))
        print(f"{c1:,}/{n:,} positions, conflicts so far {len(conf):,}, {time.time() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(a.seed)
    rand_ok = np.concatenate(rand_ok)
    ci = rng.choice(len(conf), min(a.n_conf, len(conf)), replace=False)
    ri = rng.choice(len(rand_ok), a.n_rand, replace=False)
    pick = [("conf",) + conf[k] for k in ci] + [("rand", int(rand_ok[k]), None, None) for k in ri]
    rng.shuffle(pick)
    out = []
    for src, i, rs, rb in pick:
        g = s0 + i
        lo, hi = int(offsets[g]), int(offsets[g + 1])
        codes = [int(x) for x in moves[lo:hi]]
        ucis = [uci_of(c) for c in codes]
        sfw = (np.asarray(win[lo:hi]) / 65535.0).round(5)
        pp = np.asarray(pol[lo - base:hi - base]).astype(np.float64)
        pp = (pp / max(pp.sum(), 1e-9)).round(5)
        qq = (np.asarray(bw[lo - base:hi - base]) / 65535.0).round(5)
        mm = np.asarray(bm[lo - base:hi - base]).astype(bool)
        out.append({"fen": fen_of(bytes(boards[g])), "src": src, "idx": int(g),
                    "sf50": dict(zip(ucis, sfw.tolist())), "bt4p": dict(zip(ucis, pp.tolist())),
                    "bt4q": {u: float(v) for u, v, k in zip(ucis, qq.tolist(), mm) if k},
                    **({"r_sf": round(rs, 5), "r_bt4": None if rb is None else round(rb, 5)} if src == "conf" else {})})
    rs_all = np.concatenate(rs_all)
    summ = {"meta": {"train": a.train, "bt4": a.bt4, "bt4_meta": meta, "R_SF": R_SF, "R_BT4": R_BT4, "MIN_MEN": MIN_MEN,
                     "seed": a.seed, "seconds": round(time.time() - t0, 1)},
            "counts": stats,
            "rates": {"disagree_of_men6": stats["disagree"] / max(stats["men6"], 1),
                      "conflict_of_men6": stats["conflict"] / max(stats["men6"], 1)},
            "r_sf_quantiles_men6": {str(qn): float(np.quantile(rs_all, qn)) for qn in (0.5, 0.75, 0.9, 0.95, 0.99)},
            "selected": {"conf": sum(x["src"] == "conf" for x in out), "rand": sum(x["src"] == "rand" for x in out)}}
    json.dump(out, open(a.out, "w"))
    json.dump(summ, open(a.summary, "w"), indent=1)
    print(json.dumps(summ["counts"]), json.dumps(summ["rates"]), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

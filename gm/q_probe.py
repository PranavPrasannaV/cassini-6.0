"""Probe the v5 evaluator's Q head on BT4-labelled positions it never trained on.

The Q head is trained only on BT4's top-K child-evaluated moves (qmask, K = 8), but the search reads Q for every
legal move (first-play values q0, and the leaf value 2 max Q - 1 over all moves). Reported, in expected-score units
[0, 1] for the side to move:
  - how often the argmax Q over all legal moves lies outside BT4's top-K, and the mean of max_all Q - max_topK Q
  - Q - BT4's child Q on the top-K (trained) moves; Q - Stockfish's per-move win (the train pack's win, a label
    every legal move has) on the trained moves and on the untrained ones, so both are read against one reference
  - where the argmax lies outside the top-K: Stockfish's win for that move vs for the best top-K move
  - leaf readouts vs BT4's position value and Stockfish's best move: max Q over all moves (the current leaf rule),
    max Q over the net's own policy top-k (k = 8 and 4), and the value head
Positions: v5's training order regenerated (loader.Bt4Loader._order with first = 64M: rank r's epoch 0 is
rng(0).permutation(64M)[r::4], then 64M + rng((0, 64M)).permutation(n - 64M)[r::4]). v5 read 500k steps x 256 per
rank = 128M entries, so the last --margin entries of each rank's tail slice were never read (2.1M per rank are unread;
the margin covers skipped non-finite steps). Rows come by HTTP range reads (data/slice_pack.py; nothing is downloaded
whole), or from local .npy files of the same names (--local, for tests).

    python q_probe.py --ckpt EV.pt --out q.json [--n 2000] [--seed 0]
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from loader import decode, move_index  # noqa: E402
from model import value_from_bins  # noqa: E402


class Remote:
    """Rows of blob .npy arrays by HTTP range reads (the SAS URL is never printed)."""

    def __init__(self):
        import slice_pack
        self.sp, self.h = slice_pack, {}

    def _hdr(self, name):
        if name not in self.h:
            url = self.sp.url_of(name)
            shape, dtype, off = self.sp.header(url)
            self.h[name] = (url, shape, dtype, off)
        return self.h[name]

    def rows(self, name, lo, hi):
        url, shape, dtype, off = self._hdr(name)
        row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        if hi <= lo:
            return np.zeros((0, *shape[1:]), dtype)
        b = self.sp.get(url, off + lo * row, off + hi * row)
        return np.frombuffer(b, dtype).reshape(hi - lo, *shape[1:])


class Local:
    """The same from local .npy files (tests): DIR/<blob name>."""

    def __init__(self, root):
        self.root, self.m = root, {}

    def rows(self, name, lo, hi):
        if name not in self.m:
            self.m[name] = np.load(os.path.join(self.root, name), mmap_mode="r")
        return np.array(self.m[name][lo:hi])


def unseen(n, seed, total, head, ranks, consumed, margin):
    """n sorted global pack indices that v5's loader never reached (see the module doc)."""
    tail = np.random.default_rng((0, head)).permutation(total - head)
    cand = []
    for r in range(ranks):
        tr = tail[r::ranks]
        read = consumed - len(range(r, head, ranks))           # entries of this rank's tail slice v5 read
        assert len(tr) - read >= margin, (r, len(tr), read, margin)
        cand.append(tr[-margin:])
    c = np.concatenate(cand) + head
    return np.sort(np.random.default_rng(seed).choice(c, n, replace=False))


def part_of(g, part, total, k):
    s = (g // part) * part
    return s, min(part, total - s), f"bt4pack/p{s}_{min(part, total - s)}_k{k}"


def fetch(rd, g, a):
    """One position's rows: board key, legal move codes, Stockfish win per move, BT4 policy / child Q / qmask per move,
    BT4's per-position record."""
    o = rd.rows(f"{a.pack}.offsets.npy", g, g + 2).astype(np.int64)
    m0, m1 = int(o[0]), int(o[1])
    board = rd.rows(f"{a.pack}.boards.npy", g, g + 1)[0]
    codes = rd.rows(f"{a.pack}.moves.npy", m0, m1).astype(np.int64)
    sfw = rd.rows(f"{a.pack}.win.npy", m0, m1).astype(np.float64) / 65535.0
    s, _, p = part_of(g, a.part, a.total, a.k)
    i = g - s
    po = rd.rows(f"{p}.offsets.npy", i, i + 2).astype(np.int64)
    q0, q1 = int(po[0]), int(po[1])
    assert q1 - q0 == m1 - m0, (g, q1 - q0, m1 - m0)
    bw = rd.rows(f"{p}.win.npy", q0, q1).astype(np.float64) / 65535.0
    qm = rd.rows(f"{p}.qmask.npy", q0, q1).astype(bool)
    bpol = rd.rows(f"{p}.pol.npy", q0, q1).astype(np.float64) / 65535.0
    rec = rd.rows(f"{p}.bt4.npy", i, i + 1)[0]
    bq = float(rec["q"]) if rec.dtype.names and "q" in rec.dtype.names else float("nan")
    return {"g": int(g), "board": np.asarray(board, np.uint8), "codes": codes, "sfw": sfw, "bw": bw, "qm": qm,
            "bpol": bpol, "bt4_v": (1.0 + bq) / 2.0}


@torch.no_grad()
def run_model(net, dev, pos, bs=256):
    for s in range(0, len(pos), bs):
        P = pos[s:s + bs]
        boards = torch.from_numpy(np.stack([p["board"] for p in P])).to(dev)
        rows = torch.from_numpy(np.concatenate([np.full(len(p["codes"]), j) for j, p in enumerate(P)])).to(dev)
        codes = torch.from_numpy(np.concatenate([p["codes"] for p in P])).to(dev)
        pieces, glob, ep, _, _ = decode(boards, rows, codes, torch.zeros_like(codes))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pl, ql, vl = net(pieces, glob, ep)
        idx = move_index(codes, glob[:, 14].bool()[rows])
        lp = pl[rows, idx].float().cpu().numpy()
        q = torch.sigmoid(ql[rows, idx].float()).cpu().numpy()
        v = value_from_bins(vl).cpu().numpy()
        off = 0
        for j, p in enumerate(P):
            n = len(p["codes"])
            x = lp[off:off + n]; x = np.exp(x - x.max()); p["pol"] = x / x.sum()
            p["q"], p["v"] = q[off:off + n].astype(np.float64), float(v[j])
            off += n


def stats(pos):
    """The summary (module doc). Positions with >= 2 legal moves, a non-empty top-K and at least one move outside it."""
    use = [p for p in pos if len(p["codes"]) >= 2 and p["qm"].any() and (~p["qm"]).any()]
    out = {"positions": len(pos), "used": len(use), "legal_mean": round(float(np.mean([len(p["codes"]) for p in use])), 2),
           "topk_mean": round(float(np.mean([p["qm"].sum() for p in use])), 2)}
    arg_out, gap, sf_out, sf_in = [], [], [], []
    tr_bt4, tr_sf, un_sf, un_sf_pol8 = [], [], [], []
    leaf = {k: {"bt4": [], "sf": []} for k in ("max_all", "max_pol8", "max_pol4", "value")}
    for p in use:
        q, qm, sfw, bw, pol = p["q"], p["qm"], p["sfw"], p["bw"], p["pol"]
        a = int(np.argmax(q))
        best_in = int(np.flatnonzero(qm)[np.argmax(q[qm])])
        arg_out.append(not qm[a])
        gap.append(q[a] - q[best_in])
        if not qm[a]:
            sf_out.append(sfw[a]); sf_in.append(sfw[best_in])
        tr_bt4 += list(q[qm] - bw[qm]); tr_sf += list(q[qm] - sfw[qm]); un_sf += list(q[~qm] - sfw[~qm])
        top8 = np.argsort(-pol)[:8]
        out8 = np.setdiff1d(np.arange(len(q)), top8)
        un_sf_pol8 += list(q[out8] - sfw[out8])
        ref_sf = float(sfw.max())
        for k, val in (("max_all", q.max()), ("max_pol8", q[top8].max()), ("max_pol4", q[np.argsort(-pol)[:4]].max()),
                       ("value", p["v"])):
            if np.isfinite(p["bt4_v"]):
                leaf[k]["bt4"].append(val - p["bt4_v"])
            leaf[k]["sf"].append(val - ref_sf)
    m = lambda x: round(float(np.mean(x)), 4) if len(x) else None
    mae = lambda x: round(float(np.mean(np.abs(x))), 4) if len(x) else None
    out["argmax_outside_topk"] = m(arg_out)
    out["gap_max_all_minus_max_topk"] = {"mean": m(gap), "p90": round(float(np.percentile(gap, 90)), 4) if gap else None}
    out["argmax_outside_sf"] = {"n": len(sf_out), "sf_win_of_argmax": m(sf_out), "sf_win_of_best_topk": m(sf_in),
                                "sf_says_worse_share": m([o < i for o, i in zip(sf_out, sf_in)])}
    out["trained_q_minus_bt4"] = {"bias": m(tr_bt4), "mae": mae(tr_bt4)}
    out["trained_q_minus_sf"] = {"bias": m(tr_sf), "mae": mae(tr_sf)}
    out["untrained_q_minus_sf"] = {"bias": m(un_sf), "mae": mae(un_sf)}
    out["outside_pol8_q_minus_sf"] = {"bias": m(un_sf_pol8), "mae": mae(un_sf_pol8)}
    out["leaf_minus_ref"] = {k: {"vs_bt4_value": {"bias": m(v["bt4"]), "mae": mae(v["bt4"])},
                                 "vs_sf_best": {"bias": m(v["sf"]), "mae": mae(v["sf"])}} for k, v in leaf.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pack", default="packed/train")
    ap.add_argument("--total", type=int, default=520_432_900)
    ap.add_argument("--head", type=int, default=64_000_000, help="--bt4-first of the evaluator's training run")
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--consumed", type=int, default=500_000 * 256, help="entries each rank read (steps x batch per rank)")
    ap.add_argument("--margin", type=int, default=1_000_000)
    ap.add_argument("--part", type=int, default=8_000_000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--local", default="", help="read DIR/<blob name>.npy instead of blob (tests)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    g = unseen(a.n, a.seed, a.total, a.head, a.ranks, a.consumed, a.margin)
    print(f"{len(g)} unseen positions chosen ({time.time() - t0:.0f} s)", flush=True)
    rd = Local(a.local) if a.local else Remote()
    with ThreadPoolExecutor(a.workers) as ex:
        pos = list(ex.map(lambda x: fetch(rd, int(x), a), g))
    print(f"fetched ({time.time() - t0:.0f} s)", flush=True)
    dev = torch.device(a.device)
    run_model(load(a.ckpt, dev), dev, pos)
    res = {"ckpt": a.ckpt, "n": a.n, "seed": a.seed, "summary": stats(pos),
           "rows": [{"g": p["g"], "legal": len(p["codes"]), "topk": int(p["qm"].sum()),
                     "argmax_in_topk": bool(p["qm"][int(np.argmax(p["q"]))]),
                     "max_all": round(float(p["q"].max()), 4), "value": round(p["v"], 4),
                     "bt4_v": round(p["bt4_v"], 4), "sf_best": round(float(p["sfw"].max()), 4)} for p in pos]}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))
    print("QPROBE OK")


if __name__ == "__main__":
    main()

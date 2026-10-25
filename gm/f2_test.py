"""Offline test on a b7_dump.py tree dump: would a KataGo-style subtree value-bias correction move the leaf values the
search used toward the truth?

    python f2_test.py DIR --out F2.json [--procs N] [--nmin 32] [--limit K]

DIR holds b7_pK.jsonl (positions, Stockfish 19 interior labels) and npz/pK_IIII.npz (b7_dump.py full trees at 65k).
Per tree (node id = creation order; values in the node mover's view): a node's residual is e = Q_sub - v, Q_sub = the
subtree mean (-w / n of its parent edge), v = its own leaf value; residuals come from expanded non-terminal nodes with
n >= NMIN, weight (n - 1)^0.8. Pattern keys of a node (canonical squares, the parent mover's
frame): k1 (moved piece, from, to, captured, previous move's to-square), k2 (piece, to, captured, previous to),
k3 (piece, to, captured), k4 (to, previous to). Correction for node j: e_hat = S_e / (S_w + c) over the residuals of
other nodes with j's key, then v' = v + lambda e_hat. Sources:
  within   the same tree, nodes created before j and not j's ancestors, each residual as it stood when j was created
  cross    every tree of OTHER games (leave-one-game-out)
  both     the two sums added
  within_final, as within but with final statistics, is an optimistic reference: reported, never chosen.
Targets: "sf" = the Stockfish-labelled interior nodes (2 p - 1, visit-weighted by n); "qs" = every residual node's own
Q_sub (excluding itself; visit-weighted). Score = 1 - MSE(v') / MSE(v). "collapse" = nodes whose top child holds
>= 90% of their visits. Verdict PASS = a >= 5% cut on sf and on qs with no harm on collapse, with (key, source,
lambda, c) chosen on one half of the games and scored on the other (2-fold by game), plus a by-game bootstrap of the
chosen setting on all games.
"""
import argparse, glob, json, os, sys, time, zlib
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
KEYS = ("k1", "k2", "k3", "k4")
SRCS = ("within", "cross", "both")
REF = ("within_final",)    # optimistic reference only (final statistics): reported, never chosen
LAMS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
CS = (1.0, 10.0, 100.0)
NMIN = 32


def _init(nmin):
    global NMIN
    NMIN = nmin


def node_keys(z):
    """(K, N) int64 pattern keys per node (root: -1)."""
    import torch
    from loader import decode_board
    pieces, glob, _ = decode_board(torch.from_numpy(np.ascontiguousarray(z["keys"])))
    pieces = pieces.numpy().astype(np.int64); black = glob[:, 14].numpy() > 0.5
    par = z["parent"].astype(np.int64); code = z["code"].astype(np.int64)
    N = len(par)
    out = np.full((4, N), -1, np.int64)
    j = np.arange(1, N); p = par[j]
    fl = np.where(black[p], 56, 0)
    fr = (code[j] & 63) ^ fl; to = ((code[j] >> 6) & 63) ^ fl
    pc = pieces[p, fr]                                      # 1..6 own pieces (canonical)
    cap = pieces[p, to]; cap = np.where(cap >= 7, cap - 6, 0)
    gp = par[p]                                             # the previous move = the parent's own incoming move
    prev = np.where(p > 0, (code[p] >> 6) & 63, 64)
    prev = np.where(p > 0, prev ^ fl, 64)                   # into the parent mover's frame
    out[0, j] = (((pc * 64 + fr) * 64 + to) * 7 + cap) * 65 + prev
    out[1, j] = ((pc * 64 + to) * 7 + cap) * 65 + prev + (1 << 40)
    out[2, j] = (pc * 64 + to) * 7 + cap + (2 << 40)
    out[3, j] = to * 65 + prev + (3 << 40)
    del gp
    return out


def one_tree(job):
    path, game, labels = job
    z = np.load(path)
    n = z["n"].astype(np.float64); w = z["w"].astype(np.float64); v = z["value"].astype(np.float64)
    par = z["parent"].astype(np.int64); exp = z["expanded"]; term = z["terminal"] > 0
    N = len(n)
    qs = np.where(n > 0, -w / np.maximum(n, 1e-9), 0.0)
    K = node_keys(z)
    idx = np.arange(N)
    res = (idx > 0) & exp & ~term & (n >= NMIN)
    e = np.where(res, qs - v, 0.0); wt = np.where(res, np.maximum(n - 1, 0) ** 0.8, 0.0)
    # top-child share (collapse)
    top = np.zeros(N); np.maximum.at(top, par[1:], n[1:])
    collapse = (n > 1) & (top >= 0.9 * np.maximum(n - 1, 1))
    lab = {int(k): float(p) for k, p in labels.items()}
    ev_sf = np.array(sorted(i for i in lab if 0 < i < N and not term[i]), np.int64)
    ev_qs = np.nonzero(res)[0]
    ev = np.union1d(ev_sf, ev_qs)
    anc = {}
    for j in ev:                                            # ancestors (depth <= ~40)
        a, s = par[j], []
        while a > 0:
            s.append(a); a = par[a]
        anc[int(j)] = s
    within = np.zeros((4, len(ev), 2))
    for k in range(4):
        kk = K[k]
        r_ids = np.nonzero(res)[0]
        order = np.lexsort((r_ids, kk[r_ids]))
        rk, ri = kk[r_ids][order], r_ids[order]
        cse = np.concatenate([[0.0], np.cumsum((wt * e)[ri])]); csw = np.concatenate([[0.0], np.cumsum(wt[ri])])
        for t, j in enumerate(ev):
            key = kk[j]
            lo = np.searchsorted(rk, key, "left"); hi = np.searchsorted(rk, key, "right")
            if hi == lo:
                continue
            m = lo + np.searchsorted(ri[lo:hi], j, "left")         # nodes of this key created before j
            Se, Sw = cse[m] - cse[lo], csw[m] - csw[lo]
            for a in anc[int(j)]:
                if res[a] and kk[a] == key:
                    Se -= wt[a] * e[a]; Sw -= wt[a]
            within[k, t] = (Se, max(Sw, 0.0))
    within_final = within
    # time-respecting within-tree sums: node i's residual as of node j's creation, from i's descendants created
    # before j (each node is one visit, so n == subtree size), weight (count - 1)^0.8, only once count >= NMIN
    dep = z["depth"].astype(np.int64)
    kids = [[] for _ in range(N)]
    for c_ in range(1, N):
        kids[par[c_]].append(c_)
    order, tin, tout = np.empty(N, np.int64), np.empty(N, np.int64), np.empty(N, np.int64)
    stack, pos_, at = [0], 0, {}
    while stack:                                            # iterative preorder
        x = stack.pop()
        if x >= 0:
            tin[x] = pos_; order[pos_] = x; pos_ += 1
            stack.append(~x)
            stack.extend(reversed(kids[x]))
        else:
            tout[~x] = pos_ - 1
    g = np.where(dep % 2 == 0, 1.0, -1.0) * v             # value in the root mover's sign convention
    tpos = {int(j): t for t, j in enumerate(ev)}
    groups = []
    for k in range(4):
        d_ = {}
        for j in ev:
            d_.setdefault(int(K[k][j]), []).append(int(j))
        groups.append({kk_: np.array(sorted(js), np.int64) for kk_, js in d_.items()})
    within = np.zeros((4, len(ev), 2))
    for i in np.nonzero(res)[0]:
        cand = [groups[k].get(int(K[k][i])) for k in range(4)]
        if all(c_ is None for c_ in cand):
            continue
        ids = np.sort(order[tin[i]:tout[i] + 1])            # i's subtree by creation index; i itself first
        cg = np.cumsum(g[ids]); sg = 1.0 if dep[i] % 2 == 0 else -1.0
        for k in range(4):
            js = cand[k]
            if js is None:
                continue
            js = js[(js > i) & ~((tin[js] >= tin[i]) & (tin[js] <= tout[i]))]   # later, not in i's subtree
            if len(js) == 0:
                continue
            m = np.searchsorted(ids, js, "left")             # i's subtree size when j was created (>= 1: i < j)
            ok = m >= NMIN
            if not ok.any():
                continue
            m = m[ok]; js = js[ok]
            q_i = sg * cg[m - 1] / m
            ew = (m - 1.0) ** 0.8
            tt = np.array([tpos[int(j)] for j in js])
            np.add.at(within[k, :, 0], tt, ew * (q_i - v[i]))
            np.add.at(within[k, :, 1], tt, ew)
    # this tree's residual table, per key (for the cross-game sums)
    tab = []
    for k in range(4):
        r_ids = np.nonzero(res)[0]
        u, inv = np.unique(K[k][r_ids], return_inverse=True)
        tab.append((u, np.bincount(inv, (wt * e)[r_ids]), np.bincount(inv, wt[r_ids])))
    pos = {int(j): t for t, j in enumerate(ev)}
    rows = []
    for j in ev:
        t = pos[int(j)]
        own = (wt[j] * e[j], wt[j]) if res[j] else (0.0, 0.0)  # removed from the cross sums of its own game anyway
        rows.append({"j": int(j), "v": v[j], "n": n[j], "qs": qs[j] if res[j] else np.nan, "sf": 2 * lab[int(j)] - 1 if int(j) in lab else np.nan,
                     "collapse": bool(collapse[j]), "keys": [int(K[k][j]) for k in range(4)], "within": within[:, t].tolist(),
                     "within_final": within_final[:, t].tolist(), "own": own})
    return game, path, rows, tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--nmin", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    global NMIN
    NMIN = a.nmin
    t0 = time.time()
    jobs = []
    for jl in sorted(glob.glob(os.path.join(a.dir, "b7_p*.jsonl"))):
        part = os.path.basename(jl)[3:-len(".jsonl")]          # "p0"
        for line in open(jl, encoding="utf-8"):
            r = json.loads(line)
            f = os.path.join(a.dir, "npz", f"{part}_{r['idx']:05d}.npz")
            if os.path.exists(f) and (r.get("sf") or {}).get("interior"):
                jobs.append((f, r.get("game", ""), r["sf"]["interior"]))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} trees", flush=True)
    with Pool(a.procs, initializer=_init, initargs=(NMIN,)) as pool:
        out = []
        for k, x in enumerate(pool.imap_unordered(one_tree, jobs, chunksize=2)):
            out.append(x)
            if (k + 1) % 100 == 0:
                print(f"[{time.time() - t0:5.0f}s] {k + 1}/{len(jobs)}", flush=True)
    # cross-game sums: all trees minus the node's own game
    games = sorted({g for g, _, _, _ in out})
    G = {g: i for i, g in enumerate(games)}
    glob_t, game_t = [], []
    for k in range(4):
        allk = np.unique(np.concatenate([t[k][0] for _, _, _, t in out])) if out else np.zeros(0, np.int64)
        S = np.zeros((2, len(allk))); per = {}
        for g, _, _, t in out:
            u, se, sw = t[k]
            ii = np.searchsorted(allk, u)
            S[0, ii] += se; S[1, ii] += sw
            P = per.setdefault(g, np.zeros((2, len(allk)))); P[0, ii] += se; P[1, ii] += sw
        glob_t.append((allk, S)); game_t.append(per)
    R = []                                                  # flat eval rows
    for g, path, rows, _ in out:
        for r in rows:
            cr = []
            for k in range(4):
                allk, S = glob_t[k]
                i = np.searchsorted(allk, r["keys"][k])
                if i < len(allk) and allk[i] == r["keys"][k]:
                    P = game_t[k][g]
                    cr.append((S[0, i] - P[0, i], max(S[1, i] - P[1, i], 0.0)))
                else:
                    cr.append((0.0, 0.0))
            R.append((G[g], r["v"], r["n"], r["qs"], r["sf"], r["collapse"], np.array(r["within"]), np.array(cr),
                      np.array(r["within_final"])))
    gi = np.array([x[0] for x in R]); v = np.array([x[1] for x in R]); n = np.array([x[2] for x in R])
    qs = np.array([x[3] for x in R]); sf = np.array([x[4] for x in R]); col = np.array([x[5] for x in R])
    W = np.stack([x[6] for x in R]); C = np.stack([x[7] for x in R])        # (rows, 4, 2)
    WF = np.stack([x[8] for x in R])
    print(f"{len(R)} eval rows: sf {np.isfinite(sf).sum()}, qs {np.isfinite(qs).sum()}, collapse {col.sum()}; {len(games)} games",
          flush=True)

    def ehat(k, src, c):
        if src == "within":
            S = W[:, k]
        elif src == "within_final":
            S = WF[:, k]
        elif src == "cross":
            S = C[:, k]
        else:
            S = W[:, k] + C[:, k]
        return S[:, 0] / (S[:, 1] + c)

    def cut(target, vv, mask):
        m = mask & np.isfinite(target)
        if m.sum() < 2:
            return float("nan")
        b = np.sum(n[m] * (v[m] - target[m]) ** 2)
        return float(1 - np.sum(n[m] * (vv[m] - target[m]) ** 2) / b) if b > 0 else float("nan")

    allm = np.ones(len(R), bool)
    grid = []
    for k in range(4):
        for src in SRCS + REF:
            for c in CS:
                eh = ehat(k, src, c)
                for lam in LAMS:
                    vv = v + lam * eh
                    grid.append({"key": KEYS[k], "src": src, "c": c, "lam": lam,
                                 "sf": cut(sf, vv, allm), "qs": cut(qs, vv, allm), "sf_collapse": cut(sf, vv, col),
                                 "qs_collapse": cut(qs, vv, col),
                                 "sf_unweighted": float(1 - np.nanmean(((vv - sf) ** 2)[np.isfinite(sf)]) /
                                                        np.nanmean(((v - sf) ** 2)[np.isfinite(sf)]))})
    # 2-fold by game: choose on one half (by the sf cut, the binding target), score on the other
    fold = np.array([zlib.crc32(games[g].encode()) & 1 for g in gi])
    cv = []
    for f in (0, 1):
        tr, te = fold == f, fold != f
        best, bs = None, -9
        for k in range(4):
            for src in SRCS:
                for c in CS:
                    eh = ehat(k, src, c)
                    for lam in LAMS:
                        s = cut(sf, v + lam * eh, tr)
                        if s > bs:
                            bs, best = s, (k, src, c, lam)
        k, src, c, lam = best
        vv = v + lam * ehat(k, src, c)
        cv.append({"chosen_on_fold": f, "key": KEYS[k], "src": src, "c": c, "lam": lam, "train_sf": bs,
                   "test_sf": cut(sf, vv, te), "test_qs": cut(qs, vv, te), "test_sf_collapse": cut(sf, vv, te & col),
                   "test_qs_collapse": cut(qs, vv, te & col)})
    # bootstrap by game of the overall best-by-sf setting
    top = max((x for x in grid if x["src"] in SRCS), key=lambda x: x["sf"] if np.isfinite(x["sf"]) else -9)
    k = KEYS.index(top["key"]); vv = v + top["lam"] * ehat(k, top["src"], top["c"])
    rng = np.random.default_rng(0); ng = len(games); bs_sf, bs_qs = [], []
    by = [np.nonzero(gi == g)[0] for g in range(ng)]
    for _ in range(a.boot):
        pick = np.concatenate([by[g] for g in rng.integers(0, ng, ng)])
        m = np.zeros(len(R), bool); cnt = np.bincount(pick, minlength=len(R))
        w_ = n * cnt
        for tgt, acc in ((sf, bs_sf), (qs, bs_qs)):
            mm = (cnt > 0) & np.isfinite(tgt)
            b = np.sum(w_[mm] * (v[mm] - tgt[mm]) ** 2)
            acc.append(1 - np.sum(w_[mm] * (vv[mm] - tgt[mm]) ** 2) / b if b > 0 else np.nan)
    passes = [x for x in cv if x["test_sf"] >= .05 and x["test_qs"] >= .05 and not (x["test_sf_collapse"] < 0) and not (x["test_qs_collapse"] < 0)]
    res = {"trees": len(out), "games": len(games), "rows": len(R), "nmin": NMIN,
           "n_sf": int(np.isfinite(sf).sum()), "n_qs": int(np.isfinite(qs).sum()), "n_collapse": int(col.sum()),
           "baseline_mse_sf_weighted": float(np.sum((n * (v - sf) ** 2)[np.isfinite(sf)]) / np.sum(n[np.isfinite(sf)])),
           "baseline_mse_qs_weighted": float(np.sum((n * (v - qs) ** 2)[np.isfinite(qs)]) / np.sum(n[np.isfinite(qs)])),
           "best_by_sf": top, "best_boot95_sf": [float(np.nanpercentile(bs_sf, 2.5)), float(np.nanpercentile(bs_sf, 97.5))],
           "best_boot95_qs": [float(np.nanpercentile(bs_qs, 2.5)), float(np.nanpercentile(bs_qs, 97.5))],
           "best_reference_within_final": max((x for x in grid if x["src"] in REF), key=lambda x: x["sf"] if np.isfinite(x["sf"]) else -9),
           "cv": cv, "verdict": "PASS" if len(passes) == 2 else "FAIL", "grid": grid, "seconds": round(time.time() - t0)}
    json.dump(res, open(a.out, "w"), indent=1)
    print("F2", json.dumps({k: v_ for k, v_ in res.items() if k != "grid"}), flush=True)
    for x in sorted((x for x in grid if x["src"] in SRCS), key=lambda x: -x["sf"] if np.isfinite(x["sf"]) else 9)[:12]:
        print("  ", json.dumps(x), flush=True)


if __name__ == "__main__":
    main()

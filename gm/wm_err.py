"""Error structure of the world model's child values.

Whether any world-model-valued max / min can work depends less on the error size than on how the
errors are shared between siblings. With independent sibling errors of sigma ~0.10, the max over b
children is biased up by ~sigma x E[max of b standard normals] (+0.12 at b = 5, +0.15 at b = 10),
and deeper minimax on such values gets worse, not better (Nau 1983; Lustrek, Gams & Bratko 2006:
correlated sibling errors remove the pathology). A readout of all children from the parent's
state (one shared forward) should have correlated sibling errors; stepping each child separately
should not. Measured here, per root move m, as the mover's win probability:

  E1   the evaluator on the true child board: 1 - max_r Q_child(r)            (the reference)
  E1v  the same from the child's value head: 1 - V_child
  Q0   the evaluator's Q head at the root (parent readout)
  W0   the world model's Q head at its prime of the root (parent readout, shared state)
  W1   the world model one O(1) step into the child: 1 - max_r Q (its heads at the child)
  W1v  the same from the world model's value head: 1 - V
and, on --two-ply roots, E2 / W2: min over replies of the grandchild's max Q (evaluator on the true
grandchildren / world model two steps in). Terminal children are exact and left out.

Reported per readout X against its reference (E1 for the one-ply readouts, E1v for W1v, E2 for W2):
  mae, bias        mean |X - ref|, mean (X - ref)
  rho              sibling error correlation (intraclass: 1 - mean within-root error variance /
                   total error variance; 0 = independent siblings, 1 = a shared offset)
  max_bias         mean over roots of max_m X - max_m ref (what a max backup inherits)
  top1             share of roots where argmax_m X = argmax_m ref
and the drift head (predicted |value error|) at each child against |W1v - E1v|: Spearman, and
the error in each drift quintile.

    python wm_err.py --ckpt EVAL.pt --wm WM.pt --pos data/shell_pos.json --roots 1500 --two-ply 200 --out err.json
"""
import argparse, json, os, sys, time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from wm_shell import Est, _quick_terminal  # noqa: E402


def roots_from(pos_file, n, seed=0):
    """The positions in pos_file, then random children of them (game middlegames), up to n."""
    fens = [p["fen"] for p in json.load(open(pos_file))]
    rng = np.random.default_rng(seed)
    out = [chess.Board(f) for f in fens]
    pool = []
    for f in fens:
        b = chess.Board(f)
        for m in b.legal_moves:
            c = b.copy(stack=False); c.push(m)
            if not c.is_game_over() and any(True for _ in c.legal_moves):
                pool.append(c)
    for i in rng.permutation(len(pool)):
        if len(out) >= n:
            break
        out.append(pool[i])
    return out[:n]


def readouts(est, roots, two_ply_n):
    """-> list per root of dict(moves, E1, E1v, Q0, W0, W1, W1v, drift, term, [E2, W2])."""
    torch = est.torch
    from world_model import select_state
    ac = torch.autocast(est.dev.type, dtype=torch.bfloat16, enabled=est.dev.type == "cuda")
    res = []
    for s in range(0, len(roots), 64):
        R = roots[s:s + 64]
        with torch.no_grad(), ac:
            pr, gr, ep, er, lr = est._enc(R)
            pol, q, v, h, _ = est.model(pr, gr, ep, return_hidden=True)
            q0 = est._read((pol, q, v), gr, lr)
            wh, st = est.wm.prime(h, pr, gr, er)
            w0 = est._read(wh, gr, lr)
            kids, owner = [], []
            for i, (b, ms) in enumerate(zip(R, lr)):
                for m in ms:
                    c = b.copy(stack=False); c.push(m)
                    kids.append(c); owner.append(i)
            kid_heads = []
            kq, kv, kd = [], [], []
            for k in range(0, len(kids), 1024):
                K = kids[k:k + 1024]
                idx = torch.tensor(owner[k:k + 1024], dtype=torch.long, device=est.dev)
                pk, gk, _, ek, lk = est._enc(K)
                hk, _ = est.wm.step(select_state(st, idx), pk, gk, ek, pr[idx],
                                    torch.ones(len(K), dtype=torch.long, device=est.dev))
                for (qq, vv), d in zip(est._read(hk, gk, lk), hk[4].float().cpu().numpy()):
                    kq.append(qq); kv.append(vv); kd.append(float(d))
        ev = est.evaluate(kids)                     # evaluator on the true children
        j = 0
        for i, (b, ms) in enumerate(zip(R, lr)):
            n = len(ms)
            row = {"moves": [m.uci() for m in ms], "Q0": q0[i][0].tolist(), "W0": w0[i][0].tolist(),
                   "E1": [], "E1v": [], "W1": [], "W1v": [], "drift": [], "term": []}
            for t in range(n):
                c = kids[j + t]
                tv = _quick_terminal(c, b.turn)
                row["term"].append(tv)
                cms, cq, cv = ev[j + t]
                row["E1"].append(1.0 - float(cq.max()) if len(cq) else (tv if tv is not None else 0.5))
                row["E1v"].append(1.0 - float(cv))
                row["W1"].append(1.0 - float(kq[j + t].max()) if len(kq[j + t]) else (tv if tv is not None else 0.5))
                row["W1v"].append(1.0 - float(kv[j + t]))
                row["drift"].append(kd[j + t])
            j += n
            res.append(row)
        print(f"roots {len(res)}/{len(roots)}", flush=True)
    # two plies on the first two_ply_n roots: evaluator on every grandchild vs world model two steps in
    for r_i in range(min(two_ply_n, len(roots))):
        b = roots[r_i]
        row = res[r_i]
        kids = []
        for u in row["moves"]:
            c = b.copy(stack=False); c.push(chess.Move.from_uci(u)); kids.append(c)
        grand = [[] for _ in kids]
        for i, c in enumerate(kids):
            if row["term"][i] is None:
                for m in c.legal_moves:
                    g = c.copy(stack=False); g.push(m); grand[i].append(g)
        kid_out, gr_out, _ = est.wm_tree(b, kids, grand)
        flat = [g for gs in grand for g in gs]
        ev = est.evaluate(flat) if flat else []
        e2, w2, off = [], [], 0
        for i, gs in enumerate(grand):
            if row["term"][i] is not None or not gs:
                e2.append(None); w2.append(None); off += len(gs); continue
            ve, vw = [], []
            for gi, g in enumerate(gs):
                tv = _quick_terminal(g, b.turn)
                if tv is not None:
                    ve.append(tv); vw.append(tv)
                else:
                    ve.append(float(ev[off + gi][1].max()) if len(ev[off + gi][1]) else 0.5)
                    vw.append(float(gr_out[i][gi][0].max()) if len(gr_out[i][gi][0]) else 0.5)
            e2.append(min(ve)); w2.append(min(vw)); off += len(gs)
        row["E2"], row["W2"] = e2, w2
        if r_i % 20 == 0:
            print(f"two-ply {r_i}/{two_ply_n}", flush=True)
    return res


def stats(rows, x, ref):
    """Error statistics of readout x against ref over non-terminal moves of each root."""
    errs, mx, top, groups = [], [], [], []
    for r in rows:
        if x not in r or ref not in r:
            continue
        keep = [i for i, t in enumerate(r["term"]) if t is None and r[x][i] is not None and r[ref][i] is not None]
        if len(keep) < 2:
            continue
        a = np.array([r[x][i] for i in keep]); b = np.array([r[ref][i] for i in keep])
        e = a - b
        errs.append(e); groups.append(len(e))
        mx.append(a.max() - b.max())
        top.append(int(np.argmax(a) == np.argmax(b)))
    if not errs:
        return None
    allv = np.concatenate(errs)
    within = np.mean([e.var() for e in errs])
    return {"roots": len(errs), "moves": int(len(allv)), "mae": float(np.abs(allv).mean()),
            "bias": float(allv.mean()), "sd": float(allv.std()),
            "rho": float(1 - within / max(allv.var(), 1e-12)),
            "max_bias": float(np.mean(mx)), "top1": float(np.mean(top))}


def spearman(x, y):
    """Rank correlation (average ranks for ties), numpy only."""
    def rank(a):
        o = np.argsort(a, kind="mergesort")
        r = np.empty(len(a)); r[o] = np.arange(len(a))
        _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
        sums = np.bincount(inv, weights=r)
        return sums[inv] / cnt[inv]
    return float(np.corrcoef(rank(np.asarray(x)), rank(np.asarray(y)))[0, 1])


def drift_stats(rows):
    d, e = [], []
    for r in rows:
        for i, t in enumerate(r["term"]):
            if t is None:
                d.append(r["drift"][i]); e.append(abs(r["W1v"][i] - r["E1v"][i]))
    d, e = np.array(d), np.array(e)
    q = np.quantile(d, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(d, q)
    return {"n": int(len(d)), "spearman": spearman(d, e),
            "mean_abs_err_by_drift_quintile": [float(e[bins == k].mean()) for k in range(5)],
            "mean_drift_by_quintile": [float(d[bins == k].mean()) for k in range(5)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--pos", default=os.path.join(HERE, "data", "shell_pos.json"))
    ap.add_argument("--roots", type=int, default=1500)
    ap.add_argument("--two-ply", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    est = Est(a.ckpt, a.wm, a.device)
    roots = roots_from(a.pos, a.roots)
    rows = readouts(est, roots, a.two_ply)
    S = {x: stats(rows, x, ref) for x, ref in (("Q0", "E1"), ("W0", "E1"), ("W1", "E1"), ("W1v", "E1v"),
                                                ("E1v", "E1"), ("W2", "E2"))}
    S["drift"] = drift_stats(rows)
    # what the parent readouts and the stepped children pick, against the exact two-ply shell
    S["vs_E2"] = {x: stats(rows, x, "E2") for x in ("E1", "Q0", "W0", "W1", "W2")}
    out = {"ckpt": a.ckpt, "wm": a.wm, "roots": len(rows), "secs": round(time.time() - t0, 1), "stats": S}
    json.dump(out, open(a.out, "w"), indent=1)
    json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
    for k, v in S.items():
        print(k, json.dumps(v), flush=True)


if __name__ == "__main__":
    main()

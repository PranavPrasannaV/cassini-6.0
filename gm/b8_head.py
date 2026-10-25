"""Can a small head on the frozen evaluator trunk predict the evaluator's own leaf-value error against independent
labels? Uncertainty-weighted backups need such a predictor; below Spearman .3 on held-out positions there is nothing
to weight with.

The error is that of the value the search backs up: leaf "q" = max over the legal moves of sigmoid(Q) (expected
score of the side to move, [0, 1]). Two labels, neither derived from the evaluator's own readouts:
  sf   Stockfish's best move, max over the legal moves of the train pack's per-move win (ChessBench gives every legal
       move one; the Q head never trained on these, the value head never saw them)
  bt4  BT4's network value, (1 + q) / 2 from the bt4pack part (the evaluator is distilled from BT4, so this error is
       distillation error; sf is the stricter reference)
Positions: the same unseen pool as q_probe.py (the unread end of each rank's slice of the training order), split at
random into train / val (and an early-stopping tenth of train).

Reported on val, Spearman of the prediction against the squared error r^2 (bootstrap 95% CI), per label:
  free proxies (no training): |leaf - value head|, the value bins' std, policy entropy, 1 - max prior, -(Q gap top-1
    to top-2)
  head "scal": an MLP on the scalar readouts only; head "full": an MLP on the pooled trunk state [mean, amax] (2d) +
    the scalars. Both predict log E[r^2] (Gaussian NLL, mean 0, so bias is part of the error, as it is for the search)
  cross: the head trained on one label scored against the other (an error head that only learned label noise fails it)
  by phase (pieces <= 12, 13-24, >= 25), precision of the top 10% predictions for the worst 10% errors, calibration
    deciles (mean prediction vs mean r^2)
  --collapse FILE...: relabel-format files of positions from our own games ({"positions": [{"fen", "new": {uci: win}}]}),
    label = max win: the same Spearman there, plus where those positions' predictions fall in the val distribution
Pass bar: Spearman >= .3 for head "full", label sf. Heads and feature scalers are saved to OUT.pt.

    python b8_head.py --ckpt EV.pt --out b8.json [--n-train 150000] [--n-val 20000] [--collapse rl.json ...]
"""
import argparse, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from model import VALUE_BINS  # noqa: E402
import q_probe as QP  # noqa: E402

SCAL = ["leaf", "value", "absdiff", "vstd", "entropy", "pmax", "qgap", "nlegal", "pieces"]
PROXY = {"absdiff": 1, "vstd": 1, "entropy": 1, "pmax": -1, "qgap": -1}     # sign: larger = more uncertain


def fetch(rd, g, a):
    """Board key, legal move codes, Stockfish's best win (max over moves) and BT4's value; 5 range reads."""
    o = rd.rows(f"{a.pack}.offsets.npy", g, g + 2).astype(np.int64)
    m0, m1 = int(o[0]), int(o[1])
    board = rd.rows(f"{a.pack}.boards.npy", g, g + 1)[0]
    codes = rd.rows(f"{a.pack}.moves.npy", m0, m1).astype(np.int64)
    sfw = rd.rows(f"{a.pack}.win.npy", m0, m1).astype(np.float64) / 65535.0
    s, _, p = QP.part_of(g, a.part, a.total, a.k)
    rec = rd.rows(f"{p}.bt4.npy", g - s, g - s + 1)[0]
    bq = float(rec["q"]) if rec.dtype.names and "q" in rec.dtype.names else float("nan")
    return {"g": int(g), "board": np.asarray(board, np.uint8), "codes": codes, "sf": float(sfw.max()),
            "bt4": (1.0 + bq) / 2.0}


def fetch_retry(rd, g, a, tries=4, wait=60):
    """fetch, retried with 1, 2, 3 min pauses after a slice_pack give-up (SystemExit once its own range-read retries
    run out); None if every try fails. Without give-ups the positions are the same as fetch's."""
    for t in range(tries):
        try:
            return fetch(rd, g, a)
        except SystemExit:
            if t + 1 < tries:
                time.sleep(wait * (t + 1))
    return None


@torch.no_grad()
def features(net, dev, pos, bs=512):
    """(pooled (n, 2d) float16, scalars (n, len(SCAL)) float32) for positions with "board" and "codes"."""
    pooled, scal = [], []
    centers = (torch.arange(VALUE_BINS, device=dev, dtype=torch.float32) + 0.5) / VALUE_BINS
    for s in range(0, len(pos), bs):
        P = pos[s:s + bs]
        boards = torch.from_numpy(np.stack([p["board"] for p in P])).to(dev)
        n = torch.tensor([len(p["codes"]) for p in P], device=dev)
        rows = torch.repeat_interleave(torch.arange(len(P), device=dev), n)
        codes = torch.from_numpy(np.concatenate([p["codes"] for p in P])).to(dev)
        pieces, glob, ep = decode_board(boards)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pl, ql, vl, _, pv = net(pieces, glob, ep, return_hidden=True)
        idx = move_index(codes, glob[:, 14].bool()[rows])
        L = int(n.max())
        col = torch.arange(len(codes), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        lg = torch.full((len(P), L), float("-inf"), device=dev)
        lg[rows, col] = pl[rows, idx].float()
        q = torch.full((len(P), L), -1.0, device=dev)
        q[rows, col] = torch.sigmoid(ql[rows, idx].float())
        pr = lg.softmax(1)
        ent = -(pr * torch.log(pr.clamp_min(1e-12))).sum(1)
        top2 = q.topk(min(2, L), 1).values
        leaf = top2[:, 0]
        qgap = top2[:, 0] - top2[:, 1] if L > 1 else torch.ones_like(leaf)
        qgap = torch.where(n > 1, qgap, torch.ones_like(qgap))
        vp = vl.float().softmax(-1)
        v = (vp * centers).sum(-1)
        vstd = ((vp * (centers - v.unsqueeze(1)) ** 2).sum(-1)).sqrt()
        npc = (pieces != 0).sum(1).float()
        scal.append(torch.stack([leaf, v, (leaf - v).abs(), vstd, ent, pr.max(1).values, qgap,
                                 torch.log(n.float()), npc], 1).cpu())
        pooled.append(pv.half().cpu())
    return torch.cat(pooled).numpy(), torch.cat(scal).numpy()


def spearman(a, b):
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    d = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def sp_ci(a, b, reps=200, seed=0):
    """Spearman with a bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    n = len(a)
    bs = [spearman(a[i], b[i]) for i in (rng.integers(0, n, n) for _ in range(reps))] if n >= 10 else []
    r = lambda x: round(x, 4)
    return {"rho": r(spearman(a, b)), "lo": r(float(np.percentile(bs, 2.5))) if bs else None,
            "hi": r(float(np.percentile(bs, 97.5))) if bs else None, "n": int(n)}


class Head(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def fit(X, r2, dev, seed=0, epochs=40, bs=2048, lr=1e-3, patience=4):
    """A head predicting s = log E[r^2 | x] (loss 0.5 (s + r^2 e^-s)), early-stopped on a tenth of X; returns
    (head, mean, std, log)."""
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    perm = torch.randperm(n, generator=g)
    nv = max(1, n // 10)
    vi, ti = perm[:nv], perm[nv:]
    X = torch.as_tensor(X, dtype=torch.float32)
    mu, sd = X[ti].mean(0), X[ti].std(0).clamp_min(1e-6)
    Xn = ((X - mu) / sd).to(dev)
    y = torch.as_tensor(r2, dtype=torch.float32).clamp_min(1e-8).to(dev)
    torch.manual_seed(seed)
    head = Head(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    nll = lambda s, t: (0.5 * (s + t * torch.exp(-s))).mean()
    best, state, bad, log = float("inf"), None, 0, []
    with torch.no_grad():
        head.f[-1].bias.fill_(float(torch.log(y[ti.to(dev)].mean())))
    for ep in range(epochs):
        head.train()
        sh = ti[torch.randperm(len(ti), generator=g)].to(dev)
        for s in range(0, len(sh), bs):
            b = sh[s:s + bs]
            loss = nll(head(Xn[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            vl = float(nll(head(Xn[vi.to(dev)]), y[vi.to(dev)]))
        log.append(round(vl, 5))
        if vl < best - 1e-5:
            best, bad = vl, 0
            state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(state)
    head.eval()
    return head, mu, sd, log


@torch.no_grad()
def predict(hd, X, dev):
    head, mu, sd = hd[0], hd[1], hd[2]
    Xn = ((torch.as_tensor(X, dtype=torch.float32) - mu) / sd).to(dev)
    return torch.cat([head(Xn[s:s + 8192]) for s in range(0, len(Xn), 8192)]).cpu().numpy()


def report(pred, r2, sc):
    """Spearman (CI), by phase, precision@10%, calibration deciles."""
    out = {"all": sp_ci(pred, r2)}
    pcs = sc[:, SCAL.index("pieces")]
    for nm, m in (("pieces<=12", pcs <= 12), ("pieces13-24", (pcs >= 13) & (pcs <= 24)), ("pieces>=25", pcs >= 25)):
        out[nm] = sp_ci(pred[m], r2[m]) if m.sum() >= 10 else {"n": int(m.sum())}
    k = max(1, len(pred) // 10)
    out["prec_at_10pct"] = round(len(set(np.argsort(-pred)[:k].tolist()) & set(np.argsort(-r2)[:k].tolist())) / k, 4)
    dec = np.array_split(np.argsort(pred), 10)
    out["deciles"] = [{"pred_rmse": round(float(np.sqrt(np.mean(np.exp(np.minimum(pred[d], 50.0))))), 4),
                       "obs_rmse": round(float(np.sqrt(np.mean(r2[d]))), 4)} for d in dec if len(d)]
    return out


def collapse_positions(files):
    from chessbench_map import board_key, move_code
    out = []
    for f in files:
        for p in json.load(open(f))["positions"]:
            new = p.get("new") or {}
            if not new:
                continue
            ms = sorted(new)
            out.append({"fen": p["fen"], "board": np.frombuffer(board_key(p["fen"]), np.uint8).copy(),
                        "codes": np.array([move_code(u) for u in ms], np.int64), "sf": float(max(new.values())),
                        "src": os.path.basename(f)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=150_000)
    ap.add_argument("--n-val", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--collapse", nargs="*", default=[])
    ap.add_argument("--pack", default="packed/train")
    ap.add_argument("--total", type=int, default=520_432_900)
    ap.add_argument("--head", type=int, default=64_000_000)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--consumed", type=int, default=500_000 * 256)
    ap.add_argument("--margin", type=int, default=1_000_000)
    ap.add_argument("--part", type=int, default=8_000_000)
    ap.add_argument("--k", type=int, default=8)
    # the fetch is latency-bound (5 small range reads per position, each on a fresh HTTPS connection); ex.map keeps
    # the order, so the results do not depend on the worker count
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--local", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    N = a.n_train + a.n_val
    g = QP.unseen(N, a.seed, a.total, a.head, a.ranks, a.consumed, a.margin)
    rd = QP.Local(a.local) if a.local else QP.Remote()
    with ThreadPoolExecutor(a.workers) as ex:
        pos = list(ex.map(lambda x: fetch_retry(rd, int(x), a), g))
    lost = sum(p is None for p in pos)
    if lost > 0.005 * N:
        raise SystemExit(f"b8_head: {lost} of {N} positions unreadable after retries (> 0.5%)")
    pos = [p for p in pos if p is not None]
    print(f"{len(pos)} v5-unseen positions fetched, {lost} unreadable dropped ({time.time() - t0:.0f} s)", flush=True)
    dev = torch.device(a.device)
    net = load(a.ckpt, dev)
    pv, sc = features(net, dev, pos)
    print(f"features {pv.shape} + {sc.shape[1]} scalars ({time.time() - t0:.0f} s)", flush=True)
    lab = {"sf": np.array([p["sf"] for p in pos]), "bt4": np.array([p["bt4"] for p in pos])}
    ok = np.isfinite(lab["bt4"]) & np.isfinite(lab["sf"])
    perm = np.random.default_rng(a.seed).permutation(np.flatnonzero(ok))
    va, tr = perm[:a.n_val], perm[a.n_val:]
    leaf = sc[:, SCAL.index("leaf")].astype(np.float64)
    r2 = {k: (leaf - y) ** 2 for k, y in lab.items()}
    res = {"ckpt": a.ckpt, "n_train": int(len(tr)), "n_val": int(len(va)), "seed": a.seed, "dropped_nonfinite": int((~ok).sum()),
           "dropped_unreadable": int(lost),
           "leaf_error": {k: {"bias": round(float(np.mean(leaf[va] - lab[k][va])), 4),
                              "rmse": round(float(np.sqrt(np.mean(r2[k][va]))), 4)} for k in lab},
           "label_gap_sf_minus_bt4_rmse": round(float(np.sqrt(np.mean((lab["sf"][va] - lab["bt4"][va]) ** 2))), 4),
           "proxies": {}, "heads": {}}
    for k in lab:
        res["proxies"][k] = {nm: sp_ci(sgn * sc[va, SCAL.index(nm)], r2[k][va]) for nm, sgn in PROXY.items()}
    Xs = sc.astype(np.float32)
    Xf = np.concatenate([pv.astype(np.float32), Xs], 1)
    heads = {}
    for k in lab:
        for hn, X in (("scal", Xs), ("full", Xf)):
            hd = fit(X[tr], r2[k][tr], dev, seed=a.seed)
            heads[(k, hn)] = hd
            p = predict(hd, X[va], dev)
            other = "bt4" if k == "sf" else "sf"
            res["heads"][f"{hn}_{k}"] = {"val": report(p, r2[k][va], sc[va]), "cross_" + other: sp_ci(p, r2[other][va]),
                                         "epochs": len(hd[3]), "es_nll": hd[3]}
            print(f"head {hn}/{k}: rho {res['heads'][f'{hn}_{k}']['val']['all']} ({time.time() - t0:.0f} s)", flush=True)
    if a.collapse:
        cp = collapse_positions(a.collapse)
        if cp:
            cpv, csc = features(net, dev, cp)
            cr2 = (csc[:, SCAL.index("leaf")].astype(np.float64) - np.array([p["sf"] for p in cp])) ** 2
            hd = heads[("sf", "full")]
            p = predict(hd, np.concatenate([cpv.astype(np.float32), csc.astype(np.float32)], 1), dev)
            pva = predict(hd, Xf[va], dev)
            res["collapse"] = {"files": [os.path.basename(f) for f in a.collapse], "n": len(cp),
                               "leaf_rmse_vs_sf": round(float(np.sqrt(cr2.mean())), 4),
                               "full_sf": sp_ci(p, cr2),
                               "absdiff_proxy": sp_ci(csc[:, SCAL.index("absdiff")], cr2),
                               "pred_percentile_in_val": {"mean": round(float(np.mean([np.mean(pva < x) for x in p])), 4),
                                                          "median": round(float(np.median([np.mean(pva < x) for x in p])), 4)},
                               "val_top10_threshold_share": round(float(np.mean(p >= np.percentile(pva, 90))), 4)}
    best = res["heads"]["full_sf"]["val"]["all"]["rho"]
    res["bar"] = {"rule": "head full, label sf: Spearman >= .3", "rho": best, "pass": bool(best >= 0.3)}
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save({"scal": SCAL, "heads": {f"{hn}_{k}": {"state": hd[0].state_dict(), "mu": hd[1], "sd": hd[2],
                                                       "d": int(hd[1].numel())} for (k, hn), hd in heads.items()}},
               os.path.splitext(a.out)[0] + ".pt")
    print(json.dumps({k: res[k] for k in ("leaf_error", "label_gap_sf_minus_bt4_rmse", "bar")}, indent=1))
    print(f"B8 HEAD {'PASS' if res['bar']['pass'] else 'FAIL'} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

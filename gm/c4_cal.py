"""Put Stockfish's scores of our own hard positions on BT4's value scale, calibrated against BT4's root value on a
sample of them.

    python c4_cal.py --pos C4POS.json --sfl SFL.jsonl [...] --lc0 BIN --net NET --out CAL.json [--n 3000] [--nodes 800]
                     [--seed 0] [--all-weights]

Stockfish 19's WDL model is far more decisive than BT4's value (-145 cp can be an expected score of 0.027). On N
labelled positions (seeded; Stockfish's best move scored, no mate, |cp| <= 1200; by default only weight-1 positions,
i.e. not the ones picked for an engine disagreement or a loss window, which would flatten the fit) BT4 (lc0, NODES
nodes, UCI_ShowWDL) gives its root expected score. Two one-parameter fits es = 1 / (1 + exp(-cp / S)):
  S_quantile   the sorted logistic scores match BT4's sorted scores (same distribution: Stockfish's ordering on BT4's
               scale; the one c4_pack.py uses, "S")
  S_mean       least squares on the pairs (the conditional mean; attenuated where the engines disagree)
plus a table by cp bin (BT4's mean, both fits, Stockfish's own es). Output JSON: S, S_quantile, S_mean, rmse of each,
bins, n, nodes, net, pairs [[cp, sf_es, bt4_es], ...].
"""
import argparse, json, math, os, random, time

import chess
import chess.engine
import numpy as np


def logistic(cp, S):
    return 1.0 / (1.0 + np.exp(-np.asarray(cp, float) / S))


def fit(cp, es):
    cp, es = np.asarray(cp, float), np.asarray(es, float)
    grid = np.exp(np.linspace(math.log(30), math.log(2000), 400))
    mean_err = [float(np.mean((logistic(cp, S) - es) ** 2)) for S in grid]
    se = np.sort(es)
    q_err = [float(np.mean((np.sort(logistic(cp, S)) - se) ** 2)) for S in grid]
    Sm, Sq = float(grid[int(np.argmin(mean_err))]), float(grid[int(np.argmin(q_err))])
    return {"S_mean": round(Sm, 1), "S_quantile": round(Sq, 1),
            "rmse_mean": round(math.sqrt(min(mean_err)), 4),
            "rmse_quantile_fit_on_pairs": round(float(np.sqrt(np.mean((logistic(cp, Sq) - es) ** 2))), 4)}


def bins(cp, sf, es, Sq, Sm):
    edges = [-1200, -600, -300, -150, -75, -25, 25, 75, 150, 300, 600, 1201]
    cp, sf, es = (np.asarray(x, float) for x in (cp, sf, es))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (cp >= lo) & (cp < hi)
        if m.any():
            out.append({"cp": [lo, hi], "n": int(m.sum()), "bt4": round(float(es[m].mean()), 4),
                        "quantile_fit": round(float(logistic(cp[m], Sq).mean()), 4),
                        "mean_fit": round(float(logistic(cp[m], Sm).mean()), 4), "sf_wdl": round(float(sf[m].mean()), 4)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", required=True)
    ap.add_argument("--sfl", nargs="+", required=True)
    ap.add_argument("--lc0", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--nodes", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-weights", action="store_true")
    ap.add_argument("--engine-args", default="")   # extra lc0 command-line flags (e.g. --backend=...)
    a = ap.parse_args()
    P = json.load(open(a.pos))
    rows, seen = [], set()
    for path in a.sfl:
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r["i"] in seen:
                continue
            seen.add(r["i"])
            c = (r.get("cands") or {}).get(r.get("sf_best"))
            if not c or c.get("mate") is not None or c.get("cp") is None or abs(c["cp"]) > 1200 or c.get("es") is None:
                continue
            if not a.all_weights and P[r["i"]].get("weight", 1) != 1:
                continue
            rows.append((r["i"], r["fen"], c["cp"], c["es"]))
    random.Random(a.seed).shuffle(rows)
    rows = sorted(rows[:a.n])
    print(f"{len(seen)} labelled positions, {len(rows)} sampled for calibration ({a.nodes} lc0 nodes each)", flush=True)
    eng = chess.engine.SimpleEngine.popen_uci([a.lc0, f"--weights={a.net}"] + a.engine_args.split())
    if "UCI_ShowWDL" in eng.options:
        eng.configure({"UCI_ShowWDL": True})
    pairs, t0 = [], time.time()
    for k, (i, fen, cp, sf_es) in enumerate(rows):
        b = chess.Board(fen)
        info = eng.analyse(b, chess.engine.Limit(nodes=a.nodes), game=object())
        w = info.get("wdl")
        if w is None:
            raise SystemExit("lc0 gave no wdl (UCI_ShowWDL)")
        w = w.pov(b.turn)
        tot = max(w.wins + w.draws + w.losses, 1)
        pairs.append([cp, sf_es, round((w.wins + 0.5 * w.draws) / tot, 5)])
        if (k + 1) % 500 == 0:
            print(f"[{time.time() - t0:5.0f}s] {k + 1}/{len(rows)}", flush=True)
    eng.quit()
    cp, sf, es = zip(*pairs)
    f = fit(cp, es)
    out = {"S": f["S_quantile"], **f, "n": len(pairs), "nodes": a.nodes, "net": os.path.basename(a.net),
           "weights": "all" if a.all_weights else "1", "seed": a.seed,
           "bins": bins(cp, sf, es, f["S_quantile"], f["S_mean"]), "pairs": pairs}
    json.dump(out, open(a.out, "w"))
    print("C4 CAL", json.dumps({k: v for k, v in out.items() if k not in ("pairs", "bins")}), flush=True)
    for x in out["bins"]:
        print("  ", json.dumps(x), flush=True)


if __name__ == "__main__":
    main()

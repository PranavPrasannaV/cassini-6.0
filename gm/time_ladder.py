"""Time ladder: would more search have saved the losing moves?

The loss-window positions of Cassini's games against Stockfish (lw_positions.py -> relabel.py --fens: every legal
move labelled by Stockfish 19) are searched again by PUCT-RS with the engine's settings at fixed visit budgets of
1x, 2x, 4x and 8x the tree the engine had in the game (the PGN depth field, thousands of nodes). Positions whose
played move lost at least --min-regret win probability are the errors; --controls positions below it are the
control. Fresh tree per search (no reuse), the evaluation cache kept across searches (an evaluation depends on the
board key alone). Per position and multiple: the move, its regret against the Stockfish labels, the visit share
and prior of Stockfish's best move. If regret falls with budget, time management and search changes can fix
these losses; if it stays, the evaluator misjudges them and only training can.

    python time_ladder.py --ckpt CK --relabel rl_lw.json --out ladder.json [--mults 1,2,4,8] [--min-regret 0.03]
"""
import argparse, json, os, random, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from mars_tree import _uci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--relabel", required=True, help="relabel.py --fens output of lw_positions.py entries")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mults", default="1,2,4,8")
    ap.add_argument("--min-regret", type=float, default=0.03)
    ap.add_argument("--controls", type=int, default=40)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    rl = json.load(open(a.relabel))["positions"]
    for r in rl:
        r["played_regret"] = max(r["new"].values()) - r["new"].get(r["played"], 0.0)
    err = [i for i, r in enumerate(rl) if r["played_regret"] >= a.min_regret]
    rest = [i for i, r in enumerate(rl) if r["played_regret"] < a.min_regret]
    ctl = sorted(random.Random(0).sample(rest, min(a.controls, len(rest))))
    mults = [float(x) for x in a.mults.split(",")]
    R = json.load(open(a.out)) if os.path.exists(a.out) else {"rows": {}}
    R.update(ckpt=os.path.basename(a.ckpt), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", mults=mults,
             min_regret=a.min_regret, n_err=len(err), n_ctl=len(ctl), env={k: v for k, v in os.environ.items()
                                                                           if k.startswith("CM_")})
    eng = PuctRS(load(a.ckpt, dev), dev, syzygy=a.syzygy if os.path.isdir(a.syzygy) else None,
                 compile=a.compile, compile_buckets=(64,) if a.compile else (), nncache=300000)
    t0 = time.time(); eng.warmup(); R["warmup_s"] = round(time.time() - t0, 1)
    for i in err + ctl:
        r = rl[i]
        if str(i) in R["rows"]:
            continue
        b = chess.Board()
        for u in r["moves"]:
            b.push_uci(u)
        assert b.fen() == r["fen"], (i, b.fen(), r["fen"])
        new = r["new"]; best = max(new, key=new.get)
        row = {"set": "err" if i in err else "ctl", "game": r.get("game"), "played": r["played"],
               "played_regret": round(r["played_regret"], 5), "sf_best": best, "nodes_k": r.get("nodes_k"),
               "tmove": r.get("tmove"), "pieces": len(b.piece_map()), "by_mult": {}}
        for m in mults:
            sims = int(m * max(1000, 1000 * (r.get("nodes_k") or 1)))
            t1 = time.time()
            mv, info = eng.search(b.copy(), sims=sims)
            d = {"move": mv.uci(), "regret": round(max(new.values()) - new.get(mv.uci(), 0.0), 5),
                 "secs": round(time.time() - t1, 3), "sims": sims, "nodes": info.get("nodes"),
                 "value": info.get("value")}
            tr = getattr(eng, "last_tree", None)
            if tr is not None and "nodes" in info:       # a real search (not mate-in-one / tablebase / single move)
                codes, prior, _, nv, _ = tr.node_edges(0)
                u = [_uci(c) for c in codes]; nv = np.asarray(nv, np.float64)
                if best in u:
                    j = u.index(best)
                    d.update(best_share=round(float(nv[j] / max(nv.sum(), 1.0)), 4), best_prior=round(float(prior[j]), 4),
                             best_prior_rank=int(1 + np.sum(np.asarray(prior) > prior[j])))
                if r["played"] in u:
                    j = u.index(r["played"])
                    d["played_share"] = round(float(nv[j] / max(nv.sum(), 1.0)), 4)
            row["by_mult"][f"{m:g}"] = d
        R["rows"][str(i)] = row
        print(i, row["set"], r["played"], round(r["played_regret"], 3), "->",
              " ".join(f"{k}x {v['move']} {v['regret']:.3f}" for k, v in row["by_mult"].items()), flush=True)
        json.dump(R, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    summ = {}
    k1 = f"{mults[0]:g}"
    groups = {s: [x for x in R["rows"].values() if x["set"] == s] for s in ("err", "ctl")}
    # this checkpoint's own errors at the smallest budget, whichever engine played the game
    groups["own"] = [x for x in R["rows"].values() if x["by_mult"][k1]["regret"] >= a.min_regret]
    for s, rows in groups.items():
        if not rows:
            continue
        summ[s] = {"n": len(rows), "played_regret": round(float(np.mean([x["played_regret"] for x in rows])), 5)}
        for m in mults:
            k = f"{m:g}"
            g = [x["by_mult"][k]["regret"] for x in rows]
            summ[s][k + "x"] = {"regret": round(float(np.mean(g)), 5),
                                "fixed": round(float(np.mean([v < a.min_regret for v in g])), 3)}
    R["summary"] = summ
    print(json.dumps(summ, indent=1), flush=True)
    json.dump(R, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()

"""Compare PUCT-RS search settings at a fixed visit budget on Stockfish-19-labelled positions (GPU).

The engine runs as released (compile default, bucket 64, CUDA graphs, evaluation cache). The relabel file holds each
position's fen and every legal move's expected score. Each arm is a PuctRS keyword set, the first one the base; it
searches every position from a fresh tree, and the regret of its move is paired with the base arm's, position by
position (mean difference, bootstrap 95% CI, and how often the arm's move is better / worse).

    python b4_screen.py --ckpt V5.pt --relabel rl.json --sims 32000 --out b4.json \\
        --arms "base:;cf:cpuct_factor=3.894;col:collide=1;pt:ptemp=1.36;bq:bestq=0.3"

A resumed run skips the arms already in --out (same positions and budget only). --only base,cf,col runs those arms of
the table, in that order.
"""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import chess  # noqa: E402
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402

ARMS = ("base:;cf:cpuct_factor=3.894;cfh:cpuct_factor=1.947;col:collide=1;pt:ptemp=1.36;fpu:q0=fpu;bq:bestq=0.3;"
        "qk:leaf=qk;qkf:leaf=qk,q0=topk;"
        # cfh, qk and col together: the three arms that were not worse than base on their own
        "cqc:cpuct_factor=1.947,leaf=qk,collide=1;"
        # R1 asymmetric reply search (2026-11-06): the opponent's priors flatter (temperature, uniform floor) or
        # shifted toward the replies the Q head rates best for the opponent; our own nodes unchanged
        "po15:popp=1.5;po2:popp=2.0;po3:popp=3.0;pm25:pmix_opp=0.25;pq50:pq_opp=0.5")


def parse_arms(spec):
    out = []
    for part in (x for x in spec.split(";") if x.strip()):
        name, _, kv = part.partition(":")
        kw = {}
        for item in (x for x in kv.split(",") if x):
            k, v = item.split("=")
            try:
                kw[k] = int(v)
            except ValueError:
                try:
                    kw[k] = float(v)
                except ValueError:
                    kw[k] = v
        out.append((name.strip(), kw))
    assert out and len({n for n, _ in out}) == len(out), spec
    return out


def paired(base, arm, B=10000, seed=0):
    d = np.asarray(arm) - np.asarray(base)
    g = np.random.default_rng(seed)
    bs = d[g.integers(0, len(d), (B, len(d)))].mean(1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "better": int((d < -1e-6).sum()), "worse": int((d > 1e-6).sum()), "same": int((np.abs(d) <= 1e-6).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--relabel", required=True, help="positions with fen and new (move -> expected score)")
    ap.add_argument("--n", type=int, default=0, help="at most this many positions (0 = all)")
    ap.add_argument("--sims", type=int, default=32000)
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--only", default="", help="comma list of --arms names to run in this order (first = base)")
    ap.add_argument("--nncache", type=int, default=300000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    rl = json.load(open(a.relabel))["positions"]
    if a.n:
        rl = rl[:a.n]
    boards = [chess.Board(r["fen"]) for r in rl]
    new = [r["new"] for r in rl]
    model = load(a.ckpt, dev)
    R = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if R:
        assert R["n"] == len(rl) and R["sims"] == a.sims, "resume: other positions or budget"
    R.update({"ckpt": os.path.basename(a.ckpt), "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
              "n": len(rl), "sims": a.sims, "relabel": os.path.basename(a.relabel),
              "env": {k: os.environ.get(k) for k in ("CM_SCAN_INFER", "CM_SCAN_BD", "CM_SCAN_WARPS", "CM_SCAN_STAGES",
                                                     "CM_BF16W")}})
    R.setdefault("arms", {})
    arms = parse_arms(a.arms)
    if a.only:                                     # arms by name, for callers that cannot pass ';' ':' '='
        tab = dict(arms)
        arms = [(n, tab[n]) for n in a.only.split(",") if n]
    for name, kw in arms:
        if name in R["arms"]:
            continue
        eng = PuctRS(model, dev, batch=64, syzygy=None, reuse=False, nncache=a.nncache,
                     compile="default" if cuda else "", compile_buckets=(64,) if cuda else (), **kw)
        t0 = time.time()
        eng.warmup()
        r = {"kw": kw, "warmup_s": round(time.time() - t0, 1)}
        reg, moves, nodes, visits, secs, coll = [], [], [], [], [], []
        for b, nw in zip(boards, new):
            t1 = time.time()
            m, info = eng.search(b.copy(), sims=a.sims)
            secs.append(time.time() - t1)
            reg.append(max(nw.values()) - nw.get(m.uci(), 0.0))
            moves.append(m.uci()); nodes.append(info.get("nodes", 0))
            visits.append(float(np.sum(eng.last_tree.root_stats()[1])) if "nodes" in info else 0.0)
            coll.append(eng.last_tree.collisions() if kw.get("collide") and "nodes" in info else 0)
        r.update({"regret": float(np.mean(reg)), "regret_per_pos": [round(x, 5) for x in reg], "moves": moves,
                  "nodes_mean": float(np.mean(nodes)), "root_visits_mean": float(np.mean(visits)),
                  "s_per_pos": round(float(np.mean(secs)), 3), "collisions_mean": float(np.mean(coll))})
        R["arms"][name] = r
        base = R["arms"].get(arms[0][0])
        if base is not None and name != arms[0][0]:
            r["vs_base"] = paired(base["regret_per_pos"], r["regret_per_pos"])     # both rounded alike
        print(name, kw, f"regret {r['regret']:.5f}", f"{r['s_per_pos']:.2f} s/pos", f"visits {r['root_visits_mean']:.0f}",
              *([f"vs base {r['vs_base']['mean_diff']:+.5f} ({r['vs_base']['ci95'][0]:+.5f}..{r['vs_base']['ci95'][1]:+.5f}),"
                 f" better {r['vs_base']['better']} worse {r['vs_base']['worse']}"] if "vs_base" in r else []), flush=True)
        json.dump(R, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
        del eng
        if cuda:
            torch.cuda.empty_cache()
    print("B4 SCREEN DONE")


if __name__ == "__main__":
    main()

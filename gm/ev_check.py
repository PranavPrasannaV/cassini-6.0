"""Score one evaluator checkpoint on the 400 Stockfish-19-relabelled test positions (relabel.py,
5 s per move) the way compile_check.py scores compile modes: the raw network (policy and Q heads'
top move, no search) and PUCT-RS at a fixed node budget and at fixed time, for each cpuct.
Per-position regrets are saved, so checkpoints scored by separate runs can be compared position
by position.

    python ev_check.py --ckpt CKPT --tag NAME --val /mnt/data/val --relabel rl.json \\
        --cpucts 1.8,2.5 [--sims 2000] [--secs 2.3] --out ev.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load, evaluate  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from search_diag import positions  # noqa: E402
from compile_check import bench, gpu_state  # noqa: E402


def raw_heads(model, dev, pos, new):
    """Regret of the policy head's and the Q head's top move, no search."""
    out = {"pol": [], "q": []}
    mv = {"pol": [], "q": []}            # each head's chosen move, saved beside its regret
    mae = []
    boards = [b for b, _, _ in pos]
    for s in range(0, len(boards), 64):
        for k, (ms, p, q, _) in enumerate(evaluate(model, boards[s:s + 64], dev)):
            nw = new[s + k]; best = max(nw.values())
            for head, x in (("pol", p), ("q", q)):
                u = ms[int(np.argmax(x))].uci()
                out[head].append(best - nw.get(u, 0.0))
                mv[head].append(u)
            # the Q head's mean |Q - Stockfish win%| over this position's legal moves
            mae.append(float(np.mean([abs(float(q[i]) - nw[m.uci()]) for i, m in enumerate(ms) if m.uci() in nw])))
    r = {h: {"regret": float(np.mean(v)), "regret_per_pos": [round(x, 5) for x in v], "moves": mv[h]}
         for h, v in out.items()}
    r["q"]["mae"] = float(np.mean(mae))
    r["q"]["mae_per_pos"] = [round(x, 5) for x in mae]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--val", default="")
    ap.add_argument("--relabel", required=True)
    # take the positions from the relabel file's own FENs (relabel.py --fens), no val set
    ap.add_argument("--fens-from-relabel", action="store_true")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--cpucts", default="1.8")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--secs", type=float, default=2.3)
    ap.add_argument("--out", required=True)
    # search configurations beyond cpuct, comma list of CPUCT/LEAF/PTEMP (e.g. 1.8/mix/1.0,2.5/q/1.4),
    # scored after --cpucts; keys are cpuct{c}_{leaf}_pt{t}, except q / 1.0, which is the plain cpuct{c} key
    ap.add_argument("--grid", default="")
    # skip the fixed-time rows: fixed nodes alone are fair to checkpoints of any speed, and much faster
    ap.add_argument("--no-fixed-time", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    model = load(a.ckpt, dev)
    rl = json.load(open(a.relabel))["positions"]
    if a.fens_from_relabel:
        import chess
        pos = [(chess.Board(r["fen"]), {}, None) for r in rl]
    else:
        pos = positions(a.val, a.n)
        assert all(r["fen"] == b.fen() for r, (b, _, _) in zip(rl, pos)), "relabel order"
    new = [r["new"] for r in rl]
    R = json.load(open(a.out)) if os.path.exists(a.out) else {}
    R.update({"tag": a.tag, "ckpt": os.path.basename(a.ckpt), "gpu": torch.cuda.get_device_name(0),
              "n": len(pos), "sims": a.sims, "secs": a.secs})
    if "raw" not in R:
        R["raw"] = raw_heads(model, dev, pos, new)
        print(a.tag, "raw: policy regret", round(R["raw"]["pol"]["regret"], 5),
              "Q regret", round(R["raw"]["q"]["regret"], 5), flush=True)
    confs = [(float(x), "q", 1.0) for x in a.cpucts.split(",") if x]
    for g in (x for x in a.grid.split(",") if x):
        c, leaf, pt = g.split("/")
        confs.append((float(c), leaf, float(pt)))
    for c, leaf, pt in confs:
        key = f"cpuct{c:g}" if (leaf == "q" and pt == 1.0) else f"cpuct{c:g}_{leaf}_pt{pt:g}"
        if key in R:                                # resumed: this configuration is done
            continue
        eng = PuctRS(model, dev, syzygy=None, cpuct=c, leaf=leaf, ptemp=pt)
        t0 = time.time(); eng.warmup()
        r = {"gpu_before": gpu_state(), "warmup_s": time.time() - t0}
        r["fixed_sims"] = bench(eng, pos, new, a.sims, 0.0)
        if not a.no_fixed_time:
            r["fixed_time"] = bench(eng, pos, new, 10 ** 7, 0.9 * a.secs)
        r["gpu_end"] = gpu_state()
        R[key] = r
        print(a.tag, key, f"regret @{a.sims} sims {r['fixed_sims']['regret']:.5f}",
              *([f"@{a.secs}s {r['fixed_time']['regret']:.5f} ({r['fixed_time']['nodes_mean']:.0f} nodes)"]
                if "fixed_time" in r else []), flush=True)
        json.dump(R, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
        del eng
        torch.cuda.empty_cache()
    json.dump(R, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()

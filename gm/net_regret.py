"""Raw-net move quality on positions from Cassini's own games.

A validation set from the training distribution (ChessBench positions) cannot show how a net does where the engine
actually plays. This scores each checkpoint's raw heads, no search, on a relabel-format file whose every legal move
carries a Stockfish 19 win label (lwlabel: the stretches of Cassini's games against Stockfish where it lost ground,
openings 101 and up, results/lw/rl_TAG.json):
  pol   regret of the policy's top move (Stockfish's best win minus the chosen move's win)
  q     regret of the Q head's best move
  exp   policy-weighted expected regret, sum over moves of prior x regret
  top1  share of positions where the policy's top move is one of Stockfish's best (ties count)
Paired by position: each checkpoint minus the mean of the controls (--ctl), bootstrap 95% CI over positions.

    python net_regret.py --rl rl_lwb.json --ckpt NAME=PATH [NAME=PATH ...] --ctl c1,c2 --out OUT.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402

M = ("pol", "q", "exp", "top1")


def positions(f):
    """positions with at least 2 labelled moves: board key, move codes (sorted uci), Stockfish wins"""
    out = []
    for p in json.load(open(f, encoding="utf-8"))["positions"]:
        new = p.get("new") or {}
        if len(new) < 2:
            continue
        ms = sorted(new)
        out.append({"board": np.frombuffer(board_key(p["fen"]), np.uint8).copy(),
                    "codes": np.array([move_code(u) for u in ms], np.int64),
                    "win": np.array([new[u] for u in ms], np.float64)})
    return out


@torch.no_grad()
def score(net, dev, pos, bs=256):
    """per-position arrays of the four metrics (M) for one net"""
    r = {k: [] for k in M}
    for s in range(0, len(pos), bs):
        P = pos[s:s + bs]
        boards = torch.from_numpy(np.stack([p["board"] for p in P])).to(dev)
        n = torch.tensor([len(p["codes"]) for p in P], device=dev)
        rows = torch.repeat_interleave(torch.arange(len(P), device=dev), n)
        codes = torch.from_numpy(np.concatenate([p["codes"] for p in P])).to(dev)
        pieces, glob, ep = decode_board(boards)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pl, ql, _ = net(pieces, glob, ep)
        idx = move_index(codes, glob[:, 14].bool()[rows])
        pm, qm = pl[rows, idx].float().cpu().numpy(), ql[rows, idx].float().cpu().numpy()
        o = 0
        for p in P:
            k = len(p["codes"]); lg, qq, w = pm[o:o + k], qm[o:o + k], p["win"]; o += k
            reg = w.max() - w
            pr = np.exp(lg - lg.max()); pr /= pr.sum()
            a = int(np.argmax(lg))
            r["pol"].append(reg[a]); r["q"].append(reg[int(np.argmax(qq))]); r["exp"].append(float((pr * reg).sum()))
            r["top1"].append(float(reg[a] <= 1e-9))
    return {k: np.array(v, np.float64) for k, v in r.items()}


def ci(d, reps=2000, seed=0):
    g = np.random.default_rng(seed)
    b = np.array([d[g.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    return [round(float(np.percentile(b, 2.5)), 5), round(float(np.percentile(b, 97.5)), 5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True, help="NAME=PATH")
    ap.add_argument("--ctl", default="", help="comma-separated control NAMEs (paired baseline = their mean)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device)
    pos = positions(a.rl)
    print(f"{len(pos)} positions with >= 2 labelled moves from {os.path.basename(a.rl)}", flush=True)
    per = {}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        net = load(path, dev)
        per[name] = score(net, dev, pos)
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{name}: " + "  ".join(f"{k} {per[name][k].mean():.4f}" for k in M) + f"  ({time.time() - t0:.0f} s)", flush=True)
    res = {"rl": os.path.basename(a.rl), "n": len(pos), "ctl": a.ctl,
           "arms": {nm: {k: round(float(v[k].mean()), 5) for k in M} for nm, v in per.items()}, "paired": {}}
    ctl = [c for c in a.ctl.split(",") if c]
    if ctl:
        assert all(c in per for c in ctl), (ctl, sorted(per))
        base = {k: np.mean([per[c][k] for c in ctl], 0) for k in M}
        for nm, v in per.items():
            res["paired"][nm] = {k: {"diff": round(float((v[k] - base[k]).mean()), 5), "ci95": ci(v[k] - base[k]),
                                     "rel": round(float((v[k] - base[k]).mean() / max(base[k].mean(), 1e-9)), 4)}
                                 for k in M}
            print(f"  {nm:12s} vs ctl: " + "  ".join(
                f"{k} {res['paired'][nm][k]['diff']:+.4f} {res['paired'][nm][k]['ci95']}" for k in M), flush=True)
    res["per_position"] = {nm: {k: [round(float(x), 5) for x in v[k]] for k in M} for nm, v in per.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"NET REGRET done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

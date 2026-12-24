"""Raw-net move quality of ensembles and of the mirrored net, on Stockfish-labelled positions.

net_regret.py scores one checkpoint's raw heads (no search). This scores combinations, paired with the control on the
same positions: an ensemble averages its members' policy log-probabilities (over the legal moves) and Q values; a member
NAME.flip is NAME on the left-right mirrored board, which is the same position when neither side can castle, so averaging
NAME with NAME.flip is a second opinion from the same net (positions with castling rights keep the unmirrored output).
Metrics as net_regret.py (pol, q, exp, top1), per --rl file.

    python net_ens.py --rl A.json [B.json] --ckpt NAME=PATH [...] --ens E=NAME,NAME [...] --ctl NAME --out OUT.json
"""
import argparse, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402
from net_regret import M, ci  # noqa: E402

FLIP = str.maketrans("abcdefgh", "hgfedcba")


def positions(f):
    """positions with >= 2 labelled moves: key and move codes of the board and of its mirror, Stockfish wins"""
    out = []
    for p in json.load(open(f, encoding="utf-8"))["positions"]:
        new = p.get("new") or {}
        if len(new) < 2:
            continue
        ms = sorted(new)
        b = chess.Board(p["fen"])
        mir = not b.castling_rights
        fb = b.transform(chess.flip_horizontal) if mir else b
        fm = [u[:4].translate(FLIP) + u[4:] for u in ms] if mir else ms   # squares only, not the promotion piece
        assert not mir or all(chess.Move.from_uci(u) in fb.legal_moves for u in fm), p["fen"]
        out.append({"board": np.frombuffer(board_key(p["fen"]), np.uint8).copy(),
                    "codes": np.array([move_code(u) for u in ms], np.int64),
                    "fboard": np.frombuffer(board_key(fb.fen()), np.uint8).copy(),
                    "fcodes": np.array([move_code(u) for u in fm], np.int64),
                    "mir": mir, "win": np.array([new[u] for u in ms], np.float64)})
    return out


@torch.no_grad()
def raw(net, dev, pos, flip, bs=256):
    """per position: (policy log-probs over the labelled moves, Q values) of one net, on the board or its mirror"""
    bk, ck = ("fboard", "fcodes") if flip else ("board", "codes")
    out = []
    for s in range(0, len(pos), bs):
        P = pos[s:s + bs]
        boards = torch.from_numpy(np.stack([p[bk] for p in P])).to(dev)
        n = torch.tensor([len(p[ck]) for p in P], device=dev)
        rows = torch.repeat_interleave(torch.arange(len(P), device=dev), n)
        codes = torch.from_numpy(np.concatenate([p[ck] for p in P])).to(dev)
        pieces, glob, ep = decode_board(boards)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pl, ql, _ = net(pieces, glob, ep)
        idx = move_index(codes, glob[:, 14].bool()[rows])
        pm, qm = pl[rows, idx].float().cpu().numpy(), ql[rows, idx].float().cpu().numpy()
        o = 0
        for p in P:
            k = len(p[ck]); lg = pm[o:o + k].astype(np.float64)
            lg = lg - lg.max(); lg = lg - np.log(np.exp(lg).sum())
            out.append((lg, qm[o:o + k].astype(np.float64))); o += k
    return out


def metrics(outs, pos):
    r = {k: [] for k in M}
    for (lg, qq), p in zip(outs, pos):
        reg = p["win"].max() - p["win"]
        pr = np.exp(lg); pr /= pr.sum()
        a = int(np.argmax(lg))
        r["pol"].append(reg[a]); r["q"].append(reg[int(np.argmax(qq))]); r["exp"].append(float((pr * reg).sum()))
        r["top1"].append(float(reg[a] <= 1e-9))
    return {k: np.array(v, np.float64) for k, v in r.items()}


def combine(members):
    """equal-weight ensemble: mean log-prob (renormalised) and mean Q, per position"""
    out = []
    for per in zip(*members):
        lg = np.mean([x[0] for x in per], 0); lg = lg - lg.max(); lg = lg - np.log(np.exp(lg).sum())
        out.append((lg, np.mean([x[1] for x in per], 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", nargs="+", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True, help="NAME=PATH")
    ap.add_argument("--ens", nargs="*", default=[], help="E=NAME,NAME[,...]; NAME.flip = NAME on the mirrored board")
    ap.add_argument("--ctl", required=True, help="the paired baseline arm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device(a.device)
    sets = {os.path.basename(f): positions(f) for f in a.rl}
    for s, pos in sets.items():
        print(f"{s}: {len(pos)} positions with >= 2 labelled moves, {sum(p['mir'] for p in pos)} without castling rights", flush=True)
    ens = dict(e.split("=", 1) for e in a.ens)
    ens = {k: v.split(",") for k, v in ens.items()}
    flips = {m[:-5] for v in ens.values() for m in v if m.endswith(".flip")}
    R = {s: {} for s in sets}
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        net = load(path, dev)
        for s, pos in sets.items():
            R[s][name] = raw(net, dev, pos, False)
            if name in flips:
                R[s][name + ".flip"] = raw(net, dev, pos, True)
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{name} scored ({time.time() - t0:.0f} s)", flush=True)
    res = {"ctl": a.ctl, "ens": ens, "sets": {}}
    for s, pos in sets.items():
        arms = {nm: metrics(o, pos) for nm, o in R[s].items()}
        for e, mem in ens.items():
            arms[e] = metrics(combine([R[s][m] for m in mem]), pos)
        base = arms[a.ctl]
        out = {"n": len(pos), "arms": {}, "paired": {}}
        print(f"\n{s} (n {len(pos)}), paired vs {a.ctl}:", flush=True)
        for nm, v in arms.items():
            out["arms"][nm] = {k: round(float(v[k].mean()), 5) for k in M}
            out["paired"][nm] = {k: {"diff": round(float((v[k] - base[k]).mean()), 5), "ci95": ci(v[k] - base[k]),
                                     "rel": round(float((v[k] - base[k]).mean() / max(base[k].mean(), 1e-9)), 4)}
                                 for k in M}
            print(f"  {nm:14s} " + "  ".join(f"{k} {v[k].mean():.4f}" for k in M) + "  |  " + "  ".join(
                f"{k} {out['paired'][nm][k]['diff']:+.4f} {out['paired'][nm][k]['ci95']}" for k in ("q", "pol", "top1")), flush=True)
        res["sets"][s] = out
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"NET ENS done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

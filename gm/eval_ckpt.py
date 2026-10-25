"""Score evaluator checkpoints on fixed position sets with comparable metrics.

Sets:
  val     N evenly spaced positions of our held-out packed val (the same N every run)
  cbtest  ChessBench's official action-value test split (test/action_value_data.bag), grouped by
          board: the split behind the ChessBench paper's action accuracy (64.2% at 9M ... 69.4% at 270M)
Metrics per checkpoint and set, for the policy head (pol) and the Q head (q):
  top1        chosen move == the label's argmax (first index on ties): what train.py logs
  top1_tie    the chosen move's label equals the best label (any best move counts)
  regret      mean (best label - label of the chosen move)
  tau         mean per-position Kendall tau of Q against the labels (ties in labels skipped)
  by_gap      top1_tie bucketed by the gap between the best and second-best label
  v_mae       |value head - best label|
A checkpoint average is given as NAME=ckpt1,ckpt2,... (float tensors averaged).

    python eval_ckpt.py --ckpt main=A.pt --ckpt cd=B.pt --avg avg3=x.pt,y.pt,z.pt \
        --val /mnt/data/val --n-val 100000 --cbtest test.bag --out e.json
"""
import argparse, json, os, struct, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from model import MambaGM, GMConfig, value_from_bins  # noqa: E402
from loader import load_packed, decode  # noqa: E402
from chessbench_map import board_key, move_code, read_bag, varint  # noqa: E402

NEG = -1e9
GAPS = ((0.0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 1.01))


def build(cfg_dict, state, dev):
    cfg = GMConfig(**{**cfg_dict, "use_triton_scan": dev.type == "cuda", "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(state)
    return m.to(dev).eval()


def load_models(specs, avgs, dev):
    out = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        out[name] = (ck["cfg"], ck["model"], ck.get("step"))
    for spec in avgs:
        name, paths = spec.split("=", 1)
        cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths.split(",")]
        st = {k: (sum(c["model"][k].float() for c in cks) / len(cks)).to(v.dtype) if v.is_floating_point() else v
              for k, v in cks[0]["model"].items()}
        out[name] = (cks[0]["cfg"], st, [c.get("step") for c in cks])
    return out


def cb_test(path):
    """ChessBench test bag -> packed-format arrays (boards, offsets, moves, win u16)."""
    data, ends = read_bag(path)
    groups, prev = {}, 0
    for k in range(len(ends)):
        i = prev
        L, i = varint(data, i); fen = data[i:i + L].decode(); i += L
        L, i = varint(data, i); mv = data[i:i + L].decode(); i += L
        w = struct.unpack_from(">d", data, i)[0]
        prev = int(ends[k])
        groups.setdefault(board_key(fen), []).append((move_code(mv), int(round(w * 65535))))
    boards = np.frombuffer(b"".join(groups), np.uint8).reshape(-1, 35)
    cnt = np.array([len(v) for v in groups.values()])
    offsets = np.r_[0, np.cumsum(cnt)]
    moves = np.array([m for v in groups.values() for m, _ in v], np.uint16)
    win = np.array([w for v in groups.values() for _, w in v], np.uint16)
    return boards, offsets, moves, win, len(ends)


def batches(arrs, idx, bs, dev):
    boards, offsets, moves, win = arrs
    for s in range(0, len(idx), bs):
        sel = idx[s:s + bs]
        lo, hi = offsets[sel], offsets[sel + 1]
        cnt = hi - lo
        flat = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])
        row = np.repeat(np.arange(len(sel)), cnt)
        yield decode(torch.from_numpy(np.ascontiguousarray(boards[sel])).to(dev),
                     torch.from_numpy(row).to(dev), torch.from_numpy(moves[flat].astype(np.int64)).to(dev),
                     torch.from_numpy(win[flat].astype(np.int32)).to(dev))


def kendall(q, win, legal):
    """Mean per-position Kendall tau between q and win over legal moves (label ties skipped)."""
    L = int(legal.sum(1).max())
    order = legal.float().argsort(1, descending=True)[:, :L]
    qa, wa, ma = q.gather(1, order), win.gather(1, order), legal.gather(1, order)
    dq = torch.sign(qa.unsqueeze(2) - qa.unsqueeze(1))
    dw = torch.sign(wa.unsqueeze(2) - wa.unsqueeze(1))
    pm = (ma.unsqueeze(2) & ma.unsqueeze(1)) & (dw != 0)
    s = (dq * dw * pm).sum((1, 2))
    n = pm.sum((1, 2)).clamp_min(1)
    ok = pm.sum((1, 2)) > 0
    return (s / n)[ok]


@torch.no_grad()
def score(model, arrs, idx, dev, bs=512):
    acc = {k: [] for k in ("pol_top1", "q_top1", "pol_tie", "q_tie", "pol_reg", "q_reg", "tau", "v_err", "gap")}
    for pieces, glob, ep, win, legal in batches(arrs, idx, bs, dev):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pl, ql, vl = model(pieces, glob, ep)
        pl, ql = pl.float().masked_fill(~legal, NEG), ql.float().masked_fill(~legal, NEG)
        w = win.masked_fill(~legal, -1.0)
        best, wa = w.max(1)
        second = w.topk(2, 1).values[:, 1].clamp_min(0)
        r = torch.arange(len(best), device=dev)
        for h, lg in (("pol", pl), ("q", ql)):
            c = lg.argmax(1)
            acc[f"{h}_top1"].append((c == wa).float())
            acc[f"{h}_tie"].append((win[r, c] >= best - 1e-9).float())
            acc[f"{h}_reg"].append(best - win[r, c])
        acc["tau"].append(kendall(ql, win, legal))
        acc["v_err"].append((value_from_bins(vl) - best).abs())
        acc["gap"].append(torch.where(legal.sum(1) > 1, best - second, torch.ones_like(best)))
    A = {k: torch.cat(v).cpu().numpy() for k, v in acc.items()}
    out = {"n": int(len(A["pol_top1"]))}
    for h in ("pol", "q"):
        out[h] = {"top1": float(A[f"{h}_top1"].mean()), "top1_tie": float(A[f"{h}_tie"].mean()),
                  "regret": float(A[f"{h}_reg"].mean()),
                  "by_gap": {f"{lo:g}-{hi:g}": {"share": float(((A["gap"] >= lo) & (A["gap"] < hi)).mean()),
                                                "top1_tie": float(A[f"{h}_tie"][(A["gap"] >= lo) & (A["gap"] < hi)].mean())
                                                if ((A["gap"] >= lo) & (A["gap"] < hi)).any() else None}
                             for lo, hi in GAPS}}
    out["q"]["tau"] = float(A["tau"].mean())
    out["v_mae"] = float(A["v_err"].mean())
    se = float(np.sqrt(out["pol"]["top1"] * (1 - out["pol"]["top1"]) / max(out["n"], 1)))
    out["top1_se"] = se
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=path")
    ap.add_argument("--avg", action="append", default=[], help="NAME=path1,path2,...")
    ap.add_argument("--val", default="")
    ap.add_argument("--n-val", type=int, default=100000)
    ap.add_argument("--cbtest", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="evalckpt.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    sets = {}
    if a.val:
        arrs = load_packed(a.val)
        P = len(arrs[1]) - 1
        sets["val"] = (arrs, np.linspace(0, P - 1, min(a.n_val, P)).astype(np.int64))
    if a.cbtest:
        b, o, m, w, nrec = cb_test(a.cbtest)
        sets["cbtest"] = ((b, o, m, w), np.arange(len(b)))
        print(f"cbtest: {nrec:,} records -> {len(b):,} positions", flush=True)
    R = {"sets": {k: len(v[1]) for k, v in sets.items()}, "models": {}}
    for name, (cfg, st, step) in load_models(a.ckpt, a.avg, dev).items():
        model = build(cfg, st, dev)
        R["models"][name] = {"step": step}
        for sname, (arrs, idx) in sets.items():
            r = score(model, arrs, idx, dev)
            R["models"][name][sname] = r
            print(f"{name:10s} {sname:7s} pol top1 {r['pol']['top1']:.4f} (tie {r['pol']['top1_tie']:.4f}) "
                  f"q top1 {r['q']['top1']:.4f} (tie {r['q']['top1_tie']:.4f}) tau {r['q']['tau']:.3f} "
                  f"regret {r['pol']['regret']:.4f}/{r['q']['regret']:.4f} +-{r['top1_se']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

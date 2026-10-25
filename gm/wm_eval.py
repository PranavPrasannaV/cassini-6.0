"""Score several world models on the same validation lines, in the same batches, so their
fidelity can be compared head to head (paired by batch) instead of across different random
validation samples.

    python wm_eval.py --teacher T.pt --lines /mnt/wm/TAG_val --wm A.pt B.pt ... --out eval.json

For every metric of wm_train.losses (value MAE / sign agreement / policy and Q top-1 agreement
with the teacher, by distance from the anchor) it reports each model's mean over all lines, and
for every model against the first one the paired difference with its standard error (from the
per-batch differences).

--eval-baseline adds the evaluator itself as a model named "evaluator": its own policy / Q / value at
every line position, scored with the same metrics. On lines labelled by a search (data/t1_lines.py:
BT4 targets) this shows whether the world model's rollout state or the evaluator reading each true
board sits closer to the search. Every WM also gets a paired diff against the evaluator
("vs_evaluator").
"""
import argparse, json, os, sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wm_train import LineLoader, prepare, losses, load_teacher, line_metrics  # noqa: E402
from model import VALUE_BINS, value_from_bins  # noqa: E402
from loader import decode_board  # noqa: E402
from mars_wm import load_wm  # noqa: E402


def batches(d, B):
    """All lines in order, B per batch (the last partial batch dropped), via LineLoader._gather."""
    L = LineLoader.__new__(LineLoader)
    L.a = {k: np.load(os.path.join(d, f"all.{k}.npy"), mmap_mode="r")
           for k in ("keys", "moves", "length", "flags", "vbins", "nleg", "lcode", "lq", "lp")
           + (("lqm",) if os.path.exists(os.path.join(d, "all.lqm.npy")) else ())}
    L.loff = np.load(os.path.join(d, "all.loff.npy"))
    L.T = L.a["keys"].shape[1]
    n = len(L.a["length"])
    for s in range(0, n - B + 1, B):
        yield L._gather(np.arange(s, s + B))


@torch.no_grad()
def evaluator_metrics(teacher, P, chunk=1024):
    """The evaluator on every position of the batch (true boards), scored like a world model."""
    N = P["keys"].shape[0]
    pol, q, vl = [], [], []
    for s in range(0, N, chunk):
        pc, gl, ep = decode_board(P["keys"][s:s + chunk])
        with torch.autocast(P["t"].device.type, dtype=torch.bfloat16, enabled=P["t"].is_cuda):
            a, b, c = teacher(pc, gl, ep)
        pol.append(a.float()); q.append(b.float()); vl.append(c.float())
    pol, q, vl = torch.cat(pol), torch.cat(q), torch.cat(vl)
    centers = (torch.arange(VALUE_BINS, device=vl.device) + 0.5) / VALUE_BINS
    return line_metrics(pol, q, value_from_bins(vl), (P["vt"] * centers).sum(-1), P)


def paired(per, a, b, keys):
    out = {}
    for x in keys:
        d = np.array([r[x] for r in per[a]]) - np.array([r[x] for r in per[b]])
        out[x] = {"diff": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d)))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--lines", required=True)
    ap.add_argument("--wm", nargs="+", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default="wm_eval.json")
    ap.add_argument("--eval-baseline", action="store_true")
    ap.add_argument("--think", default="", help="think counts to read think models at (e.g. 0,2,4); "
                    "each becomes its own entry NAME@kK")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher, _, tname = load_teacher(a.teacher, dev)
    names = a.names or [os.path.basename(p) for p in a.wm]
    hp = SimpleNamespace(w_q=1.0, w_v=1.5, w_cons=0.5, w_drift=0.2, n_cons=0)
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    per = {nm: [] for nm in names + (["evaluator"] if a.eval_baseline else [])}   # per-batch metric dicts
    models = [load_wm(p, dev) for p in a.wm]
    ents = []                                      # (name, model, think count)
    for nm, m in zip(names, models):
        if a.think and m.cfg.think:
            ents += [(f"{nm}@k{K}", m, K) for K in (int(x) for x in a.think.split(",")) if K <= m.cfg.think]
        else:
            ents.append((nm, m, 0))
    names = [e[0] for e in ents]
    per = {nm: [] for nm in names + (["evaluator"] if a.eval_baseline else [])}
    with torch.no_grad():
        for k, raw in enumerate(batches(a.lines, a.batch)):
            P = prepare(raw, dev)
            for nm, m, K in ents:
                _, met = losses(m, teacher, P, hp, gen, think=K)
                per[nm].append({x: float(v) for x, v in met.items()})
            if a.eval_baseline:
                per["evaluator"].append({x: float(v) for x, v in evaluator_metrics(teacher, P).items()})
            if k % 20 == 0:
                print(f"batch {k}", flush=True)
    keys = sorted(per[names[0]][0])
    R = {"teacher": tname, "lines": a.lines, "batches": len(per[names[0]]), "models": {}, "vs_first": {}}
    for nm in per:
        ks = [x for x in keys if all(x in b for b in per[nm])]
        R["models"][nm] = {x: float(np.mean([b[x] for b in per[nm]])) for x in ks}
    for nm in names[1:]:
        R["vs_first"][nm] = paired(per, nm, names[0], keys)
    if a.eval_baseline:
        ek = [x for x in keys if all(x in b for b in per["evaluator"])]
        R["vs_evaluator"] = {nm: paired(per, nm, "evaluator", ek) for nm in names}
    json.dump(R, open(a.out, "w"), indent=1)
    show = [x for x in keys if x.startswith(("v_mae@", "v_sign@", "p_top1@", "q_top1@"))]
    for x in show:
        row = "  ".join(f"{nm} {R['models'][nm][x]:.4f}" for nm in names)
        diffs = "  ".join(f"{nm}-{names[0]} {R['vs_first'][nm][x]['diff']:+.4f}+/-{R['vs_first'][nm][x]['se']:.4f}"
                          for nm in names[1:])
        print(f"{x:12s} {row}   | {diffs}")
    if a.eval_baseline:
        print("evaluator on the true boards, and each WM minus it:")
        for x in show:
            if x not in R["models"]["evaluator"]:
                continue
            d = "  ".join(f"{nm} {R['vs_evaluator'][nm][x]['diff']:+.4f}+/-{R['vs_evaluator'][nm][x]['se']:.4f}"
                          for nm in names)
            print(f"{x:12s} evaluator {R['models']['evaluator'][x]:.4f}   | {d}")


if __name__ == "__main__":
    main()

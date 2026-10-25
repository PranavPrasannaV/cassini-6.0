"""How wrong are the world-model values MARS-T leans on hardest?

For each held-out position, run MARS-T (Rust tree), take its k most-visited world-model nodes
(anchors excluded: MambaGM already scored those) and re-score each with MambaGM. A node's value
is 2 * max Q - 1 for the side to move, the same quantity in both networks. Reports, for the
heavy nodes and for a uniform sample of all world-model nodes:
  mae        mean |world model - evaluator|
  big        share with |difference| > 0.2
  flip       share where the two disagree on who is better (both |v| > 0.1, opposite signs)
If heavy nodes are rarely wrong, re-checking them with the evaluator cannot help much.

    python wm_ceiling.py --ckpt T.pt --wm WM.pt --val /mnt/data/val --n 200 --sims 2048 --out c.json
"""
import argparse, json, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load, evaluate  # noqa: E402
from mars_wm import load_wm  # noqa: E402
from mars_tree import MarsTreeRS  # noqa: E402
from search_diag import positions  # noqa: E402
from validate_grouped import fen_of  # noqa: E402


def eval_values(teacher, keys, dev):
    boards = [chess.Board(fen_of(bytes(k))) for k in keys]
    out = evaluate(teacher, boards, dev)
    return np.array([2.0 * float(q.max()) - 1.0 for _, _, q, _ in out])


def stats(dv, vw, ve, w=None):
    w = np.ones_like(dv) if w is None else w
    flip = (np.abs(vw) > 0.1) & (np.abs(ve) > 0.1) & (np.sign(vw) != np.sign(ve))
    avg = lambda x: float(np.sum(x * w) / max(np.sum(w), 1e-9))
    return {"n": int(len(dv)), "mae": avg(np.abs(dv)), "big": avg(np.abs(dv) > 0.2),
            "flip": avg(flip.astype(float)), "bias": avg(dv)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sims", type=int, default=2048)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="ceiling.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    teacher = load(a.ckpt, dev)
    eng = MarsTreeRS(teacher, load_wm(a.wm, dev), dev, syzygy=None, pool=a.sims + 512)
    rng = np.random.default_rng(0)
    H = {"dv": [], "vw": [], "ve": [], "vis": [], "dep": []}
    U = {"dv": [], "vw": [], "ve": []}
    cover = []
    for b, _, _ in positions(a.val, a.n):
        mv, info = eng.search(b.copy(), sims=a.sims)
        t = getattr(eng, "last_tree", None)
        if t is None or info.get("single") or info.get("mate1") or info.get("tablebase"):
            continue
        keys, vals, vis, anc, dep = t.heavy_nodes(10 ** 9)
        keys = np.frombuffer(keys, np.uint8).reshape(-1, 35)
        vals, vis, anc, dep = np.array(vals), np.array(vis), np.array(anc), np.array(dep)
        wm = ~anc
        if wm.sum() == 0:
            continue
        kw, vw, nw, dw = keys[wm], vals[wm], vis[wm], dep[wm]        # sorted by visits, desc
        top = slice(0, min(a.k, len(vw)))
        ve = eval_values(teacher, kw[top], dev)
        H["dv"] += list(vw[top] - ve); H["vw"] += list(vw[top]); H["ve"] += list(ve)
        H["vis"] += list(nw[top]); H["dep"] += list(dw[top])
        cover.append(1)
        s = rng.choice(len(vw), size=min(a.k, len(vw)), replace=False)
        ue = eval_values(teacher, kw[s], dev)
        U["dv"] += list(vw[s] - ue); U["vw"] += list(vw[s]); U["ve"] += list(ue)
    H = {k: np.array(v) for k, v in H.items()}; U = {k: np.array(v) for k, v in U.items()}
    R = {"positions": len(cover), "sims": a.sims, "k": a.k,
         "heavy": stats(H["dv"], H["vw"], H["ve"]),
         "heavy_visit_weighted": stats(H["dv"], H["vw"], H["ve"], H["vis"]),
         "uniform": stats(U["dv"], U["vw"], U["ve"]),
         "heavy_by_depth": {}}
    for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 99)):
        m = (H["dep"] >= lo) & (H["dep"] <= hi)
        if m.any():
            R["heavy_by_depth"][f"{lo}-{hi}"] = stats(H["dv"][m], H["vw"][m], H["ve"][m])
    print(json.dumps(R, indent=1))
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Move quality vs time for every engine, scored against Stockfish's own labels.

Held-out ChessBench positions (packed val) carry Stockfish's win probability for every legal
move. For each engine and budget this measures, over the same positions:
  regret   mean (best win prob - win prob of the chosen move): the win probability given up
  top1     how often the chosen move is Stockfish's best
  s/move   mean wall time per move
Engines: the raw network (Q-head and policy-head argmax), MARS-3a, MARS-3b (world model), PUCT
and MARS-T (world model inside a PUCT tree) at several budgets. A search that helps lowers regret
below the raw network's; the curves show how fast each one buys move quality with time, without
the noise of game results.

    python search_diag.py --ckpt TEACHER.pt --wm WM.pt --val /mnt/data/val --n 400 --out diag.json
"""
import argparse, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load, evaluate  # noqa: E402
from mars_gm import MarsGM  # noqa: E402
from mars_wm import MarsWM, load_wm  # noqa: E402
from puct_gm import PuctGM  # noqa: E402
from mars_tree import MarsTree, MarsTreeRS, gmcore  # noqa: E402
from loader import load_packed  # noqa: E402
from chessbench_map import move_code  # noqa: E402
from validate_grouped import fen_of  # noqa: E402


def positions(prefix, n, seed=0):
    boards, offsets, moves, wins = load_packed(prefix)
    rng = np.random.default_rng(seed)
    out = []
    for i in rng.choice(len(boards), size=4 * n, replace=False):
        b = chess.Board(fen_of(bytes(boards[i])))
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        w = {int(c): wins[k] / 65535.0 for k, c in zip(range(lo, hi), moves[lo:hi])}
        if b.is_game_over() or len(w) < 2:
            continue
        best = max(w.values())
        # skip positions where every move is equally good: nothing to choose
        if best - min(w.values()) < 0.02:
            continue
        out.append((b, w, best))
        if len(out) == n:
            break
    return out


def score(name, pick, pos):
    reg, top, ts, mv = [], [], [], []
    for b, w, best in pos:
        t0 = time.perf_counter()
        m = pick(b.copy())
        ts.append(time.perf_counter() - t0)
        v = w.get(move_code(m.uci()), 0.0)
        reg.append(best - v); top.append(v >= best - 1e-9); mv.append(m.uci())
    # the moves themselves are kept so a stronger labelling can re-score them (rescore.py)
    r = {"regret": float(np.mean(reg)), "top1": float(np.mean(top)), "s_per_move": float(np.mean(ts[1:])),
         "moves": mv}
    print(f"{name:28s} regret {r['regret']:.4f}  top1 {r['top1']:.3f}  {r['s_per_move']:.3f} s/move", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="diag.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true", help="tiny budgets (smoke test)")
    ap.add_argument("--engines", default="net,3a,3b,puct,tree", help="subset to run")
    ap.add_argument("--anchor-depths", default="1", help="MARS-T: comma list of evaluator-scored depths")
    ap.add_argument("--leaves", default="q", help="MARS-T: comma list of leaf-value rules (q, v, mix)")
    ap.add_argument("--sims", default="", help="MARS-T: comma list of node budgets (default 512..24000)")
    ap.add_argument("--eager", action="store_true", help="MARS-T: eager expansions (default: CUDA-graphed, identical results)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    teacher = load(a.ckpt, dev)
    wm = load_wm(a.wm, dev)
    pos = positions(a.val, a.n)
    print(f"{len(pos)} positions", flush=True)
    R = {"n": len(pos)}

    def raw(head):
        def pick(b):
            ms, pol, q, _ = evaluate(teacher, [b], dev)[0]
            return ms[int((q if head == "q" else pol).argmax())]
        return pick
    E = set(a.engines.split(","))
    q = a.quick
    # MARS-T: the world model inside a PUCT tree, at PUCT's node budgets (equal nodes) and more
    TreeCls = MarsTreeRS if (gmcore is not None and hasattr(gmcore, "Tree")) else MarsTree
    R["tree_impl"] = TreeCls.__name__
    kw = {"graphs": not a.eager} if TreeCls is MarsTreeRS else {}
    budgets = (16,) if q else tuple(int(x) for x in a.sims.split(",")) if a.sims else (512, 2048, 6000, 24000)
    # one state slot per node: size the pool to the largest budget. Built first, so a pool too big
    # for the GPU fails at once, not after the other engines
    tree = TreeCls(teacher, wm, dev, syzygy=None, pool=max(budgets) + 2048, **kw) if "tree" in E else None
    R["tree_graphs"] = not a.eager

    def save():
        json.dump(R, open(a.out, "w"), indent=1)
    if "net" in E:
        R["net_q"] = score("network Q argmax", raw("q"), pos)
        R["net_policy"] = score("network policy argmax", raw("p"), pos)
        save()
    for sims, depth in (() if "3a" not in E else ((8, 3),) if q else ((64, 6), (192, 6), (512, 8))):
        eng = MarsGM(teacher, dev, sims=sims, depth=depth, syzygy=None)
        R[f"mars3a_n{sims}d{depth}"] = score(f"MARS-3a n{sims} d{depth}", lambda b, e=eng: e.search(b)[0], pos)
        save()
    for sims, depth in (() if "3b" not in E else ((16, 4),) if q else ((192, 8), (768, 8), (2048, 12), (4096, 12))):
        eng = MarsWM(teacher, wm, dev, sims=sims, depth=depth, syzygy=None)
        R[f"mars3b_n{sims}d{depth}"] = score(f"MARS-3b n{sims} d{depth}", lambda b, e=eng: e.search(b)[0], pos)
        save()
    puct = PuctGM(teacher, dev, syzygy=None)
    for sims in (() if "puct" not in E else (16,) if q else (128, 512, 2048, 6000)):
        R[f"puct_n{sims}"] = score(f"PUCT n{sims}", lambda b, s=sims: puct.search(b, sims=s)[0], pos)
        save()
    for ad in [int(x) for x in a.anchor_depths.split(",")]:
        for leaf in a.leaves.split(","):
            if tree is not None:
                tree.anchor_depth = ad
                tree.leaf = leaf
            tag = ("" if ad == 1 else f"_a{ad}") + ("" if leaf == "q" else f"_leaf{leaf}")
            for sims in (() if "tree" not in E else budgets):
                R[f"marsT{tag}_n{sims}"] = score(f"MARS-T ({TreeCls.__name__}) a{ad} {leaf} n{sims}",
                                                 lambda b, s=sims: tree.search(b, sims=s)[0], pos)
                save()
    save()


if __name__ == "__main__":
    main()

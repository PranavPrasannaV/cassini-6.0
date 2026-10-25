"""MARS-T GPU-side speed-up check: the CUDA-graphed world-model expansion (mars_tree.TreeStep)
against the eager path it replaces, on the same trees and positions.

  1. step   one tree batch through both paths on identical inputs: max |diff| of priors, Q,
            values and of the new recurrent states written to the pool
  2. agree  whole searches, eager vs graphed: best-move agreement and root visit distance
  3. speed  nodes/s and the per-batch time split (tree select / GPU / tree expand)
  4. regret move quality against Stockfish labels at MARS-T's diag budgets (search_diag.py),
            graphed, batch 64 (the eager run's setting) and, for information only, larger batches

    python tree_bench.py --selftest                                      # CPU, random weights
    python tree_bench.py --ckpt T.pt --wm WM.pt --val /mnt/data/val --out tb.json
"""
import argparse, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from mars_tree import MarsTreeRS, unpack  # noqa: E402


def step_check(eng, board, sims=1500):
    """Both expansion paths on one identical batch of tree leaves."""
    eng.graphs = True
    _, info = eng.search(board.copy(), sims=sims)
    if info.get("mate1") or info.get("single") or info.get("tablebase"):
        # search returned before building a tree: last_tree is the previous position's, and its
        # parent slots point into a pool that search just reset
        return None
    tree = eng.last_tree
    ids, anc, psl, ply, keys, pkeys, chk, codes, counts = unpack(
        tree.select(eng.batch, eng.cpuct, eng.vloss, eng.anchor_depth))
    li = np.nonzero(~anc)[0]
    if len(li) == 0:
        return None
    ent = np.isin(np.repeat(np.arange(len(ids)), counts), li)
    args = (keys[li], pkeys[li], psl[li], ply[li], codes[ent], counts[li], chk[li])
    n0, k = eng.pool.n, len(li)
    # both paths write slots n0..n0+k-1; a parent there would be overwritten between the two runs
    assert psl[li].max() < n0, "parent slot inside the slots being written"
    out, st = [], []
    for fn in (eng._step_rs, eng._step_graph):
        eng.pool.n = n0
        out.append(fn(*args))
        st.append([t[n0:n0 + k].clone() for layer in eng.pool.layers for t in layer])
    (pa, qa, va, sa), (pb, qb, vb, sb) = out
    assert (sa == sb).all(), "slot numbers differ"
    return {"leaves": k, "prior": float(np.abs(pa - pb).max()), "q": float(np.abs(qa - qb).max()),
            "value": float(np.abs(va - vb).max()),
            "state": max(float((x - y).abs().max()) for x, y in zip(*st)),
            "state_rel": max(float((x - y).abs().max() / (x.abs().max() + 1e-12)) for x, y in zip(*st))}


def root(eng):
    codes, n, w = eng.last_tree.root_stats()
    return np.asarray(codes), np.asarray(n, np.float64)


def agree(eng, boards, sims):
    same, l1 = [], []
    for b in boards:
        res = []
        for g in (False, True):
            eng.graphs = g
            mv, info = eng.search(b.copy(), sims=sims)
            if "nodes" not in info:
                break
            res.append((mv, *root(eng)))
        if len(res) < 2:
            continue
        (m0, c0, n0), (m1, c1, n1) = res
        assert (c0 == c1).all()
        same.append(m0 == m1)
        l1.append(float(np.abs(n0 / n0.sum() - n1 / n1.sum()).sum()))
    return {"positions": len(same), "same_move": float(np.mean(same)), "visit_l1_mean": float(np.mean(l1)),
            "visit_l1_max": float(np.max(l1)), "identical": float(np.mean([x == 0 for x in l1]))}


def speed(eng, boards, sims, graphs, batch):
    eng.graphs, eng.batch = graphs, batch
    eng.search(boards[0].copy(), sims=sims)                     # warm-up (graph capture)
    for k in eng.prof:
        eng.prof[k] = 0.0
    ts, nodes = [], 0
    for b in boards:
        t0 = time.perf_counter()
        _, info = eng.search(b.copy(), sims=sims)
        ts.append(time.perf_counter() - t0)
        nodes += info.get("nodes", 0)
    P = dict(eng.prof)
    nb = max(P["batches"], 1)
    return {"graphs": graphs, "batch": batch, "sims": sims, "s_per_move": float(np.mean(ts)),
            "nodes_per_s": nodes / sum(ts),
            "ms_per_batch": {k: 1e3 * P[k] / nb for k in ("select", "gpu", "expand")},
            "leaves_per_batch": P["leaves"] / nb}


def selftest():
    """CPU, small random models: the graphed path's code (run eagerly) must give the eager
    path's numbers and identical searches."""
    from model import MambaGM, GMConfig
    from world_model import WorldModel, WMConfig
    from loader import decode_board
    from mars_tree import decode_board_graph
    torch.manual_seed(0)
    dev = torch.device("cpu")
    # the graph-safe board decoder must equal loader.decode_board exactly (all fields, all ep files)
    kb = torch.randint(0, 256, (4096, 35), dtype=torch.uint8)
    kb[:, 33] = torch.randint(0, 9, (4096,), dtype=torch.uint8)
    kb[:, 34] = torch.randint(0, 101, (4096,), dtype=torch.uint8)
    for x, y in zip(decode_board(kb), decode_board_graph(kb)):
        assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y), (x.dtype, y.dtype)
    print("decode_board_graph == loader.decode_board on 4096 random keys")
    teacher = MambaGM(GMConfig(d_model=64, n_layer=2, d_state=8, mimo_p=1, d_head=16)).eval()
    wm = WorldModel(WMConfig(d_model=64, n_layer=2, d_state=12, n_track=3, d_teacher=64, d_sq=32,
                             d_head=16)).eval()
    for m in (teacher, wm):
        for p in m.parameters():                 # zero-init heads would make every move tie
            p.data.add_(torch.randn_like(p) * 0.05)
    eng = MarsTreeRS(teacher, wm, dev, syzygy=None, pool=3000, batch=64)
    fens = [chess.STARTING_FEN,
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "8/2k5/3p4/p2P1p2/P2P1P2/8/3K4/8 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"]
    boards = [chess.Board(f) for f in fens]
    sc = [step_check(eng, b, sims=600) for b in boards]
    print("step check:", json.dumps(sc))
    ag = agree(eng, boards, sims=1200)
    print("agreement:", json.dumps(ag))
    assert max(max(r["prior"], r["q"], r["value"], r["state"]) for r in sc if r) < 1e-5
    assert ag["identical"] == 1.0, ag
    print("selftest ok: graphed-path code = eager path (CPU)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--wm")
    ap.add_argument("--val")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="treebench.json")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    from uci_gm import load
    from mars_wm import load_wm
    from search_diag import positions, score
    dev = torch.device(a.device)
    eng = MarsTreeRS(load(a.ckpt, dev), load_wm(a.wm, dev), dev, syzygy=None, pool=26000, batch=64)
    pos = positions(a.val, a.n)
    boards = [b for b, _, _ in pos]
    R = {"n": len(pos)}

    def save():
        json.dump(R, open(a.out, "w"), indent=1)
    R["step"] = [r for r in (step_check(eng, b) for b in boards[:20]) if r]
    R["step_max"] = {k: max(r[k] for r in R["step"]) for k in ("prior", "q", "value", "state", "state_rel")}
    print("step check max:", R["step_max"], flush=True); save()
    R["agree_n2048"] = agree(eng, boards[:100], 2048)
    print("agreement n2048:", R["agree_n2048"], flush=True); save()
    R["speed"] = [speed(eng, boards[:30], 6000, g, 64) for g in (False, True)]
    R["speed"] += [speed(eng, boards[:30], 6000, True, bt) for bt in (128, 256, 512)]
    for r in R["speed"]:
        print("speed:", r, flush=True)
    save()
    # move quality, graphed, at batch 64 and 256
    for bt, budgets in ((64, (512, 2048, 6000, 24000)), (256, (6000, 24000))):
        eng.graphs, eng.batch = True, bt
        for sims in budgets:
            R[f"marsT_g_b{bt}_n{sims}"] = score(f"MARS-T graphed b{bt} n{sims}",
                                                lambda b, s=sims: eng.search(b, sims=s)[0], pos)
            save()


if __name__ == "__main__":
    main()

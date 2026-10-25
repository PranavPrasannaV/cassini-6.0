"""Baselines for the MARS-T comparison, checked and scored on one GPU node so every time per move
in the output is measured on the same hardware:

  1. evaluator  graphed evaluator (eval_graph.py) vs the eager anchor path MARS-T uses
                (MarsTreeRS._anchor_rs), same positions: max |diff| of priors, Q, values
  2. agree      whole PUCT-RS searches, graphed vs eager: same move? visit-distribution distance
  3. puct_rs    PUCT on the Rust tree, graphed evaluator, batch 64: regret and time per move
  4. ab         alpha-beta (ab_gm.py): regret, time per move, depth reached
  5. reference  the old PuctGM and (with --wm) MARS-T, re-timed on this node

    python fair_bench.py --selftest                                     # CPU, random weights
    python fair_bench.py --ckpt T.pt [--wm WM.pt] --val /mnt/data/val --out fb.json
"""
import argparse, json, os, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from puct_rs import PuctRS  # noqa: E402
from ab_gm import ABGM  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402


def inputs(boards):
    keys = np.frombuffer(b"".join(board_key(b.fen()) for b in boards), np.uint8).reshape(-1, 35)
    legal = [list(b.legal_moves) for b in boards]
    counts = np.array([len(l) for l in legal])
    codes = np.array([move_code(m.uci()) for l in legal for m in l], np.int64)
    chk = np.array([b.is_check() for b in boards], np.uint8)
    return keys, codes, counts, chk


def eval_check(model, device, boards):
    """Graphed evaluator vs the eager anchor path, on the boards and on all their children
    (batches of many sizes, so several graph buckets are exercised)."""
    ref = PuctRS(model, device, graphs=False)
    g = PuctRS(model, device, graphs=True)
    sets = [boards[:1], boards[:5], boards]
    kids = []
    for b in boards:
        for m in b.legal_moves:
            c = b.copy(stack=False); c.push(m)
            if any(c.legal_moves):
                kids.append(c)
    sets.append(kids[:300])
    out = {"prior": 0.0, "q": 0.0, "value": 0.0, "positions": 0}
    for s in sets:
        keys, codes, counts, chk = inputs(s)
        a = ref._anchor_rs(keys, codes, counts, chk)
        b = g._anchor_rs(keys, codes, counts, chk)
        for k, x, y in zip(("prior", "q", "value"), a[:3], b[:3]):
            out[k] = max(out[k], float(np.abs(np.asarray(x) - np.asarray(y)).max()))
        out["positions"] += len(s)
    return out


def agree(model, device, boards, sims):
    res = {False: [], True: []}
    for gr in (False, True):
        eng = PuctRS(model, device, graphs=gr)
        for b in boards:
            mv, info = eng.search(b.copy(), sims=sims)
            if "nodes" not in info:
                res[gr].append(None)
                continue
            codes, n, _ = eng.last_tree.root_stats()
            res[gr].append((mv, np.asarray(codes), np.asarray(n, np.float64)))
    same, l1 = [], []
    for x, y in zip(res[False], res[True]):
        if x is None or y is None:
            continue
        assert (x[1] == y[1]).all()
        same.append(x[0] == y[0])
        l1.append(float(np.abs(x[2] / x[2].sum() - y[2] / y[2].sum()).sum()))
    return {"positions": len(same), "same_move": float(np.mean(same)), "visit_l1_mean": float(np.mean(l1)),
            "visit_l1_max": float(np.max(l1)), "identical": float(np.mean([v == 0 for v in l1]))}


def selftest():
    """CPU, small random model: eager and 'graphed' code agree, both searches run and return
    legal moves, alpha-beta finds mate in two and respects its budget."""
    from model import MambaGM, GMConfig
    torch.manual_seed(0)
    dev = torch.device("cpu")
    model = MambaGM(GMConfig(d_model=64, n_layer=2, d_state=8, mimo_p=1, d_head=16)).eval()
    for p in model.parameters():
        p.data.add_(torch.randn_like(p) * 0.05)
    fens = [chess.STARTING_FEN,
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "8/2k5/3p4/p2P1p2/P2P1P2/8/3K4/8 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"]
    boards = [chess.Board(f) for f in fens]
    ec = eval_check(model, dev, boards)
    print("evaluator check:", ec)
    assert max(ec["prior"], ec["q"], ec["value"]) < 1e-5, ec
    ag = agree(model, dev, boards, 600)
    print("agreement:", ag)
    assert ag["identical"] == 1.0, ag
    ab = ABGM(model, dev)
    for b in boards:
        for budget in (1, 50, 400):
            mv, info = ab.search(b.copy(), sims=budget)
            assert mv in b.legal_moves, (b.fen(), mv)
            assert info.get("evals", 0) <= budget + 300, info      # one sibling batch may overrun
        print(b.fen(), "->", mv, info)
    # mate in two with no mate in one, so the root shortcut cannot find it: needs depth 4
    m2 = chess.Board("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1")

    def mates_in_one(b):
        return [m for m in b.legal_moves if (b.push(m) or b.is_checkmate(), b.pop())[0]]

    def mates_in_two(b):
        out = []
        for m in b.legal_moves:
            b.push(m)
            if not b.is_game_over() and all((b.push(r) or mates_in_one(b), b.pop())[0] for r in b.legal_moves):
                out.append(m)
            b.pop()
        return out
    assert not mates_in_one(m2)
    want = mates_in_two(m2)
    mv, info = ab.search(m2.copy(), sims=5000)
    print("mate in two:", mv, info, "mating first moves", [m.uci() for m in want])
    assert mv in want and info["value"] > 0.99, (mv, info)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--wm")
    ap.add_argument("--val")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="fairbench.json")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    from uci_gm import load
    from search_diag import positions, score
    dev = torch.device(a.device)
    model = load(a.ckpt, dev)
    pos = positions(a.val, a.n)
    boards = [b for b, _, _ in pos]
    R = {"n": len(pos)}
    # resume: entries already in a pre-empted run's partial output are kept and skipped; the GPU is
    # recorded per entry because timings can then come from different nodes
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if old.get("n") == len(pos):
            R.update(old)
            print("resuming, have:", [k for k in old if k not in ("n", "gpu")], flush=True)
    gpu = R["gpu"] = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"

    def save():
        json.dump(R, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)

    def run(key, name, pick):
        if key in R:
            return
        R[key] = score(name, pick, pos)
        R[key]["gpu"] = gpu
        save()
    if "evaluator" not in R:
        R["evaluator"] = eval_check(model, dev, boards[:20])
        print("evaluator check:", R["evaluator"], flush=True); save()
    if "agree_n2048" not in R:
        R["agree_n2048"] = agree(model, dev, boards[:100], 2048)
        print("agreement n2048:", R["agree_n2048"], flush=True); save()

    puct = PuctRS(model, dev, graphs=True)
    for sims in (512, 2048, 6000):
        run(f"puctrs_n{sims}", f"PUCT-RS n{sims}", lambda b, s=sims: puct.search(b, sims=s)[0])
    ab = ABGM(model, dev)

    def ab_run(sims):
        if f"ab_n{sims}" in R:
            return
        depths = []

        def pick(b, s=sims):
            mv, info = ab.search(b, sims=s)
            depths.append(info.get("depth", 0))
            return mv
        R[f"ab_n{sims}"] = score(f"AB n{sims}", pick, pos)
        R[f"ab_n{sims}"].update(gpu=gpu, depth_mean=float(np.mean([d for d in depths if d])))
        print("  mean depth", R[f"ab_n{sims}"]["depth_mean"], flush=True)
        save()
    for sims in (256, 1024, 4096):
        ab_run(sims)
    if a.wm:
        from mars_tree import MarsTreeRS
        from mars_wm import load_wm
        mt = MarsTreeRS(model, load_wm(a.wm, dev), dev, syzygy=None, pool=24000 + 2048)
        for sims in (2048, 6000, 24000):
            run(f"marsT_n{sims}", f"MARS-T n{sims}", lambda b, s=sims: mt.search(b, sims=s)[0])
    from puct_gm import PuctGM
    old = PuctGM(model, dev, syzygy=None)
    for sims in (512, 2048):
        run(f"puct_old_n{sims}", f"PUCT (old) n{sims}", lambda b, s=sims: old.search(b, sims=s)[0])
    # the two slowest runs go last
    ab_run(16384)
    run("puctrs_n24000", "PUCT-RS n24000", lambda b: puct.search(b, sims=24000)[0])


if __name__ == "__main__":
    main()

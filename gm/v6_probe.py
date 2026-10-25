"""Engine probes on positions from real games, on one GPU (about 15-20 minutes for the defaults).

batch  does the engine run faster at a larger batch? PUCT-RS as puctrsrctnzw (compiled for that one batch size,
       evaluation cache 300000, no tree reuse, no tablebases) searches each game position for SECS seconds at
       batch 64 / 128 / 256. Per batch size: visits/s (root visits, duplicates included), new tree nodes/s,
       GPU evaluations/s, GPU ms per evaluator call, and the share of selections that were not new leaves. This is
       throughput only: extra leaves per batch also cost search quality (collisions, staler virtual loss).
rep    each game position searched at a fixed number of visits under the default repetition rule (0), Lc0's (1)
       and Stockfish's (2), plus rule 0 at 1.25x the visits (how often a small budget change alone flips the move).
       No evaluation cache (it would change the selection sizes between runs), so with deterministic GPU kernels
       the runs differ by the rule alone. Per run: move, root Q, repetition draws in the tree. Summary:
       changed-move share and mean |dQ| vs rule 0, all positions and those whose history window is >= 4 plies;
       "fake draws" = rule 0 Q within 0.02 of 0 and the other rule's Q more than 0.2 away.
decay  per layer and scan group, the decay g = exp(dt A) that the scans apply on occupied vs empty squares (the
       same game positions). A (channel, state) pair "blocks" if g < 0.1 on >= 80% of occupied squares and
       g > 0.5 on >= 80% of empty ones. Many blocking pairs in the line-family groups mean the net has already
       learned to stop rays at pieces, so a hard reset at occupied squares would add little.

    python v6_probe.py --ckpt EV.pt --out probe.json [--parts batch,decay,rep] [--secs 3] [--n 24] [--pos lw_pos_a.json]
                       [--rep-sims 16000]
"""
import argparse, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402


def game_positions(path, n):
    """The first n positions of a lw_positions.py file (FEN + the game's moves from the start, so the search sees the
    real history), evenly spread over the file."""
    rows = json.load(open(path))
    pick = np.linspace(0, len(rows) - 1, min(n, len(rows))).round().astype(int)
    out = []
    for i in pick:
        r = rows[int(i)]
        b = chess.Board()
        for m in r["moves"]:
            b.push_uci(m)
        assert b.fen().split()[:4] == r["fen"].split()[:4], (i, b.fen(), r["fen"])
        out.append(b)
    return out


def part_batch(ckpt, dev, boards, secs, sizes, res):
    import torch._dynamo
    from puct_rs import PuctRS
    cuda = dev.type == "cuda"
    r = {}
    for bs in sizes:
        if cuda:
            torch._dynamo.reset()
        eng = PuctRS(load(ckpt, dev), dev, batch=bs, syzygy=None, reuse=False, nncache=300000,
                     compile="default" if cuda else "", compile_buckets=(bs,) if cuda else ())
        t0 = time.time()
        eng.warmup()
        warm = time.time() - t0
        eng._cache.clear()
        eng.prof = dict.fromkeys(eng.prof, 0.0)
        evals, visits, nodes, spent = 0, 0.0, 0, 0.0
        for b in boards:
            t = time.time()
            eng.search(b.copy(), sims=10 ** 9, deadline=t + secs)
            spent += time.time() - t
            evals += eng.anchors                     # reset at the start of every search
            _, nv, _ = eng.last_tree.root_stats()
            visits += float(np.sum(nv))
            nodes += len(eng.last_tree)
        P = eng.prof
        r[f"b{bs}"] = {
            "visits_per_s": round(visits / spent, 1), "nodes_per_s": round(nodes / spent, 1),
            "evals_per_s": round(evals / spent, 1), "gpu_ms_per_call": round(1000 * P["gpu"] / max(P["batches"], 1), 3),
            "leaves_per_call": round(P["leaves"] / max(P["batches"], 1), 1),
            "new_leaf_share": round(nodes / max(visits, 1.0), 4),
            "select_ms": round(1000 * P["select"] / max(P["batches"], 1), 3),
            "expand_ms": round(1000 * P["expand"] / max(P["batches"], 1), 3),
            "cache_hit": round(eng.cache_hits / max(eng.cache_leaves, 1), 3), "warmup_s": round(warm, 1)}
        print("batch", bs, r[f"b{bs}"], flush=True)
        del eng
        if cuda:
            torch.cuda.empty_cache()
    base = r.get(f"b{sizes[0]}")
    if base:
        r["vs_first"] = {k: {m: round(v[m] / max(base[m], 1e-9), 3) for m in ("visits_per_s", "nodes_per_s", "evals_per_s")}
                         for k, v in r.items() if isinstance(v, dict) and "nodes_per_s" in v}
        print("relative to batch", sizes[0], r["vs_first"], flush=True)
    res["batch"] = r


def part_rep(ckpt, dev, boards, sims, res):
    from puct_rs import PuctRS
    from mars_wm import history_fens
    cuda = dev.type == "cuda"
    # no evaluation cache: with it, a later run of the same position finds its leaves cached, takes larger
    # selections (PuctRS._select_n follows the hit rate) and builds a different tree for that reason alone
    eng = PuctRS(load(ckpt, dev), dev, batch=64, syzygy=None, reuse=False, nncache=0,
                 compile="default" if cuda else "", compile_buckets=(64,) if cuda else ())
    eng.warmup()
    runs = [("r0", 0, sims), ("r2", 2, sims), ("r1", 1, sims), ("r0x", 0, int(1.25 * sims))]
    rows = []
    t0 = time.time()
    for i, b in enumerate(boards):
        row = {"fen": b.fen(), "window": len(history_fens(b))}
        for tag, rule, n in runs:
            eng.rep = rule
            mv, info = eng.search(b.copy(), sims=n)
            t = getattr(eng, "last_tree", None)
            reps = t.rep_stats()[0] if (t is not None and hasattr(t, "rep_stats") and "visits" in info) else None
            row[tag] = {"move": mv.uci() if mv else None, "q": round(float(info.get("value", float("nan"))), 4),
                        "searched": "visits" in info, "rep_draws": reps}
        rows.append(row)
        if i % 50 == 0:
            print(f"rep {i + 1}/{len(boards)} {time.time() - t0:.0f}s", flush=True)
    eng.rep = 0

    def summ(sub):
        out = {"positions": len(sub)}
        for tag in ("r2", "r1", "r0x"):
            ch = [r for r in sub if r["r0"]["move"] != r[tag]["move"]]
            dq = [abs(r[tag]["q"] - r["r0"]["q"]) for r in sub]
            fake = [r for r in sub if abs(r["r0"]["q"]) < 0.02 and abs(r[tag]["q"] - r["r0"]["q"]) > 0.2]
            out[tag] = {"changed_move": round(len(ch) / max(len(sub), 1), 4), "n_changed": len(ch),
                        "mean_abs_dq": round(float(np.mean(dq)) if dq else 0.0, 4), "fake_draws": len(fake)}
        return out
    searched = [r for r in rows if r["r0"]["searched"]]
    res["rep"] = {"sims": sims, "summary_all": summ(searched),
                  "summary_window4": summ([r for r in searched if r["window"] >= 4]),
                  "summary_window_lt4": summ([r for r in searched if r["window"] < 4]), "rows": rows}
    print("rep summary (all):", res["rep"]["summary_all"], flush=True)
    print("rep summary (window >= 4):", res["rep"]["summary_window4"], flush=True)


def part_decay(ckpt, dev, boards, res, lo=0.1, hi=0.5, share=0.8):
    import model as M
    from chessbench_map import board_key
    from loader import decode_board
    net = load(ckpt, dev)
    keys = torch.from_numpy(np.stack([np.frombuffer(board_key(b.fen()), np.uint8) for b in boards])).to(dev)
    pieces, glob, ep = decode_board(keys)
    occ = (pieces != 0)                                     # (B, 64) canonical squares, as the scans see them
    stats, layer_of = {}, {id(l.mamba): i for i, l in enumerate(net.layers)}
    orig = M.grouped_mamba

    def rec(blk, x, groups, rt=None):
        import torch.nn.functional as F
        xb = F.silu(blk.in_proj(x).chunk(2, dim=-1)[0])
        delta = blk._ssm_proj(xb)[0].float()                # (B, 64, d_inner)
        A_real, _ = blk._compute_A()                         # (d_inner, N), <= 0
        g = torch.exp(delta.unsqueeze(-1) * A_real.float())  # (B, 64, d_inner, N)
        o, e = occ.unsqueeze(-1).unsqueeze(-1), (~occ).unsqueeze(-1).unsqueeze(-1)
        no, ne = occ.sum().clamp(min=1), (~occ).sum().clamp(min=1)
        lo_occ = ((g < lo) & o).sum((0, 1)).float() / no     # (d_inner, N): share of occupied squares with g < lo
        hi_emp = ((g > hi) & e).sum((0, 1)).float() / ne
        block = (lo_occ >= share) & (hi_emp >= share)
        mean_occ = (g * o).sum((0, 1)) / no
        mean_emp = (g * e).sum((0, 1)) / ne
        L = layer_of[id(blk)]
        per = []
        for j, (c0, c1, *_rest) in enumerate(groups):
            bl = block[c0:c1]
            per.append({"group": j, "pairs_blocking": round(float(bl.float().mean()), 4),
                        "channels_half_blocking": round(float((bl.float().mean(1) >= 0.5).float().mean()), 4),
                        "mean_g_occupied": round(float(mean_occ[c0:c1].mean()), 4),
                        "mean_g_empty": round(float(mean_emp[c0:c1].mean()), 4)})
        stats[L] = per
        return orig(blk, x, groups, rt)

    M.grouped_mamba = rec
    try:
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            for i in range(0, len(boards), 64):
                stats.clear()
                net(pieces[i:i + 64], glob[i:i + 64], ep[i:i + 64])
                break                                         # one batch of up to 64 positions is enough
    finally:
        M.grouped_mamba = orig
    if not stats:
        res["decay"] = "no grouped scans in this checkpoint (scan_mode seq?)"
        print(res["decay"], flush=True)
        return
    fam = (M.LINE_FAMILIES + M.KNIGHT_FAMILIES) if getattr(net.cfg, "scan_mode", "") == "xknight" else None
    out = {"layers": {str(k): v for k, v in sorted(stats.items())}, "rule": f"g<{lo} on >={share} occupied, g>{hi} on >={share} empty",
           "groups": list(fam) if fam else None, "positions": int(min(64, len(boards)))}
    ng = len(next(iter(stats.values())))
    summ = []
    for j in range(ng):
        v = [stats[k][j]["pairs_blocking"] for k in sorted(stats)]
        summ.append({"group": j, "name": fam[j] if fam and j < len(fam) else str(j),
                     "pairs_blocking_mean": round(float(np.mean(v)), 4), "pairs_blocking_max": round(float(np.max(v)), 4)})
    out["summary"] = summ
    print("decay summary (share of (channel, state) pairs that block, mean / max over layers):", flush=True)
    for s in summ:
        print(f"  {s['name']:>8}: {s['pairs_blocking_mean']:.4f} / {s['pairs_blocking_max']:.4f}", flush=True)
    res["decay"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="batch,decay")
    ap.add_argument("--secs", type=float, default=3.0)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--pos", default=os.path.join(HERE, "infra", "lw_pos_a.json"))
    ap.add_argument("--sizes", default="64,128,256")
    ap.add_argument("--rep-sims", type=int, default=16000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    res = {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__,
           "env": {k: v for k, v in os.environ.items() if k.startswith("CM_")}}
    boards = game_positions(a.pos, a.n)
    parts = a.parts.split(",")
    if "decay" in parts:
        part_decay(a.ckpt, dev, boards, res)
    if "batch" in parts:
        part_batch(a.ckpt, dev, boards, a.secs, [int(x) for x in a.sizes.split(",")], res)
    if "rep" in parts:
        part_rep(a.ckpt, dev, boards, a.rep_sims, res)
    json.dump(res, open(a.out, "w"), indent=1)
    print("V6PROBE OK")


if __name__ == "__main__":
    main()

"""MARS-T configurations against the plain tree and PUCT-RS at equal time per move, on the
search_diag test positions, graded by ChessBench's labels (old) and Stockfish 19 at 5 s per
position (new, relabel.py). Each engine gets a deadline of 0.9 x the time control per move, as
uci_loop gives it in games, and an unlimited node budget.

Configurations, '/'-separated; each is a ','-separated list of MarsTreeRS options:
  v1                 all options off
  puct               PUCT-RS (every node evaluated by MambaGM)
  ply=K              max_ply K        res=R   rescore R per batch     rmin=X  rescore_min X
  bias               bias correction  g       graph_anchors           p2=N    p2_after N
  p2s=S              p2_secs S (default 1.0: the options start after 1 s of search)
  hot=F hot_frac, hmin=N hot_min, cap=N ply_cap, defer,
  re=N reanchor_every, rk=N reanchor_k, ver=F verify_at, vk=N verify_k, vr=N verify_replies,
  vl=N verify_len, ad=N anchor_depth, dmax=N defer_max

    python v2_bench.py --ckpt T.pt --wm WM.pt --val /mnt/data/val --relabel rl.json \\
        --configs "v1/ply=3/res=32,bias" --tcs 1,5 --out v2b.json
"""
import argparse, json, os, subprocess, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from chessbench_map import move_code  # noqa: E402

P2_SECS = 1.0               # a 1 s move stops at 0.9 s: 1 s play stays v1 whatever the node rate


OPTS = {"ply": ("max_ply", int), "res": ("rescore", int), "rmin": ("rescore_min", float),
        "bias": ("bias", bool), "g": ("graph_anchors", bool), "p2": ("p2_after", int),
        "p2s": ("p2_secs", float), "reuse": ("reuse", bool),
        "hot": ("hot_frac", float), "hmin": ("hot_min", float), "cap": ("ply_cap", int),
        "defer": ("defer", bool), "re": ("reanchor_every", int), "rk": ("reanchor_k", int),
        "ver": ("verify_at", float), "vk": ("verify_k", int), "vr": ("verify_replies", int),
        "vl": ("verify_len", int), "ad": ("anchor_depth", int), "dmax": ("defer_max", int),
        "async": ("async_anchors", bool), "dmin": ("defer_min", int), "sb": ("sbias", float),
        "after": ("v3_after", float),
        "gr": ("ground", str), "gmin": ("ground_min", float),
        # batch, cpuct, leaf rule, LCB move choice, backup weights (':'-separated), virtual mean,
        # drift-head capture (diagnostics)
        "b": ("batch", int), "c": ("cpuct", float), "leaf": ("leaf", str), "lcb": ("lcb", float),
        "uw": ("uw", str), "vmean": ("vmean", bool), "drift": ("drift", bool)}


def parse(cfg):
    kw = {"p2_secs": P2_SECS}
    for tok in cfg.split(","):
        k, _, v = tok.partition("=")
        if k == "v1":
            continue
        name, typ = OPTS[k]
        kw[name] = True if typ is bool else typ(v or 0)
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--relabel", default="")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--configs", default="v1")
    ap.add_argument("--tcs", default="1,5")
    ap.add_argument("--pool", type=int, default=64000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="v2bench.json")
    a = ap.parse_args()
    cfgs = a.configs.split("/")
    if len(cfgs) > 1:
        # one process per configuration: an engine's state pool and CUDA graphs (~60 GB) are not
        # freed in-process, so the next engine would run out of GPU memory
        rc = 0
        for c in cfgs:
            i = sys.argv.index("--configs")
            rc |= subprocess.call([sys.executable, os.path.abspath(__file__), *sys.argv[1:i + 1], c,
                                   *sys.argv[i + 2:]])
        sys.exit(rc)
    from uci_gm import load
    from mars_wm import load_wm
    from mars_tree import MarsTreeRS
    from puct_rs import PuctRS
    from search_diag import positions
    dev = torch.device(a.device)
    model, wm = load(a.ckpt, dev), load_wm(a.wm, dev)
    pos = positions(a.val, a.n)
    new = None
    if a.relabel:
        rl = json.load(open(a.relabel))["positions"]
        assert len(rl) >= len(pos) and all(r["fen"] == b.fen() for r, (b, _, _) in zip(rl, pos)), "relabel order"
        new = [r["new"] for r in rl]
    R = {"n": len(pos)}
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if old.get("n") == len(pos):
            R.update(old)
            print("resuming, have:", [k for k in old if k not in ("n", "gpu")], flush=True)
    R["gpu"] = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"

    def save():
        json.dump(R, open(a.out + ".tmp", "w"), indent=1)
        os.replace(a.out + ".tmp", a.out)

    for cfg in a.configs.split("/"):
        if cfg == "puct":
            eng = PuctRS(model, dev, graphs=True, syzygy=None)
        else:
            eng = MarsTreeRS(model, wm, dev, syzygy=None, pool=a.pool, **parse(cfg))
        eng.warmup()
        for tc in (float(x) for x in a.tcs.split(",")):
            key = f"{cfg}@{tc:g}s"
            if key in R:
                continue
            reg_o, reg_n, top_o, top_n, ts, mv, info_keep = [], [], [], [], [], [], {}
            for k, (b, w, best) in enumerate(pos):
                t0 = time.time()
                m, info = eng.search(b.copy(), sims=10 ** 7, deadline=t0 + 0.9 * tc)
                ts.append(time.time() - t0)
                v = w.get(move_code(m.uci()), 0.0)
                reg_o.append(best - v); top_o.append(v >= best - 1e-9); mv.append(m.uci())
                if new is not None:
                    nw = new[k]; bn = max(nw.values()); vn = nw.get(m.uci(), 0.0)
                    reg_n.append(bn - vn); top_n.append(vn >= bn - 1e-9)
                for f in ("nodes", "evals", "wm_steps", "rescored", "deferred", "reanchored", "verified",
                          "cancelled", "waits"):
                    info_keep.setdefault(f, []).append(info.get(f, 0))
                info_keep.setdefault("overrun", []).append(ts[-1] - 0.9 * tc)
            r = {"regret_old": float(np.mean(reg_o)), "top1_old": float(np.mean(top_o)),
                 "s_per_move": float(np.mean(ts)), "moves": mv,
                 "overrun_max": float(np.max(info_keep["overrun"])),
                 **{f + "_mean": float(np.mean(x)) for f, x in info_keep.items()}}
            if new is not None:
                r.update(regret_new=float(np.mean(reg_n)), top1_new=float(np.mean(top_n)),
                         regret_new_per_pos=[round(x, 5) for x in reg_n])
            R[key] = r
            save()
            print(f"{key:34s} new {r.get('regret_new', float('nan')):.4f} old {r['regret_old']:.4f} "
                  f"{r['s_per_move']:.2f} s/move (overrun max {r['overrun_max']:.3f})  nodes {r['nodes_mean']:.0f} "
                  f"evals {r['evals_mean']:.0f} wm {r['wm_steps_mean']:.0f} deferred {r['deferred_mean']:.0f} "
                  f"reanchored {r['reanchored_mean']:.0f} verified {r['verified_mean']:.0f}", flush=True)
        del eng
        torch.cuda.empty_cache() if dev.type == "cuda" else None


if __name__ == "__main__":
    main()

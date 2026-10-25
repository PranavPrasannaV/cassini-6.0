"""MARS-T v3 on the GPU with the real networks (the CPU suite, test_marsT_v3.py, uses small random
ones and cannot see streams, graphs or timing):

  1. AnchorStep.launch on the side stream == AnchorStep.run (priors, Q, values, primed states);
  2. overlap: world-model batches per second alone, and while the side stream evaluates anchors
     back to back (what deferral costs the main stream), plus the evaluator's own rate;
  3. v3 searches at a game-like time per move: bookkeeping exact (no deferred selection left,
     sums equal the rebuild), time over the deadline, nodes / evaluator calls / world-model steps
     against v1 at the same time.

    python v3_gpu_check.py --ckpt T.pt --wm W.pt --val /mnt/data/val --out v3gpu.json
"""
import argparse, json, os, subprocess, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from mars_wm import load_wm  # noqa: E402
from mars_tree import MarsTreeRS, AnchorStep, unpack, decode_board_graph  # noqa: E402
from search_diag import positions  # noqa: E402
from v2_bench import parse  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402


def batch_inputs(boards):
    keys = np.stack([np.frombuffer(board_key(b.fen()), np.uint8) for b in boards])
    legal = [list(b.legal_moves) for b in boards]
    codes = np.array([move_code(m.uci()) for l in legal for m in l], np.int64)
    counts = np.array([len(l) for l in legal], np.int64)
    chk = np.array([b.is_check() for b in boards], np.uint8)
    return keys, codes, counts, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--secs", type=float, default=2.5)
    # the last config (async side-stream anchors) has returned NaN root values; it may fail, the others may not
    ap.add_argument("--configs", default="v1/hot=0.01,defer/hot=0.003,defer,cap=16/hot=0.01,defer,cap=16,re=8,ver=0.8/hot=0.01,defer,async")
    ap.add_argument("--pool", type=int, default=48000)
    ap.add_argument("--out", default="v3gpu.json")
    ap.add_argument("--searches-only", action="store_true", help="(internal) part 3 for one config")
    ap.add_argument("--checks-only", action="store_true", help="(internal) parts 1-2")
    a = ap.parse_args()
    if a.checks_only:
        checks(a)
        return
    if not a.searches_only:
        # parts 1-2 in a process of their own too: their engine, graphs and cached blocks would stay
        # allocated in this parent while a 48k-slot search runs in the child (OOM)
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--checks-only"])
        if rc != 0:
            sys.exit(rc)
        R = json.load(open(a.out))
        R["searches"] = {}
        # one process per configuration: a 48k-slot pool and its graphs are not freed in-process
        for cfg in a.configs.split("/"):
            tmp = a.out + f".{len(R['searches'])}.json"
            rc = subprocess.call([sys.executable, os.path.abspath(__file__), "--ckpt", a.ckpt, "--wm", a.wm,
                                  "--val", a.val, "--n", str(a.n), "--secs", str(a.secs), "--configs", cfg,
                                  "--pool", str(a.pool), "--out", tmp, "--searches-only"])
            R["searches"][cfg] = json.load(open(tmp))["searches"][cfg] if rc == 0 else {"failed": rc}
            json.dump(R, open(a.out, "w"), indent=1)
        failed = [c for c, r in R["searches"].items()
                  if ("failed" in r or r.get("nan_values", 0) or r.get("nan_sums", 0)) and "async" not in c.split(",")]
        sys.exit(1 if failed else 0)
    searches(a)


def checks(a):
    dev = torch.device("cuda")
    model, wm = load(a.ckpt, dev), load_wm(a.wm, dev)
    pos = [b for b, _, _ in positions(a.val, max(a.n, 128))]
    R = {"gpu": torch.cuda.get_device_name(0)}

    # 1. async == sync
    eng = MarsTreeRS(model, wm, dev, syzygy=None, pool=8000, hot_frac=0.01, defer=True)
    eng.warmup()
    keys, codes, counts, chk = batch_inputs(pos[:100])
    sync = AnchorStep(eng, 128, graph=True)
    asyn = AnchorStep(eng, 128, graph=True)
    side = torch.cuda.Stream()
    s0 = eng.pool.alloc_range(100); s1 = eng.pool.alloc_range(100)
    r0 = sync.run(keys, codes, counts, chk, s0)
    asyn.launch(keys, codes, counts, chk, s1, side)
    r1 = asyn.collect()
    dif = max(float(np.abs(x - y).max()) for x, y in zip(r0, r1))
    sd = max(float((t[s0:s0 + 100].float() - t[s1:s1 + 100].float()).abs().max()) for st in eng.pool.layers for t in st)
    R["async_vs_sync"] = {"heads_max_diff": dif, "state_max_diff": sd}
    print("1. async vs sync anchors: heads", dif, "states", sd, flush=True)
    assert dif < 1e-4 and sd < 1e-4

    # 2. overlap: world-model steps on the main stream, alone and with the side stream busy
    b = chess.Board(pos[0].fen())
    eng.search(b, sims=4096)                     # a tree to draw real world-model batches from
    tree = eng.last_tree
    sel = unpack(tree.select(64, eng.cpuct, eng.vloss, eng.anchor_depth))
    ids, anc, psl, ply, k, pk, ch, cd, ct = sel
    m = ~anc
    lane = np.repeat(np.arange(len(ids)), ct)
    ent = np.isin(lane, np.nonzero(m)[0])
    args = (k[m], pk[m], psl[m], ply[m], cd[ent], ct[m], ch[m])
    tree.cancel_deferred()

    def wm_rate(secs, busy):
        n, t0, launches = 0, time.time(), 0
        start = eng.pool.alloc_range(128)
        while time.time() - t0 < secs:
            if busy and (launches == 0 or asyn.ready()):
                if launches:
                    asyn.collect()
                asyn.launch(keys, codes, counts, chk, start, side); launches += 1
            r = eng._step_graph(*args)
            eng.pool.n -= len(r[3])               # give the slots back: a rate test only
            n += 1
        if busy:
            asyn.collect()
        eng.pool.n -= 128
        return n / (time.time() - t0), launches / (time.time() - t0)
    alone, _ = wm_rate(3.0, False)
    both, ev = wm_rate(3.0, True)
    t0 = time.time(); k_ = 0
    while time.time() - t0 < 3.0:
        sync.run(keys, codes, counts, chk, s0); k_ += 1
    ev_alone = k_ / (time.time() - t0)
    R["overlap"] = {"wm_batches_per_s_alone": alone, "wm_batches_per_s_with_anchors": both,
                    "anchor_batches_per_s_concurrent": ev, "anchor_batches_per_s_alone": ev_alone,
                    "batch_wm": int(m.sum()), "batch_anchor": 100}
    print(f"2. world-model batches/s alone {alone:.0f}, with the side stream busy {both:.0f}; anchor "
          f"batches (100 positions) /s concurrent {ev:.1f}, alone {ev_alone:.1f}", flush=True)

    # 2b. what an anchor costs: the evaluator alone, + priming the world model, the whole AnchorStep
    # (eager, 128 rows, the defer_max bucket)
    x = sync.d_in
    pieces, glob, ep = decode_board_graph(x[:, :35])
    extra = torch.stack([x[:, 36].float(), x[:, 35].float() / 64.0], 1)

    def timed(fn, reps=20):
        fn(); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / reps * 1000

    def ev_only():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=eng.amp):
            return eng.model(pieces, glob, ep, return_hidden=True)

    def ev_prime():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=eng.amp):
            _, _, _, h, _ = eng.model(pieces, glob, ep, return_hidden=True)
            return eng.wm.prime(h, pieces, glob, extra)
    try:                                  # a measurement: it must not fail the check
        R["anchor_cost_ms_128"] = {"evaluator": timed(ev_only), "evaluator+prime": timed(ev_prime),
                                   "anchorstep_graph": timed(lambda: sync.run(keys, codes, counts, chk, s0))}
    except Exception as e:
        R["anchor_cost_ms_128"] = {"error": f"{type(e).__name__}: {e}"}
    print("2b. anchor cost, ms per 128-row batch:", R["anchor_cost_ms_128"], flush=True)
    json.dump(R, open(a.out, "w"), indent=1)


def searches(a):
    """3. searches at game time (one configuration per process)."""
    dev = torch.device("cuda")
    model, wm = load(a.ckpt, dev), load_wm(a.wm, dev)
    pos = [b for b, _, _ in positions(a.val, max(a.n, 128))]
    R = {"searches": {}}
    for cfg in a.configs.split("/"):
        e = MarsTreeRS(model, wm, dev, syzygy=None, pool=a.pool, **parse(cfg))
        e.warmup()
        over, keep, errs, nan_v, nan_s = [], {}, [], 0, 0
        for b in pos[:a.n]:
            t0 = time.time()
            mv, info = e.search(b.copy(), sims=10 ** 7, deadline=t0 + 0.9 * a.secs)
            over.append(time.time() - t0 - 0.9 * a.secs)
            if info.get("single") or info.get("mate1") or info.get("tablebase"):
                continue
            n_def, _ = e.last_tree.deferred_info()
            dw, dn = e.last_tree.sums_error()
            assert n_def == 0 and dn == 0, (cfg, n_def, dn)
            # a NaN anywhere in the tree's sums shows in dw and in the root value; counted, so every
            # configuration still reports
            nan_v += not np.isfinite(info.get("value", 0.0))
            nan_s += not np.isfinite(dw)
            errs.append(dw if np.isfinite(dw) else 0.0)
            for f in ("nodes", "evals", "wm_steps", "deferred", "reanchored", "verified", "cancelled", "waits", "launches",
                  "batches", "lanes", "t_sel", "t_wm", "t_anc"):
                keep.setdefault(f, []).append(info.get(f, 0))
        # GPU memory of this engine (pool + graphs): what a match leaves for the other engine
        r = {"gpu_gb_reserved_max": torch.cuda.max_memory_reserved() / 1e9,
             "nan_values": int(nan_v), "nan_sums": int(nan_s),
             "overrun_mean": float(np.mean(over)), "overrun_max": float(np.max(over)),
             "sums_err_max": float(np.max(errs)), **{f + "_mean": float(np.mean(v)) for f, v in keep.items()}}
        R["searches"][cfg] = r
        print(f"3. {cfg:50s} nodes {r['nodes_mean']:.0f} evals {r['evals_mean']:.0f} wm {r['wm_steps_mean']:.0f} "
              f"deferred {r['deferred_mean']:.0f} reanch {r['reanchored_mean']:.0f} verif {r['verified_mean']:.0f} "
              f"cancel {r['cancelled_mean']:.0f} | lanes/select {r['lanes_mean'] / max(r['batches_mean'], 1):.1f} "
              f"t sel {r['t_sel_mean']:.2f} wm {r['t_wm_mean']:.2f} anc {r['t_anc_mean']:.2f} s | overrun mean {r['overrun_mean']*1000:.0f} ms max "
              f"{r['overrun_max']*1000:.0f} ms | sums err {r['sums_err_max']:.1e} | NaN values {nan_v} sums {nan_s}", flush=True)
        json.dump(R, open(a.out, "w"), indent=1)
        del e
        torch.cuda.empty_cache()
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

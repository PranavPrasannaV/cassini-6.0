"""Speed of each component of MarsWM (MARS over the world model) on one GPU, and time per move for MarsGM,
MarsWM and PuctGM.

    python wm_bench.py --ckpt TEACHER.pt [--wm WM.pt] [--out bench.json]

Without --wm a randomly initialised world model of the default size is timed (speed does not
depend on the weights). Reports: evaluator positions/s; world-model step time eager vs CUDA
graph; gmcore rules time per line-ply; seconds per move for each engine at several budgets.
"""
import argparse, json, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402
from mars_gm import MarsGM  # noqa: E402
from mars_wm import MarsWM, load_wm, gmcore  # noqa: E402
from puct_gm import PuctGM  # noqa: E402
from world_model import WorldModel, WMConfig, StepRunner  # noqa: E402
import wm_kernels  # noqa: E402

FENS = [
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "2rq1rk1/pb1nbppp/1p2pn2/2pp4/2PP4/1PN1PN2/PB1QBPPP/2R2RK1 w - - 0 12",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/5pk1/6p1/3R4/5P2/6P1/r5KP/8 w - - 0 40",
    "6k1/pp3ppp/2p5/8/8/2P5/PP3PPP/6K1 w - - 0 30",
    "r1b2rk1/pp1nqppp/2pbpn2/3p4/2PP4/2NBPN2/PPQ2PPP/R1B2RK1 w - - 0 9",
]


def timeit(fn, reps):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", default="")
    ap.add_argument("--out", default="bench.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    teacher = load(a.ckpt, dev)
    if a.wm:
        wm = load_wm(a.wm, dev)
    else:
        wm = WorldModel(WMConfig(d_teacher=teacher.cfg.d_model, use_triton_scan=True)).to(dev).eval()
    R = {"gpu": torch.cuda.get_device_name(0), "wm_params_M": sum(p.numel() for p in wm.parameters()) / 1e6,
         "gmcore": gmcore is not None}

    # 1. evaluator throughput
    for B in (256, 1024):
        pieces = torch.randint(0, 13, (B, 64), device=dev); glob = torch.zeros(B, 15, device=dev)
        ep = torch.full((B,), 64, device=dev)
        def f():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                teacher(pieces, glob, ep)
        f(); R[f"teacher_pos_s@{B}"] = B / timeit(f, 10)

    # 2. world-model step: the fused kernel must match Mamba3Block.step, then timings for the
    #    reference torch step, the fused step, and the fused step under CUDA graphs
    diffs = [wm_kernels.check(layer.mamba) for layer in wm.layers]
    R["fused_check_max_out_diff"] = max(d[0] for d in diffs)
    R["fused_check_max_h_diff"] = max(d[1] for d in diffs)
    print("fused step check:", R["fused_check_max_out_diff"], R["fused_check_max_h_diff"], flush=True)
    for B in (256, 1024, 2048):   # StepRunner.MAX_LINES
        th = torch.randn(B, 64, teacher.cfg.d_model, device=dev)
        pieces = torch.randint(0, 13, (B, 64), device=dev); glob = torch.zeros(B, 15, device=dev)
        extra = torch.zeros(B, 2, device=dev); ply = torch.ones(B, dtype=torch.long, device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, state = wm.prime(th, pieces, glob, extra)
        for mode in ("ref", "fused", "fused_graph"):
            for layer in wm.layers:
                layer.reference_step = mode == "ref"
            r = StepRunner(wm, dev, graphs=mode == "fused_graph")
            r.load([tuple(t.clone() for t in st) for st in state], B)
            r.step(pieces, glob, extra, pieces, ply)
            t = timeit(lambda: r.step(pieces, glob, extra, pieces, ply), 20)
            R[f"wm_step_ms@{B}_{mode}"] = 1000 * t
            R[f"wm_line_steps_s@{B}_{mode}"] = B / t
            print(f"step B={B} {mode}: {1000*t:.2f} ms", flush=True)
        for layer in wm.layers:
            layer.reference_step = False
        del state, r
        torch.cuda.empty_cache()

    # 3. rules core per line-ply
    if gmcore is not None:
        L = gmcore.Lines([FENS[i % len(FENS)] for i in range(1024)])
        t0 = time.perf_counter(); plies = 0
        for _ in range(16):
            _, codes, counts, _ = L.observe()
            n = np.frombuffer(counts, "<u2").astype(np.int64)
            live = np.nonzero(n > 0)[0]
            if len(live) < len(n):
                L = L.select(live.tolist()); _, codes, counts, _ = L.observe()
                n = np.frombuffer(counts, "<u2").astype(np.int64)
            L.push(np.frombuffer(codes, "<u2")[np.r_[0, np.cumsum(n)[:-1]]].tolist()); plies += len(n)
        R["gmcore_us_per_line_ply"] = 1e6 * (time.perf_counter() - t0) / plies

    # 4. seconds per move
    def per_move(eng, **kw):
        ts, extra = [], {}
        for f in FENS:
            b = chess.Board(f); t0 = time.perf_counter()
            _, info = eng.search(b, **kw)
            ts.append(time.perf_counter() - t0)
            for k in ("evals", "wm_steps"):
                if info.get(k) is not None:
                    extra[k] = extra.get(k, 0) + info[k]
        return {"s_per_move": float(np.mean(ts[1:])), **{k: v / len(FENS) for k, v in extra.items()}}

    R["mars3a_n192d6"] = per_move(MarsGM(teacher, dev, sims=192, depth=6, syzygy=None))
    for graphs in (False, True):
        for sims, depth in ((192, 8), (768, 8), (768, 12), (2048, 12)):
            eng = MarsWM(teacher, wm, dev, graphs=graphs, sims=sims, depth=depth, syzygy=None)
            R[f"mars3b_n{sims}d{depth}_{'graph' if graphs else 'eager'}"] = per_move(eng)
    puct = PuctGM(teacher, dev, syzygy=None)
    for sims in (256, 1024):
        R[f"puct_n{sims}"] = per_move(puct, sims=sims)
    print(json.dumps(R, indent=1))
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

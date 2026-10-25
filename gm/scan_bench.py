"""Benchmark the evaluator's bidirectional scan at inference for each mamba.INFER_SCAN mode.

The default path ("today" in the output) writes the backward pass's chunk checkpoints and makes flipped copies
of the inputs for the reverse scan. "exact" runs both directions in one kernel that reads the sequence in place
and keeps no checkpoints; it is the same recurrence and sums, so it must be bit-identical (checked here). "fast"
also uses cos.approx.f32 for the rotation and is not identical (the difference is measured here).

  1. one layer's scan at engine shapes (inputs from the real block): today vs exact vs fast,
     kernel launch configs, outputs vs today;
  2. the whole evaluator as PUCT-RS runs it (EvalStep CUDA graphs, compile "default", buckets 64
     and 256), per mode: ms per call, outputs vs today's (priors, Q, value), top-1 agreement;
     and plain (no compile) exact vs today, which must be bit-identical.

    python scan_bench.py --ckpt v3S.pt --out scan.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import mamba as MB  # noqa: E402


def gtime(fn, reps=100):
    """ms per call of fn as a CUDA graph replay."""
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def positions(n):
    """n real rows (key, legal codes): children of the census positions (data/shell_pos.json)."""
    import chess
    from chessbench_map import board_key, move_code
    fens = [p["fen"] for p in json.load(open(os.path.join(HERE, "data", "shell_pos.json")))]
    rows = []
    for f in fens:
        b = chess.Board(f)
        for m in b.legal_moves:
            c = b.copy(); c.push(m)
            if c.is_game_over():
                continue
            rows.append((np.frombuffer(board_key(c.fen()), np.uint8), [move_code(x.uci()) for x in c.legal_moves]))
            if len(rows) >= n:
                break
        if len(rows) >= n:
            break
    keys = np.stack([r[0] for r in rows]); counts = np.array([len(r[1]) for r in rows])
    return keys, counts, np.concatenate([np.array(r[1]) for r in rows])


def layer_inputs(model, keys, dev):
    """The first layer's Mamba block and its input at these positions (autocast as in EvalStep)."""
    from mars_tree import decode_board_graph
    got = {}
    blk = model.layers[0].mamba
    hk = blk.register_forward_pre_hook(lambda m, a: got.setdefault("x", a[0].detach().clone()))
    x = torch.from_numpy(keys).long().to(dev)
    pieces, glob, ep = decode_board_graph(x)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(pieces, glob, ep)
    hk.remove()
    return blk, got["x"]


def section1(out, model, dev, B):
    import torch.nn.functional as F
    from triton_scan import triton_trapezoidal_scan, triton_scan_bidir_infer
    keys, _, _ = positions(B)
    blk, x = layer_inputs(model, keys, dev)
    cfg = blk.config
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        xb, _ = blk.in_proj(x).chunk(2, dim=-1)
        xb = F.silu(xb)
        delta, Bm, Cm = blk._ssm_proj(xb)
    Ar, Ai = blk._compute_A()
    tk = blk._track_gate() if cfg.n_track_state > 0 else None
    Bc, Cc = Bm.sum(-1), Cm.sum(-1)
    info = {"B": B, "L": xb.shape[1], "D": xb.shape[2], "N": cfg.d_state, "n_rot": cfg.n_rot_state,
            "dtypes": [str(t.dtype) for t in (xb, delta, Bc)]}

    def today():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = blk._selective_scan_trapezoidal(xb, delta, Ar, Ai, Bm, Cm, blk.D)
            y = y + blk._selective_scan_trapezoidal(xb.flip(1), delta.flip(1), Ar, Ai, Bm.flip(1), Cm.flip(1),
                                                    blk.D).flip(1)
            return y - xb * blk.D

    def infer(fast, bd=None, warps=None):
        def f():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ys = triton_scan_bidir_infer(delta, xb, Bc, Cc, Ar, Ai, tk, cfg.n_rot_state, cfg.d_state,
                                             fast=fast, bd=bd, warps=warps)
                y = (ys[0] + xb * blk.D) + (ys[1] + xb * blk.D)
                return y - xb * blk.D
        return f

    with torch.no_grad():
        ref = today()
        r = {"today_ms": gtime(today),
             "one_direction_kernel_ms": gtime(lambda: triton_trapezoidal_scan(delta, xb, Bc, Cc, Ar, Ai, tk,
                                                                             cfg.n_rot_state, cfg.d_state))}
        for nm, fast in (("exact", False), ("fast", True)):
            y = infer(fast)()
            r[nm] = {"ms": gtime(infer(fast)), "bit_identical": bool(torch.equal(y, ref)),
                     "max_abs": float((y - ref).abs().max()), "rel": float((y - ref).norm() / ref.norm())}
        grid = {}
        for bd in (16, 32, 64):
            for w in (2, 4, 8):
                for fast in (False, True):
                    try:
                        grid[f"bd{bd}_w{w}_{'fast' if fast else 'exact'}"] = gtime(infer(fast, bd, w))
                    except Exception as e:      # a config that does not compile
                        grid[f"bd{bd}_w{w}_{'fast' if fast else 'exact'}"] = f"{type(e).__name__}"
        r["grid_ms"] = grid
    out["layer"] = {**info, **r}
    print("layer scan:", json.dumps(out["layer"]), flush=True)


def section2(out, model, dev, n_eval):
    import torch._dynamo
    from eval_graph import GraphedEvaluator
    keys, counts, codes = positions(n_eval)
    res = {}
    outs = {}
    for comp in ("", "default"):
        for mode in ("", "exact", "fast"):
            MB.INFER_SCAN = mode
            torch._dynamo.reset()
            tag = f"{comp or 'plain'}_{mode or 'today'}"
            try:
                ge = GraphedEvaluator(model, dev, graphs=True, compile=comp, compile_buckets=(64, 256))
                o = ge.run(keys, counts, codes)                   # batches of 256 (bucket 256)
                ms = {}
                for b in (64, 256):
                    kb, cb = keys[:b], counts[:b]
                    ob = codes[:int(cb.sum())]
                    ge.run(kb, cb, ob)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    for _ in range(30):
                        ge.run(kb, cb, ob)
                    ms[b] = (time.perf_counter() - t0) / 30 * 1e3
            except Exception as e:
                import traceback; traceback.print_exc()
                res[tag] = {"error": f"{type(e).__name__}: {e}"[:400]}
                continue
            outs[tag] = o
            res[tag] = {"ms": ms}
            print(tag, ms, flush=True)
            del ge
    MB.INFER_SCAN = ""
    off = np.r_[0, np.cumsum(counts)]
    for comp in ("plain", "default"):
        base = outs.get(f"{comp}_today")
        for mode in ("exact", "fast"):
            o = outs.get(f"{comp}_{mode}")
            if base is None or o is None:
                continue
            top_b = np.array([np.argmax(base[0][off[i]:off[i + 1]]) for i in range(len(counts))])
            top_o = np.array([np.argmax(o[0][off[i]:off[i + 1]]) for i in range(len(counts))])
            res[f"{comp}_{mode}"].update({
                "bit_identical": bool(all(np.array_equal(a, b) for a, b in zip(o, base))),
                "prior_max_abs": float(np.abs(o[0] - base[0]).max()),
                "q_max_abs": float(np.abs(o[1] - base[1]).max()),
                "value_max_abs": float(np.abs(o[2] - base[2]).max()),
                "value_mean_abs": float(np.abs(o[2] - base[2]).mean()),
                "top1_agree": float((top_b == top_o).mean())})
    # compile vs plain on the default path, for scale
    a, b = outs.get("plain_today"), outs.get("default_today")
    if a is not None and b is not None:
        res["compile_vs_plain"] = {"value_max_abs": float(np.abs(a[2] - b[2]).max()),
                                   "value_mean_abs": float(np.abs(a[2] - b[2]).mean()),
                                   "prior_max_abs": float(np.abs(a[0] - b[0]).max())}
    out["evaluator"] = {"positions": int(len(counts)), **res}
    print("evaluator:", json.dumps(out["evaluator"]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=1024)
    a = ap.parse_args()
    dev = torch.device("cuda")
    from uci_gm import load
    model = load(a.ckpt, dev)
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    try:
        import triton
        out["triton"] = triton.__version__
    except ImportError:
        pass
    for name, fn in (("layer", lambda: section1(out, model, dev, a.batch)),
                     ("evaluator", lambda: section2(out, model, dev, a.n_eval))):
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc()
            out[name + "_error"] = f"{type(e).__name__}: {e}"[:500]
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

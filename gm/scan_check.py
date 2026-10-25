"""Check that mamba.INFER_SCAN = "fast" gives the same results as the default scan path ("today").

"fast" swaps tl.cos for cos.approx.f32 in the rotation gate, so it can only be bit-identical where
the two instructions agree on every angle delta x A_imag the model produces. Measured here:

  1. the angles: per layer, max |delta x A_imag| over real positions and its upper quantiles;
  2. the instructions: every fp32 x in [0, pi/2] through tl.cos and cos.approx.f32: the smallest x
     where they differ, the mismatch count, the largest difference;
  3. the engine: PUCT-RS as the engine runs it (compile default, bucket 64, no tree reuse) for
     today / exact / fast: at a fixed node budget the move, visits and Q must match today's
     exactly; at a fixed time, nodes searched per second.

    python scan_check.py --ckpt v3S.pt --out check.json
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import mamba as MB  # noqa: E402


try:
    import triton
    import triton.language as tl
    from triton_scan import _fast_cos

    @triton.jit
    def _cmp(lo, n, cnt_ptr, min_ptr, dmax_ptr, NEG: tl.constexpr, BLOCK: tl.constexpr):
        """tl.cos vs cos.approx.f32 at the fp32 values with bit patterns lo .. lo+n-1 (negated if NEG)."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        bits = (lo + offs).to(tl.int32)
        x = bits.to(tl.float32, bitcast=True)
        if NEG:
            x = -x
        a = tl.cos(x)
        b = _fast_cos(x)
        diff = (a.to(tl.int32, bitcast=True) != b.to(tl.int32, bitcast=True)) & m
        tl.atomic_add(cnt_ptr, tl.sum(diff.to(tl.int32), axis=0))
        tl.atomic_min(min_ptr, tl.min(tl.where(diff, bits, 2147483647), axis=0))
        tl.atomic_max(dmax_ptr, tl.max(tl.where(diff, tl.abs(a - b), 0.0), axis=0))
except ImportError:
    triton = None


def angles(out, model, dev, n):
    """Per bidirectional block: max and quantiles of |delta x A_imag| at n real positions."""
    from mars_tree import decode_board_graph
    from scan_bench import positions
    keys, _, _ = positions(n)
    blocks = [m for m in model.modules() if isinstance(m, MB.Mamba3Block)]
    blocks = [b for b in blocks if b.config.bidirectional and b.config.n_rot_state > 0]
    rec = {i: [] for i in range(len(blocks))}
    hist_edges = np.array([0, 1e-5, 1e-4, 2.4e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    hist = {i: np.zeros(len(hist_edges) - 1, np.int64) for i in range(len(blocks))}
    orig = {}
    for i, b in enumerate(blocks):
        ai = b._compute_A()[1]
        aimax = ai.abs().float().amax(-1)                     # (d_inner,)
        orig[i] = b._ssm_proj

        def hooked(u, _i=i, _b=b, _a=aimax, _ai=ai.abs().float()):
            delta, B, C = orig[_i](u)
            d = delta.float()
            rec[_i].append(float((d * _a).amax()))
            # the full angle set for the histogram (64 positions x 64 squares x d_inner x n_rot)
            ang = (d[..., None] * _ai).flatten()
            hist[_i] += np.histogram(ang[::97].cpu().numpy(), bins=hist_edges)[0]
            return delta, B, C
        b._ssm_proj = hooked
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(keys), 64):
                x = torch.from_numpy(keys[s:s + 64]).long().to(dev)
                pieces, glob, ep = decode_board_graph(x)
                model(pieces, glob, ep)
    finally:
        for i, b in enumerate(blocks):
            b._ssm_proj = orig[i]
    out["angles"] = {"positions": int(len(keys)), "blocks": len(blocks),
                     "max_per_block": [max(rec[i]) for i in range(len(blocks))],
                     "max": max(max(rec[i]) for i in range(len(blocks))),
                     "hist_edges": hist_edges.tolist(),
                     "hist_subsampled_1_in_97": {i: hist[i].tolist() for i in range(len(blocks))}}
    print("angles:", json.dumps({k: v for k, v in out["angles"].items() if k != "hist_subsampled_1_in_97"}), flush=True)


def instructions(out, dev):
    """tl.cos vs cos.approx.f32 on every fp32 in [0, pi/2] (and its negatives)."""
    hi = int(np.array([math.pi / 2], np.float32).view(np.int32)[0])
    res = {}
    for neg in (False, True):
        cnt = torch.zeros(1, dtype=torch.int32, device=dev)
        mn = torch.full((1,), 2147483647, dtype=torch.int32, device=dev)
        dm = torch.zeros(1, dtype=torch.float32, device=dev)
        BLOCK, step = 1024, 1 << 28
        for lo in range(0, hi + 1, step):
            n = min(step, hi + 1 - lo)
            _cmp[(triton.cdiv(n, BLOCK),)](lo, n, cnt, mn, dm, NEG=neg, BLOCK=BLOCK)
        torch.cuda.synchronize()
        m = int(mn.item())
        res["neg" if neg else "pos"] = {
            "values": hi + 1, "mismatches": int(cnt.item()),
            "smallest_mismatch": (float(np.array([m], np.int32).view(np.float32)[0]) if m != 2147483647 else None),
            "max_abs_diff": float(dm.item())}
    out["instructions"] = res
    print("instructions:", json.dumps(res), flush=True)


def engine(out, model, dev, fens, sims, secs, modes=("", "exact", "fast")):
    import chess
    import torch._dynamo
    from puct_rs import PuctRS
    res, ref = {}, None
    for mode in modes:
        MB.INFER_SCAN = mode
        torch._dynamo.reset()
        eng = PuctRS(model, dev, sims=sims, batch=64, syzygy=None, compile="default", compile_buckets=(64,))
        eng.search(chess.Board(fens[0]), sims=256)            # compile + graph capture outside the timing
        fixed = []
        t0 = time.time()
        for f in fens:
            mv, info = eng.search(chess.Board(f), sims=sims)
            codes, nv, wv = eng.last_tree.root_stats()
            fixed.append((mv.uci() if mv else None, [int(x) for x in nv], [float(x) for x in wv], info.get("nodes")))
        t_fixed = time.time() - t0
        timed = []
        for f in fens:
            mv, info = eng.search(chess.Board(f), sims=10 ** 7, deadline=time.time() + secs)
            timed.append(info.get("nodes", 0))
        tag = mode or "today"
        r = {"fixed_secs": round(t_fixed, 2), "fixed_nodes_per_s": round(sum(x[3] or 0 for x in fixed) / t_fixed, 1),
             "timed_nodes_mean": float(np.mean(timed)), "timed_nodes_per_s": float(np.mean(timed) / secs)}
        if ref is None:
            ref = fixed
        else:
            r["same_move"] = float(np.mean([a[0] == b[0] for a, b in zip(fixed, ref)]))
            r["same_visits"] = float(np.mean([a[1] == b[1] for a, b in zip(fixed, ref)]))
            r["same_values"] = float(np.mean([a[2] == b[2] for a, b in zip(fixed, ref)]))
        res[tag] = r
        print(tag, json.dumps(r), flush=True)
        del eng
        torch.cuda.empty_cache()
    MB.INFER_SCAN = ""
    for k in ("exact", "fast", "norot"):
        if k in res:
            res[k]["timed_speedup"] = round(res[k]["timed_nodes_per_s"] / max(res["today"]["timed_nodes_per_s"], 1e-9), 4)
    out["engine"] = {"positions": len(fens), "sims": sims, "secs": secs, **res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-angles", type=int, default=16384)
    ap.add_argument("--positions", type=int, default=48)
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--secs", type=float, default=1.0)
    ap.add_argument("--modes", default="today,exact,fast",
                    help="INFER_SCAN modes for the engine test, comma-separated; today = the default path (first = reference)")
    ap.add_argument("--parts", default="angles,instructions,engine")
    a = ap.parse_args()
    modes = tuple("" if m == "today" else m for m in a.modes.split(","))
    dev = torch.device("cuda")
    from uci_gm import load
    model = load(a.ckpt, dev)
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    try:
        import triton
        out["triton"] = triton.__version__
    except ImportError:
        pass
    fens = [p["fen"] for p in json.load(open(os.path.join(HERE, "data", "shell_pos.json")))][:a.positions]
    for name, fn in (("angles", lambda: angles(out, model, dev, a.n_angles)),
                     ("instructions", lambda: instructions(out, dev)),
                     ("engine", lambda: engine(out, model, dev, fens, a.sims, a.secs, modes))):
        if name not in a.parts.split(","):
            continue
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc()
            out[name + "_error"] = f"{type(e).__name__}: {e}"[:500]
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "angles"}), flush=True)


if __name__ == "__main__":
    main()

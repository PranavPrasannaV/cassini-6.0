"""Step 0 GPU inference & live search profiler for Cassini v7/v8 (V14 speed audit).

Zero edits to live engine files (puct_rs.py, eval_graph.py, fast_v7.py, model.py, core_rs).
Measures:
  Stage A: Environment & SDPA backend probe (+ allow_fp16_accumulation check)
  Stage B: Live v11s10 search split (pack / GPU CUDA events / unpack / select / expand / padding waste)
  Stage C: Per-module GPU breakdown at B=64 (eager record_function + compiled kernel categories)
  Stage D: Forward matrix (B x {bf16, fp16, fp16acc} x {eager+graph, compile+graph}) + fp32 fidelity + fp16 headroom

Also supports --cpu-smoke (local unit test without GPU/checkpoint) and --local (RTX 4080 desktop check).
"""
import argparse, copy, json, os, re, subprocess, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
DATA_DIR = os.path.join(HERE, "data")
if os.path.isdir(DATA_DIR) and DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)

GFLOP_PER_POS = 20.1  # Cassini v7/v8 1024x15x32h SwiGLU 1792 + smolgen + los


def peak_tflops_bf16(gpu_name: str):
    n = gpu_name.upper()
    if "H100" in n or "H200" in n:
        return 989.0
    if "A100" in n:
        return 312.0
    if "4090" in n:
        return 165.0  # FP32-accum BF16; FP16-accum is 330
    if "4080" in n:
        return 97.5   # FP32-accum BF16; FP16-accum is 195
    if "L40" in n:
        return 181.0
    return 312.0


def stage_a_env():
    info = {
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "has_allow_fp16_accumulation": hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"),
        "has_allow_fp16_rpr": hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"),
    }
    for pkg in ("triton", "tensorrt", "onnx", "gmcore"):
        try:
            m = __import__(pkg)
            info[f"pkg_{pkg}"] = getattr(m, "__version__", "ok")
        except Exception as e:
            info[f"pkg_{pkg}"] = f"missing ({type(e).__name__})"
    try:
        out = subprocess.check_output(["nvcc", "--version"], stderr=subprocess.STDOUT, text=True, timeout=5)
        info["nvcc"] = out.strip().splitlines()[-1]
    except Exception:
        info["nvcc"] = "missing"
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(dev)
        info["gpu_name"] = props.name
        info["sm"] = f"{props.major}.{props.minor}"
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
        # Probe which SDPA backends accept dense float attn_mask (64, 32, 64, 64)
        q = torch.randn(64, 32, 64, 32, device=dev, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        b = torch.randn(64, 32, 64, 64, device=dev, dtype=torch.bfloat16)
        sdpa_ok = {}
        for name, kw in [
            ("flash", dict(enable_flash=True, enable_mem_efficient=False, enable_math=False)),
            ("mem_efficient", dict(enable_flash=False, enable_mem_efficient=True, enable_math=False)),
            ("math", dict(enable_flash=False, enable_mem_efficient=False, enable_math=True)),
        ]:
            try:
                with torch.backends.cuda.sdp_kernel(**kw):
                    _ = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
                torch.cuda.synchronize()
                sdpa_ok[name] = True
            except Exception as e:
                sdpa_ok[name] = f"no ({type(e).__name__})"
        # Also test cuDNN SDPA if available in newer torch
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            try:
                with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=False, enable_cudnn=True):
                    _ = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
                torch.cuda.synchronize()
                sdpa_ok["cudnn"] = True
            except Exception as e:
                sdpa_ok["cudnn"] = f"no ({type(e).__name__})"
        info["sdpa_dense_bias_bf16"] = sdpa_ok
    return info


def load_real_inputs(rl_path, dev, n_pos=256):
    from loader import decode_board
    from chessbench_map import board_key
    d = json.load(open(rl_path, encoding="utf-8"))
    fens = [p["fen"] for p in d["positions"][:n_pos]]
    boards = torch.from_numpy(np.stack([np.frombuffer(board_key(f), np.uint8).copy() for f in fens])).to(dev)
    pieces, glob, ep = decode_board(boards)
    hist = torch.zeros((len(fens), 7, 64), dtype=torch.long, device=dev)
    hmask = torch.zeros((len(fens), 7), dtype=torch.bool, device=dev)
    rep = torch.zeros(len(fens), dtype=torch.long, device=dev)
    return (pieces, glob, ep, hist, hmask, rep), fens


def slice_inp(all_inp, s, e):
    return tuple(t[s:e].contiguous() if t is not None else None for t in all_inp)


def compare_ref(ref_pol, ref_wdl, pol, wdl):
    rp = ref_pol.float()
    pp = pol.float()
    nonfinite = int((~torch.isfinite(pp)).sum().item() + (~torch.isfinite(wdl.float())).sum().item())
    rw = ref_wdl.float().softmax(-1)
    pw = wdl.float().softmax(-1)
    rv = rw[:, 0] - rw[:, 2]
    pv = pw[:, 0] - pw[:, 2]
    top1 = float((rp.argmax(-1) == pp.argmax(-1)).float().mean().item())
    v_mae = float((rv - pv).abs().mean().item())
    v_max = float((rv - pv).abs().max().item())
    p_max = float((rp.softmax(-1) - pp.softmax(-1)).abs().max().item())
    return {
        "top1_agree": round(top1, 4),
        "p_max_diff": round(p_max, 5),
        "q_mae": round(v_mae, 5),
        "q_max": round(v_max, 4),
        "nonfinite": nonfinite,
    }


def measure_fp16_headroom(fm_fp32, all_inp, B=64):
    """Measure per-layer max |residual| and max |w12 out| in fp32 to check fp16 range (65,504)."""
    max_resid = 0.0
    max_w12 = 0.0
    layer_res = []
    hooks = []

    def rec_res(idx):
        def fn(_m, _inp, out):
            nonlocal max_resid
            v = float(out.detach().abs().max().item())
            if v > max_resid:
                max_resid = v
            if idx >= len(layer_res):
                layer_res.append(v)
            else:
                layer_res[idx] = max(layer_res[idx], v)
        return fn

    def rec_w12(_m, _inp, out):
        nonlocal max_w12
        v = float(out.detach().abs().max().item())
        if v > max_w12:
            max_w12 = v

    for idx, layer in enumerate(fm_fp32.m.layers):
        hooks.append(layer.register_forward_hook(rec_res(idx)))
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "w12"):
            hooks.append(layer.mlp.w12.register_forward_hook(rec_w12))

    # Run manual forward using PrunedFastV7 while also hooking norm/mlp outputs
    # Note: PrunedFastV7 loops over m.layers directly without calling layer.forward,
    # so measure directly via a clean helper pass!
    for h in hooks:
        h.remove()

    max_resid = 0.0
    max_w12 = 0.0
    layer_res = [0.0] * len(fm_fp32.m.layers)
    with torch.no_grad():
        for s in range(0, len(all_inp[0]), B):
            pieces, glob, ep_sq, hist, hist_mask, rep = slice_inp(all_inp, s, s + B)
            m = fm_fp32.m
            dt = fm_fp32.dtype
            x = m.piece(pieces).to(dt) + m.square.to(dt) + m.glob(glob.to(dt)).unsqueeze(1)
            ep = F.one_hot(ep_sq, 65)[:, :64].to(dt).unsqueeze(-1)
            x = x + ep * m.ep_mark.to(dt)
            if m.hist_piece is not None and fm_fp32.K > 0 and hist is not None:
                he = m.hist_piece(hist[:, :fm_fp32.K] + fm_fp32.hist_offs).to(dt)
                if hist_mask is not None:
                    he = he * hist_mask[:, :fm_fp32.K].to(dt).view(-1, fm_fp32.K, 1, 1)
                x = x + he.sum(dim=1)
            if m.rep_emb is not None and rep is not None:
                x = x + m.rep_emb(rep).to(dt).unsqueeze(1)
            los_flat = fm_fp32._los_fast(pieces)
            for idx, layer in enumerate(m.layers):
                h1 = layer.norm1(x).to(dt)
                x = x + fm_fp32._attn_core_fast(layer.attn, h1, m.agen, los_flat)
                h2 = layer.norm2(x).to(dt)
                if hasattr(layer.mlp, "w12"):
                    w12o = layer.mlp.w12(h2)
                    vw = float(w12o.abs().max().item())
                    if vw > max_w12:
                        max_w12 = vw
                x = x + layer.mlp(h2)
                vr = float(x.abs().max().item())
                if vr > layer_res[idx]:
                    layer_res[idx] = vr
                if vr > max_resid:
                    max_resid = vr
    return {
        "max_abs_resid": round(max_resid, 3),
        "max_abs_w12": round(max_w12, 3),
        "fp16_headroom_resid": round(65504.0 / max(max_resid, 1e-6), 1),
        "fp16_headroom_w12": round(65504.0 / max(max_w12, 1e-6), 1),
        "layer_max_resid": [round(v, 2) for v in layer_res],
    }


def stage_b_live_search(ckpt_path, fens, dev, n_pos=25, secs_per_pos=2.0):
    import chess
    import uci_gm
    from puct_rs import PuctRS
    from eval_graph import EvalStep

    os.environ["CM_FAST_V7"] = "bf16"
    os.environ["CM_RUST_CACHE"] = "1"
    model = uci_gm.load(ckpt_path, dev)

    # Monkeypatch EvalStep.run cleanly to time pack / gpu / unpack & bucket histogram
    orig_run = EvalStep.run
    stats = {"calls": 0, "sum_B": 0, "sum_n": 0, "buckets": {}, "pack_s": 0.0, "gpu_s": 0.0, "total_run_s": 0.0}

    def wrapped_run(self, keys, counts, codes, hist=None, rep=None):
        t0 = time.perf_counter()
        n = len(keys)
        B = self.B
        stats["calls"] += 1
        stats["sum_B"] += B
        stats["sum_n"] += n
        stats["buckets"][B] = stats["buckets"].get(B, 0) + 1
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        out = orig_run(self, keys, counts, codes, hist=hist, rep=rep)
        ev_e.record()
        torch.cuda.synchronize()
        stats["gpu_s"] += ev_s.elapsed_time(ev_e) / 1000.0
        stats["total_run_s"] += time.perf_counter() - t0
        return out

    EvalStep.run = wrapped_run
    try:
        eng = PuctRS(
            model, dev, syzygy=None, batch=64, reuse=False,
            compile="default", compile_buckets=(8, 16, 32, 64),
            nncache=1000000, sel_mult=4, leaf="wdl", q0="fpu", fpu=0.33,
            ptemp=1.0, contempt_dyn="0.00,0.25,-0.15,0.15", rep=2,
            proven=True, hist_cache_k=0, popp=1.5, smart=1.33,
        )
        eng.warmup()
        # Reset after warmup
        for k in ("calls", "sum_B", "sum_n"):
            stats[k] = 0
        stats["buckets"].clear()
        stats["gpu_s"] = 0.0
        stats["total_run_s"] = 0.0

        tot_evals = 0
        tot_visits = 0
        tot_wall = 0.0
        sel_s = gpu_prof_s = exp_s = 0.0
        for fen in fens[:n_pos]:
            b = chess.Board(fen)
            if b.is_game_over():
                continue
            if isinstance(getattr(eng, "prof", None), dict):
                for pk in list(eng.prof.keys()):
                    eng.prof[pk] = 0.0 if isinstance(eng.prof[pk], float) else 0
            e0 = eng.anchors
            t0 = time.perf_counter()
            eng.search(b, sims=1000000, deadline=time.time() + secs_per_pos)
            dt = time.perf_counter() - t0
            tot_wall += dt
            tot_evals += (eng.anchors - e0)
            tot_visits += eng.last_visits if hasattr(eng, "last_visits") else 0
            sel_s += eng.prof.get("select", 0.0)
            gpu_prof_s += eng.prof.get("gpu", 0.0)
            exp_s += eng.prof.get("expand", 0.0)
    finally:
        EvalStep.run = orig_run

    pad_waste = (stats["sum_B"] - stats["sum_n"]) / max(1, stats["sum_B"])
    host_share = max(0.0, (tot_wall - stats["gpu_s"]) / max(tot_wall, 1e-9))
    return {
        "n_pos": n_pos,
        "wall_s": round(tot_wall, 3),
        "evals": tot_evals,
        "live_evals_s": round(tot_evals / max(tot_wall, 1e-9), 1),
        "calls": stats["calls"],
        "mean_batch_n": round(stats["sum_n"] / max(1, stats["calls"]), 2),
        "padding_waste_frac": round(pad_waste, 4),
        "buckets": {str(k): v for k, v in sorted(stats["buckets"].items())},
        "gpu_event_s": round(stats["gpu_s"], 3),
        "gpu_share_frac": round(stats["gpu_s"] / max(tot_wall, 1e-9), 4),
        "host_share_frac": round(host_share, 4),
        "prof_select_s": round(sel_s, 3),
        "prof_gpu_s": round(gpu_prof_s, 3),
        "prof_expand_s": round(exp_s, 3),
        "G3_host_ge_10pct": host_share >= 0.10,
        "G4_pad_ge_15pct": pad_waste >= 0.15,
    }


def stage_c_module_profile(core_bf16, all_inp, dev, B=64):
    from fast_v7 import PrunedFastV7
    from torch.profiler import profile, ProfilerActivity, record_function

    class ProfiledFastV7(PrunedFastV7):
        def forward(self, pieces, glob, ep_sq, hist=None, hist_mask=None, rep=None):
            m = self.m
            with record_function("01_embed_hist"):
                x = m.piece(pieces).to(self.dtype) + m.square.to(self.dtype) + m.glob(glob.to(self.dtype)).unsqueeze(1)
                ep = F.one_hot(ep_sq, 65)[:, :64].to(self.dtype).unsqueeze(-1)
                x = x + ep * m.ep_mark.to(self.dtype)
                if m.hist_piece is not None and self.K > 0 and hist is not None:
                    he = m.hist_piece(hist[:, :self.K] + self.hist_offs).to(self.dtype)
                    if hist_mask is not None:
                        he = he * hist_mask[:, :self.K].to(self.dtype).view(-1, self.K, 1, 1)
                    x = x + he.sum(dim=1)
                if m.rep_emb is not None and rep is not None:
                    x = x + m.rep_emb(rep).to(self.dtype).unsqueeze(1)
            with record_function("02_los_fast"):
                los_flat = self._los_fast(pieces)
            for layer in m.layers:
                with record_function("03_norm1"):
                    h1 = layer.norm1(x).to(self.dtype)
                attn = layer.attn
                B_, L, D = h1.shape
                with record_function("04_qkv"):
                    qkv = attn.qkv(h1).reshape(B_, L, 3, attn.h, attn.dh)
                    q = qkv[:, :, 0].transpose(1, 2)
                    k = qkv[:, :, 1].transpose(1, 2)
                    v = qkv[:, :, 2].transpose(1, 2)
                with record_function("05_qknorm_nla"):
                    if attn.q_norm is not None:
                        q = attn.q_norm(q).to(v.dtype)
                        k = attn.k_norm(k).to(v.dtype)
                    if attn.nla:
                        act = F.mish if attn.nla_mish else F.silu
                        q, k, v = act(q), act(k), act(v)
                with record_function("06_smolgen_mlp"):
                    g = attn.n1(F.silu(attn.g1(attn.compress(h1).reshape(B_, -1))))
                    g = attn.n2(F.silu(attn.g2(g))).reshape(B_, attn.h, attn.d_g)
                with record_function("07_agen"):
                    b_smol = m.agen(g).reshape(B_, attn.h, 64, 64)
                with record_function("08_los_bias_add"):
                    b_los = torch.matmul(attn.los_w.to(los_flat.dtype), los_flat).reshape(B_, attn.h, 64, 64)
                    b = (b_smol + b_los + attn.static.to(los_flat.dtype)).to(q.dtype)
                with record_function("09_sdpa"):
                    o = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
                with record_function("10_out_proj"):
                    x = x + attn.out_proj(o.transpose(1, 2).reshape(B_, L, D))
                with record_function("11_norm2"):
                    h2 = layer.norm2(x).to(self.dtype)
                with record_function("12_mlp_swiglu"):
                    x = x + layer.mlp(h2)
            with record_function("13_heads"):
                h = m.norm(x).to(self.dtype)
                vfeat = m.val_stem(h)
                pol = m.policy(h)
                wdl = m.wdl_head(vfeat)
            return pol, wdl

    pfm = ProfiledFastV7(core_bf16, dtype=torch.bfloat16).to(dev).eval()
    sample = slice_inp(all_inp, 0, B)
    with torch.no_grad():
        for _ in range(5):
            pfm(*sample)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
            for _ in range(10):
                pfm(*sample)
            torch.cuda.synchronize()

    eager_rows = {}
    for ev in prof.key_averages():
        if re.match(r"^\d\d_", ev.key):
            cuda_ms = getattr(ev, "device_time_total", getattr(ev, "cuda_time_total", 0.0)) / 1000.0 / 10.0
            eager_rows[ev.key] = round(cuda_ms, 3)
    tot_eager = sum(eager_rows.values()) or 1.0
    eager_pct = {k: round(100.0 * v / tot_eager, 1) for k, v in sorted(eager_rows.items())}

    # Compiled kernel-category breakdown
    fm = PrunedFastV7(core_bf16, dtype=torch.bfloat16).to(dev).eval()
    cfm = torch.compile(fm, mode="default", dynamic=False)
    with torch.no_grad():
        for _ in range(5):
            cfm(*sample)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof_c:
            for _ in range(10):
                cfm(*sample)
            torch.cuda.synchronize()

    cats = {"gemm": 0.0, "sdpa_fmha": 0.0, "triton": 0.0, "other": 0.0}
    for ev in prof_c.key_averages():
        ct = getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0)) / 1000.0 / 10.0
        if ct <= 0:
            continue
        k = ev.key.lower()
        if "fmha" in k or "flash" in k or "efficient_attention" in k or "sdpa" in k:
            cats["sdpa_fmha"] += ct
        elif "gemm" in k or "cutlass" in k or "cublas" in k or "nvjet" in k or "ampere_" in k or "sm80_" in k or "sm90_" in k:
            cats["gemm"] += ct
        elif "triton" in k:
            cats["triton"] += ct
        else:
            cats["other"] += ct
    tot_c = sum(cats.values()) or 1.0
    cats_out = {k: {"ms": round(v, 3), "pct": round(100.0 * v / tot_c, 1)} for k, v in cats.items()}

    attn_bias_pct = sum(eager_pct.get(k, 0.0) for k in ("06_smolgen_mlp", "07_agen", "08_los_bias_add", "09_sdpa"))
    return {
        "eager_ms": eager_rows,
        "eager_pct": eager_pct,
        "eager_sum_ms": round(tot_eager, 3),
        "eager_attn_smolgen_bias_pct": round(attn_bias_pct, 1),
        "compiled_cats": cats_out,
        "compiled_sum_ms": round(tot_c, 3),
        "G2_attn_bias_ge_25pct": attn_bias_pct >= 25.0,
    }


def bench_graph_fn(fn, all_inp, B, ref_pol, ref_wdl, gpu_peak_tf, iters=150):
    n_tot = len(all_inp[0])
    pols, wdls = [], []
    with torch.no_grad():
        for s in range(0, n_tot, B):
            e = min(s + B, n_tot)
            if e - s < B:
                # pad last batch cleanly
                pad = B - (e - s)
                sl = tuple(torch.cat([t[s:e], t[:pad]], dim=0).contiguous() for t in all_inp)
                p, w = fn(*sl)
                pols.append(p[: e - s].detach().clone())
                wdls.append(w[: e - s].detach().clone())
            else:
                p, w = fn(*slice_inp(all_inp, s, e))
                pols.append(p.detach().clone())
                wdls.append(w.detach().clone())
    acc = compare_ref(ref_pol, ref_wdl, torch.cat(pols, 0), torch.cat(wdls, 0))

    buf = tuple(t.clone() for t in slice_inp(all_inp, 0, B))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(5):
            fn(*buf)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        _out = fn(*buf)

    for _ in range(15):
        g.replay()
    torch.cuda.synchronize()
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    for _ in range(iters):
        g.replay()
    ev_e.record()
    torch.cuda.synchronize()
    dt = ev_s.elapsed_time(ev_e) / 1000.0
    eps = (iters * B) / dt
    tf = (eps * GFLOP_PER_POS) / 1000.0
    return {
        "evals_s": round(eps, 1),
        "ms_per_batch": round(1000.0 * dt / iters, 3),
        "tflops": round(tf, 1),
        "mfu_pct": round(100.0 * tf / gpu_peak_tf, 1),
        **acc,
    }


def stage_d_matrix(ckpt_path, all_inp, dev, batch_sizes, modes, compiled_list):
    import uci_gm
    from fast_v7 import PrunedFastV7

    gpu_name = torch.cuda.get_device_name(dev)
    peak_tf = peak_tflops_bf16(gpu_name)

    # Exact fp32 reference + fp16 headroom
    m_fp32 = uci_gm.load(ckpt_path, dev).float().eval()
    fm_fp32 = PrunedFastV7(m_fp32, dtype=torch.float32).to(dev).eval()
    ref_pols, ref_wdls = [], []
    with torch.no_grad():
        for s in range(0, len(all_inp[0]), 64):
            p, w = fm_fp32(*slice_inp(all_inp, s, s + 64))
            ref_pols.append(p.detach().clone())
            ref_wdls.append(w.detach().clone())
    ref_pol = torch.cat(ref_pols, 0)
    ref_wdl = torch.cat(ref_wdls, 0)
    headroom = measure_fp16_headroom(fm_fp32, all_inp, B=64)
    del m_fp32, fm_fp32
    torch.cuda.empty_cache()

    has_fp16acc = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
    results = {"headroom": headroom, "peak_bf16_tflops": peak_tf, "matrix": {}}

    for prec in modes:
        if prec == "fp16acc" and not has_fp16acc:
            results["matrix"][prec] = {"skipped": "torch lacks allow_fp16_accumulation (<2.7)"}
            continue
        if has_fp16acc:
            torch.backends.cuda.matmul.allow_fp16_accumulation = (prec == "fp16acc")
        dtype = torch.bfloat16 if prec == "bf16" else torch.float16
        m = uci_gm.load(ckpt_path, dev).to(device=dev, dtype=dtype).eval()
        fm = PrunedFastV7(m, dtype=dtype).to(dev).eval()
        results["matrix"][prec] = {}
        for comp_mode in compiled_list:
            results["matrix"][prec][comp_mode] = {}
            for B in batch_sizes:
                if comp_mode == "max-autotune" and B != 64:
                    continue
                if comp_mode == "eager":
                    fn = fm
                else:
                    torch._dynamo.reset()
                    fn = torch.compile(fm, mode=comp_mode, dynamic=False)
                try:
                    res = bench_graph_fn(fn, all_inp, B, ref_pol, ref_wdl, peak_tf)
                    results["matrix"][prec][comp_mode][str(B)] = res
                    print(f"  [D] {prec:7s} {comp_mode:12s} B={B:3d} -> {res['evals_s']:7.1f} evals/s ({res['ms_per_batch']:6.3f} ms, MFU={res['mfu_pct']:4.1f}%) | top1={res['top1_agree']} q_mae={res['q_mae']} nan={res['nonfinite']}", flush=True)
                except Exception as e:
                    results["matrix"][prec][comp_mode][str(B)] = {"error": f"{type(e).__name__}: {e}"}
                    print(f"  [D] {prec:7s} {comp_mode:12s} B={B:3d} -> ERROR {type(e).__name__}: {e}", flush=True)
        del m, fm
        torch.cuda.empty_cache()

    if has_fp16acc:
        torch.backends.cuda.matmul.allow_fp16_accumulation = False

    # Evaluate Gate G1 if both bf16 and fp16acc ran at B=64
    bf_ref = results["matrix"].get("bf16", {}).get("default", {}).get("64") or results["matrix"].get("bf16", {}).get("eager", {}).get("64")
    f16_cand = results["matrix"].get("fp16acc", {}).get("default", {}).get("64") or results["matrix"].get("fp16acc", {}).get("eager", {}).get("64")
    if isinstance(bf_ref, dict) and isinstance(f16_cand, dict) and "top1_agree" in bf_ref and "top1_agree" in f16_cand:
        g1 = (
            f16_cand["top1_agree"] >= bf_ref["top1_agree"]
            and f16_cand["q_mae"] <= bf_ref["q_mae"]
            and f16_cand["nonfinite"] == 0
            and headroom["fp16_headroom_resid"] >= 4.0
        )
        results["G1_fp16acc_pass"] = g1
    return results


def cpu_smoke():
    """Verify PrunedFastV7 fp32/fp16/bf16 equivalence & headroom helper on CPU with tiny MambaGM."""
    from model import MambaGM, GMConfig
    from fast_v7 import PrunedFastV7

    cfg = GMConfig(
        d_model=64, n_layer=2, attn_layers="all", attn_heads=4, mlp_mult=1.5,
        los_bias=True, no_film=True, nla=True, qk_norm=True, spatial_value=True,
        soft_pol=True, hist_k=8, mlh=True, aux_heads="qst,opp,wdl,err",
    )
    m = MambaGM(cfg).eval()
    B = 4
    pieces = torch.randint(0, 13, (B, 64), dtype=torch.long)
    glob = torch.zeros(B, 15, dtype=torch.float32)
    ep = torch.full((B,), 64, dtype=torch.long)
    hist = torch.randint(0, 13, (B, 7, 64), dtype=torch.long)
    hmask = torch.ones(B, 7, dtype=torch.bool)
    rep = torch.zeros(B, dtype=torch.long)
    inp = (pieces, glob, ep, hist, hmask, rep)

    with torch.no_grad():
        out_full = m(pieces, glob, ep, hist=hist, hist_mask=hmask, rep=rep, extras=True)
        ref_pol, ref_wdl = out_full["pol"], out_full["wdl"]
        fm32 = PrunedFastV7(copy.deepcopy(m).float().eval(), dtype=torch.float32).eval()
        p32, w32 = fm32(*inp)
        max_diff = max(float((p32 - ref_pol).abs().max()), float((w32 - ref_wdl).abs().max()))
        assert max_diff < 1e-5, f"PrunedFastV7 fp32 mismatch: {max_diff}"

        hr = measure_fp16_headroom(fm32, inp, B=2)
        fm16 = PrunedFastV7(copy.deepcopy(m).half().eval(), dtype=torch.float16).eval()
        p16, w16 = fm16(*inp)
        acc16 = compare_ref(p32, w32, p16, w16)
        assert acc16["nonfinite"] == 0, f"fp16 nonfinite: {acc16}"

    print(f"CPU_SMOKE_PASS: fp32_diff={max_diff:.2e} headroom={hr['fp16_headroom_resid']}x fp16_acc={acc16}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--rl", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--stages", default="A,B,C,D")
    ap.add_argument("--only-b", default="16,32,48,64,96,128,256")
    ap.add_argument("--modes", default="bf16,fp16,fp16acc")
    ap.add_argument("--compiles", default="eager,default,max-autotune")
    ap.add_argument("--live-pos", type=int, default=25)
    ap.add_argument("--live-secs", type=float, default=2.0)
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--local", action="store_true", help="Desktop RTX 4080 mode (skips compile on Windows)")
    a = ap.parse_args()

    if a.cpu_smoke:
        cpu_smoke()
        return

    stages = {s.strip().upper() for s in a.stages.split(",") if s.strip()}
    dev = torch.device("cuda")
    report = {"tag": os.path.basename(a.ckpt), "stages": sorted(stages)}

    if "A" in stages:
        print("=== STAGE A: Environment & SDPA Probe ===", flush=True)
        report["A_env"] = stage_a_env()
        print(json.dumps(report["A_env"], indent=2), flush=True)

    all_inp, fens = load_real_inputs(a.rl, dev, n_pos=256)

    if "B" in stages:
        print("=== STAGE B: Live v11s10 Search Split ===", flush=True)
        report["B_live"] = stage_b_live_search(a.ckpt, fens, dev, n_pos=a.live_pos, secs_per_pos=a.live_secs)
        print(json.dumps(report["B_live"], indent=2), flush=True)

    if "C" in stages:
        print("=== STAGE C: Per-Module GPU Breakdown (B=64) ===", flush=True)
        import uci_gm
        m_bf = uci_gm.load(a.ckpt, dev).to(device=dev, dtype=torch.bfloat16).eval()
        report["C_profile"] = stage_c_module_profile(m_bf, all_inp, dev, B=64)
        print(json.dumps(report["C_profile"], indent=2), flush=True)
        del m_bf
        torch.cuda.empty_cache()

    if "D" in stages:
        print("=== STAGE D: Forward Matrix & FP16 Fidelity/Headroom ===", flush=True)
        bs = [int(x) for x in a.only_b.split(",") if x.strip()]
        modes = [x.strip() for x in a.modes.split(",") if x.strip()]
        comps = ["eager"] if (a.local and os.name == "nt") else [x.strip() for x in a.compiles.split(",") if x.strip()]
        report["D_matrix"] = stage_d_matrix(a.ckpt, all_inp, dev, bs, modes, comps)
        print("Headroom:", json.dumps(report["D_matrix"]["headroom"]), flush=True)
        if "G1_fp16acc_pass" in report["D_matrix"]:
            print("G1_fp16acc_pass:", report["D_matrix"]["G1_fp16acc_pass"], flush=True)

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
        print("WROTE:", a.out, flush=True)


if __name__ == "__main__":
    main()

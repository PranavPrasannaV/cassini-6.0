"""Pillar 1 H100 Inference Speed X-Ray (r5) for v7/ema1000000.pt (1024x15, 191M).

Benchmarks:
  1. fp8_trunk_pc_b64/128 : Per-channel weight + static act FP8 (qkv/out_proj/w12/w3) + compile(default, dynamic=False)
  2. trt11_fp16_b64/128   : Native TensorRT 11.5 strongly-typed FP16 (direct + CUDAGraph)
  3. trt11_bf16_b64/128   : Native TensorRT 11.5 strongly-typed BF16 (direct + CUDAGraph)
  4. trt11_fp8_qdq_b64/128: Native TensorRT 11.5 strongly-typed FP8 Q/DQ (ONNX opset 21 FLOAT8E4M3FN)
"""
import argparse, copy, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from loader import decode_board  # noqa: E402
from chessbench_map import board_key  # noqa: E402


class PrunedFastV7(nn.Module):
    """Pruned inference-only wrapper around MambaGM v7 (policy + wdl ONLY, compute-dtype los_w matmul)."""

    def __init__(self, m, dtype=torch.bfloat16, onnx_mode=False):
        super().__init__()
        self.m = m
        self.dtype = dtype
        self.onnx_mode = onnx_mode
        self.register_buffer("los_tbl", m.los_tbl.clone())
        self.register_buffer("los_E", m.los_E.to(dtype).clone())
        K = max(0, getattr(m.cfg, "hist_k", 0) - 1)
        self.K = K
        if K > 0:
            self.register_buffer("hist_offs", torch.arange(K, dtype=torch.long).view(1, K, 1) * 13)

    def _los_fast(self, pieces):
        occ = (pieces != 0).to(self.dtype)
        o = torch.cat([occ, torch.ones_like(occ[:, :1])], dim=1)[:, self.los_tbl].permute(0, 2, 1, 3)
        if self.onnx_mode:
            e = 1.0 - o
            cols = [torch.ones_like(e[..., :1])]
            cur = e[..., :1]
            for k in range(1, 7):
                cols.append(cur)
                if k < 6:
                    cur = cur * e[..., k:k + 1]
            vis = torch.cat(cols, dim=-1)
        else:
            empty = torch.cumprod(1.0 - o, dim=-1)
            vis = torch.cat([torch.ones_like(empty[..., :1]), empty[..., :-1]], dim=-1)
        vv = torch.cat([vis, vis * o], dim=1)
        B = pieces.shape[0]
        vv_t = vv.permute(1, 2, 0, 3)
        res = torch.matmul(vv_t, self.los_E)
        return res.permute(2, 0, 1, 3).reshape(B, 16, 4096)

    def _rms(self, norm, x):
        if self.onnx_mode:
            xf = x.float()
            var = xf.pow(2).mean(dim=-1, keepdim=True)
            return (xf * torch.rsqrt(var + norm.eps)).to(self.dtype) * norm.weight.to(self.dtype)
        return norm(x).to(self.dtype)

    def _attn_core_fast(self, attn, h, agen, los_flat):
        B, L, D = h.shape
        qkv = attn.qkv(h).reshape(B, L, 3, attn.h, attn.dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if attn.q_norm is not None:
            q = self._rms(attn.q_norm, q).to(v.dtype)
            k = self._rms(attn.k_norm, k).to(v.dtype)
        if attn.nla:
            act = F.mish if attn.nla_mish else F.silu
            q, k, v = act(q), act(k), act(v)
        g = attn.n1(F.silu(attn.g1(attn.compress(h).reshape(B, -1))))
        g = attn.n2(F.silu(attn.g2(g))).reshape(B, attn.h, attn.d_g)
        b_smol = agen(g).reshape(B, attn.h, 64, 64)
        b_los = torch.matmul(attn.los_w.to(los_flat.dtype), los_flat).reshape(B, attn.h, 64, 64)
        b = (b_smol + b_los + attn.static.to(los_flat.dtype)).to(q.dtype)
        if self.onnx_mode:
            scale = 1.0 / (attn.dh ** 0.5)
            att = torch.matmul(q, k.transpose(-2, -1)) * scale + b
            att = F.softmax(att.float(), dim=-1).to(q.dtype)
            o = torch.matmul(att, v)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
        return attn.out_proj(o.transpose(1, 2).reshape(B, L, D))

    def forward(self, pieces, glob, ep_sq, hist, hist_mask, rep):
        m = self.m
        x = m.piece(pieces).to(self.dtype) + m.square.to(self.dtype) + m.glob(glob.to(self.dtype)).unsqueeze(1)
        ep = F.one_hot(ep_sq, 65)[:, :64].to(self.dtype).unsqueeze(-1)
        x = x + ep * m.ep_mark.to(self.dtype)
        if m.hist_piece is not None and self.K > 0:
            he = m.hist_piece(hist[:, :self.K] + self.hist_offs).to(self.dtype)
            he = he * hist_mask[:, :self.K].to(self.dtype).view(-1, self.K, 1, 1)
            x = x + he.sum(dim=1)
        if m.rep_emb is not None:
            x = x + m.rep_emb(rep).to(self.dtype).unsqueeze(1)
        los_flat = self._los_fast(pieces)
        for layer in m.layers:
            h1 = self._rms(layer.norm1, x)
            x = x + self._attn_core_fast(layer.attn, h1, m.agen, los_flat)
            h2 = self._rms(layer.norm2, x)
            x = x + layer.mlp(h2)
        h = self._rms(m.norm, x)
        vfeat = m.val_stem(h)
        pol = m.policy(h)
        wdl = m.wdl_head(vfeat)
        return pol.float(), wdl.float()


class StaticFP8Linear(nn.Module):
    """Calibrated static-scale FP8 (e4m3) linear using H100 SM90 torch._scaled_mm (supports per-channel weights!)."""

    def __init__(self, lin: nn.Linear, act_amax: float, per_channel: bool = False):
        super().__init__()
        w = lin.weight.data.float()
        if per_channel:
            sw = (w.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-12)
            self.register_buffer("wq_rm", (w / sw).to(torch.float8_e4m3fn).contiguous())
            self.register_buffer("sw", sw.reshape(1, -1).float().contiguous())
            self.use_fast_accum = False  # rowwise scaled_mm uses default accum
        else:
            sw = (w.abs().amax() / 448.0).clamp(min=1e-12)
            self.register_buffer("wq_rm", (w / sw).to(torch.float8_e4m3fn).contiguous())
            self.register_buffer("sw", sw.reshape(1).float())
            self.use_fast_accum = True
        self.per_channel = per_channel
        sx = max(float(act_amax) / 448.0, 1e-6)
        self.register_buffer("sx", torch.tensor([sx], dtype=torch.float32))
        self.register_buffer("inv_sx", torch.tensor([1.0 / sx], dtype=torch.bfloat16))
        self.register_buffer("b", None if lin.bias is None else lin.bias.data.to(torch.bfloat16))
        self.out_features = lin.out_features

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        xq = (x2 * self.inv_sx).to(torch.float8_e4m3fn)
        if self.per_channel:
            sa = self.sx.expand(x2.shape[0], 1).contiguous()
            y = torch._scaled_mm(xq, self.wq_rm.t(), scale_a=sa, scale_b=self.sw,
                                 out_dtype=torch.bfloat16, use_fast_accum=True)
        else:
            y = torch._scaled_mm(xq, self.wq_rm.t(), scale_a=self.sx, scale_b=self.sw,
                                 out_dtype=torch.bfloat16, use_fast_accum=True)
        if self.b is not None:
            y = y + self.b
        return y.reshape(*shp[:-1], self.out_features)


def calibrate_amaxes(fast_mod, calib_inputs, target_names):
    amaxes = {}
    hooks = []

    def make_hook(key):
        def fn(_mod, inp, _out):
            v = float(inp[0].detach().abs().amax().item())
            amaxes[key] = max(amaxes.get(key, 0.0), v)
        return fn

    for name, mod in fast_mod.named_modules():
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in target_names:
            hooks.append(mod.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        for inp in calib_inputs:
            fast_mod(*inp)
    for h in hooks:
        h.remove()
    return amaxes


def make_static_fp8(fast_mod, calib_inputs, target_names, per_channel=False):
    m = copy.deepcopy(fast_mod)
    amaxes = calibrate_amaxes(m, calib_inputs, target_names)
    replaced = 0
    for name, mod in list(m.named_modules()):
        if name in amaxes:
            parent_name, attr = name.rsplit(".", 1)
            parent = m.get_submodule(parent_name)
            setattr(parent, attr, StaticFP8Linear(mod, amaxes[name], per_channel=per_channel).to(mod.weight.device))
            replaced += 1
    print(f"  [StaticFP8] replaced {replaced} layers (targets={target_names}, per_ch={per_channel})", flush=True)
    return m


def load_real_inputs(rl_path, dev, n_pos=256):
    d = json.load(open(rl_path, encoding="utf-8"))
    fens = [p["fen"] for p in d["positions"][:n_pos]]
    boards = torch.from_numpy(np.stack([np.frombuffer(board_key(f), np.uint8).copy() for f in fens])).to(dev)
    pieces, glob, ep = decode_board(boards)
    hist = torch.zeros((len(fens), 7, 64), dtype=torch.long, device=dev)
    hmask = torch.zeros((len(fens), 7), dtype=torch.bool, device=dev)
    rep = torch.zeros(len(fens), dtype=torch.long, device=dev)
    return (pieces, glob, ep, hist, hmask, rep)


def slice_inp(all_inp, s, e):
    return tuple(t[s:e].contiguous() for t in all_inp)


def compare_ref(ref_pol, ref_wdl, pol, wdl):
    rp = ref_pol.float(); pp = pol.float()
    rw = ref_wdl.float().softmax(-1); pw = wdl.float().softmax(-1)
    rv = rw[:, 0] - rw[:, 2]; pv = pw[:, 0] - pw[:, 2]
    top1 = float((rp.argmax(-1) == pp.argmax(-1)).float().mean().item())
    v_mae = float((rv - pv).abs().mean().item())
    v_max = float((rv - pv).abs().max().item())
    return {"top1_agree": round(top1, 4), "q_mae": round(v_mae, 5), "q_max": round(v_max, 4)}


def bench_cudagraph(fn, sample_inp, all_inp, B, ref_pol, ref_wdl, iters=200):
    pols, wdls = [], []
    with torch.no_grad():
        for s in range(0, 256, B):
            p, w = fn(*slice_inp(all_inp, s, s + B))
            pols.append(p.detach().clone()); wdls.append(w.detach().clone())
    acc = compare_ref(ref_pol, ref_wdl, torch.cat(pols, 0), torch.cat(wdls, 0))

    buf = tuple(t.clone() for t in sample_inp)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(5):
            fn(*buf)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        _out = fn(*buf)

    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    eps = (iters * B) / dt
    return {"evals_s": round(eps, 1), "ms_per_batch": round(1000.0 * dt / iters, 3), **acc}


def insert_fp8_qdq_onnx(in_onnx, out_onnx, act_scales):
    """Add ONNX opset 21 FLOAT8E4M3FN QuantizeLinear/DequantizeLinear around big MatMul/Gemm trunk weights."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    model = onnx.load(in_onnx)
    for imp in model.opset_import:
        if imp.domain in ("", "ai.onnx"):
            imp.version = max(imp.version, 21)
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    new_nodes = []
    qdq_count = 0

    for node in g.node:
        if node.op_type in ("MatMul", "Gemm") and len(node.input) >= 2 and node.input[1] in inits:
            wt = inits[node.input[1]]
            w_arr = numpy_helper.to_array(wt).astype(np.float32)
            if w_arr.ndim == 2 and min(w_arr.shape) >= 256 and max(w_arr.shape) >= 1024:
                tag = f"fp8_{qdq_count}"
                qdq_count += 1
                sw = np.float32(max(float(np.abs(w_arr).max()) / 448.0, 1e-12))
                ax = 6.0
                for k, v in act_scales.items():
                    if any(part in node.input[1] for part in k.split(".")[-2:]):
                        ax = max(ax, v)
                sx = np.float32(max(ax / 448.0, 1e-6))
                zp_t = helper.make_tensor(f"{tag}_zp", TensorProto.FLOAT8E4M3FN, [], b"\x00", raw=True)
                if wt.data_type == TensorProto.FLOAT16:
                    sx_t = helper.make_tensor(f"{tag}_sx", TensorProto.FLOAT16, [], np.array([sx], dtype=np.float16).tobytes(), raw=True)
                    sw_t = helper.make_tensor(f"{tag}_sw", TensorProto.FLOAT16, [], np.array([sw], dtype=np.float16).tobytes(), raw=True)
                else:
                    sx_t = helper.make_tensor(f"{tag}_sx", TensorProto.FLOAT, [], [float(sx)])
                    sw_t = helper.make_tensor(f"{tag}_sw", TensorProto.FLOAT, [], [float(sw)])
                g.initializer.extend([zp_t, sx_t, sw_t])

                x_in, w_in = node.input[0], node.input[1]
                new_nodes.extend([
                    helper.make_node("QuantizeLinear", [x_in, f"{tag}_sx", f"{tag}_zp"], [f"{tag}_xq"]),
                    helper.make_node("DequantizeLinear", [f"{tag}_xq", f"{tag}_sx", f"{tag}_zp"], [f"{tag}_xdq"]),
                    helper.make_node("QuantizeLinear", [w_in, f"{tag}_sw", f"{tag}_zp"], [f"{tag}_wq"]),
                    helper.make_node("DequantizeLinear", [f"{tag}_wq", f"{tag}_sw", f"{tag}_zp"], [f"{tag}_wdq"]),
                ])
                node.input[0] = f"{tag}_xdq"
                node.input[1] = f"{tag}_wdq"
        new_nodes.append(node)

    del g.node[:]
    g.node.extend(new_nodes)
    onnx.save(model, out_onnx)
    print(f"  [ONNX FP8 Q/DQ] inserted {qdq_count} FP8 Q/DQ MatMul/Gemm pairs -> {out_onnx}", flush=True)


def bench_trt_strong(ckpt, all_inp, B, mode, ref_pol, ref_wdl, dev, act_scales=None, iters=200):
    import tensorrt as trt
    onnx_path = f"/tmp/v7_strong_{mode}_b{B}.onnx"
    sample = slice_inp(all_inp, 0, B)
    exp_dtype = torch.float16 if mode in ("fp16", "fp8_qdq") else torch.bfloat16

    base_onnx = f"/tmp/v7_strong_{'fp16' if mode in ('fp16', 'fp8_qdq') else 'bf16'}_b{B}.onnx"
    if not os.path.exists(base_onnx):
        m_raw = load(ckpt, dev).to(exp_dtype).eval()
        m_exp = PrunedFastV7(m_raw, dtype=exp_dtype, onnx_mode=True).to(dev).eval()
        with torch.no_grad():
            torch.onnx.export(
                m_exp, sample, base_onnx,
                input_names=["pieces", "glob", "ep_sq", "hist", "hist_mask", "rep"],
                output_names=["pol", "wdl"],
                opset_version=19, do_constant_folding=True, dynamo=False,
            )
        del m_raw, m_exp; torch.cuda.empty_cache()

    if mode == "fp8_qdq":
        insert_fp8_qdq_onnx(base_onnx, onnx_path, act_scales or {})
    else:
        onnx_path = base_onnx

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    assert parser.parse_from_file(onnx_path), [parser.get_error(i) for i in range(parser.num_errors)]
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    t_b = time.time()
    ser = builder.build_serialized_network(network, cfg)
    assert ser is not None, f"TRT 11 build failed for {mode} B={B}"
    print(f"  [TRT11 {mode} B={B}] built engine in {time.time() - t_b:.1f}s ({ser.nbytes/1e6:.1f} MB)", flush=True)
    rt = trt.Runtime(logger)
    eng = rt.deserialize_cuda_engine(ser)
    ctx = eng.create_execution_context()

    in_names = ["pieces", "glob", "ep_sq", "hist", "hist_mask", "rep"]
    out_pol = torch.empty((B, 4168), dtype=torch.float32, device="cuda")
    out_wdl = torch.empty((B, 3), dtype=torch.float32, device="cuda")

    def cast_for_trt(name, ten):
        dt = trt.nptype(eng.get_tensor_dtype(name))
        if dt == np.int32 and ten.dtype != torch.int32: return ten.to(torch.int32).contiguous()
        if dt == np.int64 and ten.dtype != torch.int64: return ten.to(torch.int64).contiguous()
        if dt == np.bool_ and ten.dtype != torch.bool: return ten.to(torch.bool).contiguous()
        if dt == np.float16 and ten.dtype != torch.float16: return ten.to(torch.float16).contiguous()
        if dt == np.float32 and ten.dtype != torch.float32: return ten.to(torch.float32).contiguous()
        return ten.contiguous()

    def run_once(inp_t):
        kept = []
        for name, ten in zip(in_names, inp_t):
            tc = cast_for_trt(name, ten)
            kept.append(tc)
            ctx.set_tensor_address(name, int(tc.data_ptr()))
        ctx.set_tensor_address("pol", int(out_pol.data_ptr()))
        ctx.set_tensor_address("wdl", int(out_wdl.data_ptr()))
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return out_pol, out_wdl, kept

    pols, wdls = [], []
    for s in range(0, 256, B):
        p, w, _kept = run_once(slice_inp(all_inp, s, s + B))
        torch.cuda.synchronize()
        pols.append(p.clone()); wdls.append(w.clone())
    acc = compare_ref(ref_pol, ref_wdl, torch.cat(pols, 0), torch.cat(wdls, 0))

    fixed = [cast_for_trt(n, t) for n, t in zip(in_names, sample)]
    for name, tc in zip(in_names, fixed):
        ctx.set_tensor_address(name, int(tc.data_ptr()))
    ctx.set_tensor_address("pol", int(out_pol.data_ptr()))
    ctx.set_tensor_address("wdl", int(out_wdl.data_ptr()))

    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(20):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    eps = (iters * B) / dt

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(5):
            ctx.execute_async_v3(side.cuda_stream)
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    dt_g = time.perf_counter() - t1
    eps_g = (iters * B) / dt_g

    return {"evals_s": round(eps, 1), "evals_s_graph": round(eps_g, 1),
            "ms_per_batch": round(1000.0 * dt_g / iters, 3), **acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    import tensorrt as trt
    print(f"GPU: {gpu} (SM {cc[0]}{cc[1]}), torch={torch.__version__}, TRT={trt.__version__}", flush=True)

    all_inp = load_real_inputs(a.rl, dev, n_pos=256)
    base_m = load(a.ckpt, dev).to(torch.bfloat16).eval()
    base_m.emit_draw = True
    ref_pols, ref_wdls = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, 256, 64):
            pi, gl, ep, hi, hm, rp = slice_inp(all_inp, s, s + 64)
            pol, _, _, wdl = base_m(pi, gl, ep, hist=hi, hist_mask=hm, rep=rp)
            ref_pols.append(pol.detach().clone()); ref_wdls.append(wdl.detach().clone())
    ref_pol = torch.cat(ref_pols, 0); ref_wdl = torch.cat(ref_wdls, 0)
    del base_m; torch.cuda.empty_cache()

    results = {"gpu": gpu, "sm": f"{cc[0]}{cc[1]}", "torch": torch.__version__, "trt": trt.__version__, "benchmarks": {}}
    calib = [slice_inp(all_inp, s, s + 64) for s in range(0, 256, 64)]
    act_scales = {}

    if cc[0] >= 9:
        m3 = load(a.ckpt, dev).to(torch.bfloat16).eval()
        fm3 = PrunedFastV7(m3, dtype=torch.bfloat16, onnx_mode=False).to(dev).eval()
        act_scales = calibrate_amaxes(fm3, calib, ("qkv", "out_proj", "w12", "w3", "g1", "g2", "agen"))

        # Per-channel weight FP8 for high fidelity!
        fp8_pc = make_static_fp8(fm3, calib, ("qkv", "out_proj", "w12", "w3"), per_channel=True).eval()
        for B in (64, 128):
            try:
                c = torch.compile(fp8_pc, mode="default", dynamic=False)
                r = bench_cudagraph(c, slice_inp(all_inp, 0, B), all_inp, B, ref_pol, ref_wdl)
                results["benchmarks"][f"fp8_trunk_pc_b{B}"] = r
                print(f"  fp8_trunk_pc_b{B:<3}: {r}", flush=True)
                del c; torch.cuda.empty_cache()
            except Exception as e:
                print(f"  fp8_trunk_pc_b{B} FAILED: {e}", flush=True)
        del fp8_pc, m3, fm3; torch.cuda.empty_cache()

    # Native TensorRT 11.5 Strongly-Typed FP16, BF16, and FP8-QDQ
    for mode in ("fp16", "bf16", "fp8_qdq"):
        for B in (64, 128):
            try:
                r = bench_trt_strong(a.ckpt, all_inp, B, mode, ref_pol, ref_wdl, dev, act_scales=act_scales)
                results["benchmarks"][f"trt11_{mode}_b{B}"] = r
                print(f"  trt11_{mode}_b{B:<3}: {r}", flush=True)
            except Exception as e:
                import traceback
                print(f"  trt11_{mode}_b{B} FAILED: {e}", flush=True)
                traceback.print_exc()

    json.dump(results, open(a.out, "w"), indent=2)
    print("\nSaved trt_bench r5 results to", a.out, flush=True)


if __name__ == "__main__":
    main()

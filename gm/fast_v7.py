"""Opt-in fast inference wrapper for MambaGM v7-family models (CM_FAST_V7=bf16|fp8pc|fp8|fp32).

1. PrunedFastV7: computes ONLY trunk + policy + wdl (skips qhead, value, mlh, qst, opp, err, soft_pol),
   keeps los_templates and los_w matmul in compute dtype (eliminating ~6 GB/batch FP32 traffic).
   Verified 0.00e+00 max diff vs MambaGM forward in float32, and 1.0000 top-1 agree (q_mae 0.0006) in bf16.
2. StaticFP8Linear (H100 SM90+): calibrated static-scale FP8 (e4m3) torch._scaled_mm on trunk linears
   (qkv, out_proj, w12, w3; smolgen stays BF16). Zero dynamic amax reduction per call!
   - fp8pc (per-channel weights): 14,502 evals/s (B=64), 14,998 (B=128) on H100 NVL, top1_agree=0.9766, q_mae=0.0039
   - fp8   (per-tensor weights) : 15,056 evals/s (B=64), 15,646 (B=128) on H100 NVL, top1_agree=0.9492, q_mae=0.0039
"""
import copy, os, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
DATA_DIR = os.path.join(HERE, "data")
if DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)


class PrunedFastV7(nn.Module):
    """Pruned inference-only forward for MambaGM v7 (all-attention, los_bias, no_film, spatial_value, hist_k=8)."""

    def __init__(self, m, dtype=torch.bfloat16, use_ptx=False):
        super().__init__()
        self.m = m
        self.dtype = dtype
        self.use_ptx = bool(use_ptx)
        self.cfg = m.cfg
        self.wdl_head = m.wdl_head
        self.register_buffer("los_tbl", m.los_tbl.clone())
        self.register_buffer("los_E", m.los_E.to(dtype).clone())
        K = max(0, getattr(m.cfg, "hist_k", 0) - 1)
        self.K = K
        if K > 0:
            self.register_buffer("hist_offs", torch.arange(K, dtype=torch.long).view(1, K, 1) * 13)

    def _los_fast(self, pieces):
        occ = (pieces != 0).to(self.dtype)
        o = torch.cat([occ, torch.ones_like(occ[:, :1])], dim=1)[:, self.los_tbl].permute(0, 2, 1, 3)
        empty = torch.cumprod(1.0 - o, dim=-1)
        vis = torch.cat([torch.ones_like(empty[..., :1]), empty[..., :-1]], dim=-1)
        vv = torch.cat([vis, vis * o], dim=1)
        B = pieces.shape[0]
        vv_t = vv.permute(1, 2, 0, 3)
        res = torch.matmul(vv_t, self.los_E)
        return res.permute(2, 0, 1, 3).reshape(B, 16, 4096)

    def _attn_core_fast(self, attn, h, agen, los_flat):
        B, L, D = h.shape
        qkv = attn.qkv(h).reshape(B, L, 3, attn.h, attn.dh)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if attn.q_norm is not None:
            q = attn.q_norm(q).to(v.dtype)
            k = attn.k_norm(k).to(v.dtype)
        if attn.nla:
            act = F.mish if attn.nla_mish else F.silu
            q, k, v = act(q), act(k), act(v)
        g = attn.n1(F.silu(attn.g1(attn.compress(h).reshape(B, -1))))
        g = attn.n2(F.silu(attn.g2(g))).reshape(B, attn.h, attn.d_g)
        b_smol = agen(g).reshape(B, attn.h, 64, 64)
        b_los = torch.matmul(attn.los_w.to(los_flat.dtype), los_flat).reshape(B, attn.h, 64, 64)
        b = (b_smol + b_los + attn.static.to(los_flat.dtype)).to(q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
        return attn.out_proj(o.transpose(1, 2).reshape(B, L, D))

    def forward(self, pieces, glob, ep_sq, hist=None, hist_mask=None, rep=None):
        m = self.m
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
        los_flat = self._los_fast(pieces)
        if self.use_ptx:
            import cmkern_v7 as K
            h1 = K.rms_u16(x, m.layers[0].norm1.weight, getattr(m.layers[0].norm1, 'eps', 1e-6))
            if h1 is None:
                h1 = m.layers[0].norm1(x).to(self.dtype)
            n_l = len(m.layers)
            for li, layer in enumerate(m.layers):
                attn = layer.attn
                B, L, D = h1.shape
                qkv = attn.qkv(h1)
                qkv_res = (K.qkv_qknorm_silu_u16(qkv, attn.q_norm.weight, attn.k_norm.weight, B, L, attn.h, getattr(attn.q_norm, 'eps', 1e-6))
                           if (attn.q_norm is not None and attn.nla and not attn.nla_mish and attn.dh == 32) else None)
                if qkv_res is not None:
                    q, k, v = qkv_res
                else:
                    qkv_r = qkv.reshape(B, L, 3, attn.h, attn.dh)
                    q, k, v = qkv_r[:, :, 0].transpose(1, 2), qkv_r[:, :, 1].transpose(1, 2), qkv_r[:, :, 2].transpose(1, 2)
                    if attn.q_norm is not None:
                        q = attn.q_norm(q).to(v.dtype); k = attn.k_norm(k).to(v.dtype)
                    if attn.nla:
                        act = F.mish if attn.nla_mish else F.silu
                        q, k, v = act(q), act(k), act(v)
                g0 = attn.g1(attn.compress(h1).reshape(B, -1))
                g1 = K.silu_ln_u16(g0, attn.n1.weight, attn.n1.bias, attn.n1.eps)
                if g1 is None:
                    g1 = attn.n1(F.silu(g0))
                g2 = attn.g2(g1)
                g3 = K.silu_ln_u16(g2, attn.n2.weight, attn.n2.bias, attn.n2.eps)
                if g3 is None:
                    g3 = attn.n2(F.silu(g2))
                b_smol = m.agen(g3.reshape(B, attn.h, attn.d_g)).reshape(B, attn.h, 64, 64)
                b_los = torch.matmul(attn.los_w, los_flat).reshape(B, attn.h, 64, 64)
                b = K.bias3_u16(b_smol, b_los, attn.static)
                if b is None:
                    b = (b_smol + b_los + attn.static).to(q.dtype)
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
                a_out = attn.out_proj(o.transpose(1, 2).reshape(B, L, D))
                ar2 = K.addrms_u16(x, a_out, layer.norm2.weight, getattr(layer.norm2, 'eps', 1e-6))
                if ar2 is not None:
                    x, h2 = ar2
                else:
                    x = x + a_out; h2 = layer.norm2(x).to(self.dtype)
                ab = layer.mlp.w12(h2)
                sw = K.swiglu_u16(ab)
                if sw is None:
                    a_m, b_m = ab.chunk(2, dim=-1); sw = F.silu(a_m) * b_m
                m_out = layer.mlp.w3(sw)
                nxt_norm = m.layers[li + 1].norm1 if li + 1 < n_l else m.norm
                ar1 = K.addrms_u16(x, m_out, nxt_norm.weight, getattr(nxt_norm, 'eps', 1e-6))
                if ar1 is not None:
                    x, h1 = ar1
                else:
                    x = x + m_out; h1 = nxt_norm(x).to(self.dtype)
            h = h1
        else:
            for layer in m.layers:
                h1 = layer.norm1(x).to(self.dtype)
                x = x + self._attn_core_fast(layer.attn, h1, m.agen, los_flat)
                h2 = layer.norm2(x).to(self.dtype)
                x = x + layer.mlp(h2)
            h = m.norm(x).to(self.dtype)
        vfeat = m.val_stem(h)
        pol = m.policy(h)
        wdl = m.wdl_head(vfeat)
        return pol, wdl


class StaticFP8Linear(nn.Module):
    """Calibrated static-scale FP8 (e4m3) linear using Hopper SM90 torch._scaled_mm."""

    def __init__(self, lin: nn.Linear, act_amax: float, per_channel: bool = True):
        super().__init__()
        w = lin.weight.data.float()
        self.per_channel = per_channel
        if per_channel:
            sw = (w.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-12)
            self.register_buffer("wq_rm", (w / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous())
            self.register_buffer("sw", sw.reshape(1, -1).float().contiguous())
        else:
            sw = (w.abs().amax() / 448.0).clamp(min=1e-12)
            self.register_buffer("wq_rm", (w / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous())
            self.register_buffer("sw", sw.reshape(1).float())
        sx = max(float(act_amax) * 1.15 / 448.0, 1e-6)
        self.register_buffer("sx", torch.tensor([sx], dtype=torch.float32))
        self.register_buffer("inv_sx", torch.tensor([1.0 / sx], dtype=torch.bfloat16))
        self.register_buffer("b", None if lin.bias is None else lin.bias.data.to(torch.bfloat16))
        self.out_features = lin.out_features

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        xq = (x2 * self.inv_sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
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


def _synth_calib_batch(device, K=7, n_pos=256):
    """Generate n_pos diverse legal chess positions + real K-ply histories via deterministic random playouts
    (zero dependency on external files, zero overlap with any benchmark openings)."""
    import chess
    from loader import decode_board, decode_hist
    from chessbench_map import board_key

    rng = random.Random(20261203)
    target_plies = [2, 6, 10, 14, 20, 26, 34, 42, 52, 64, 78, 94, 112, 132, 156, 182, 210]
    keys = []
    hists = []
    reps = []
    while len(keys) < n_pos:
        b = chess.Board()
        hist_ring = []
        want = target_plies[len(keys) % len(target_plies)]
        for ply in range(want):
            lm = list(b.legal_moves)
            if not lm or b.is_game_over():
                break
            # Bias slightly toward captures/checks so tactical & endgame positions are well-represented
            caps = [m for m in lm if b.is_capture(m) or b.gives_check(m)]
            mv = rng.choice(caps) if (caps and rng.random() < 0.35) else rng.choice(lm)
            hist_ring.append(np.frombuffer(board_key(b.fen()), np.uint8).copy())
            b.push(mv)
        if b.is_game_over():
            continue
        keys.append(np.frombuffer(board_key(b.fen()), np.uint8).copy())
        h_arr = np.zeros((K, 35), dtype=np.uint8)
        for j in range(min(K, len(hist_ring))):
            h_arr[j] = hist_ring[-1 - j]
        hists.append(h_arr)
        reps.append(1 if b.is_repetition(2) else 0)

    boards = torch.from_numpy(np.stack(keys)).to(device)
    pieces, glob, ep = decode_board(boards)
    if K > 0:
        hb = torch.from_numpy(np.stack(hists)).to(device)
        hp, hm = decode_hist(hb, glob[:, 14].bool())
        rep_t = torch.tensor(reps, dtype=torch.long, device=device)
    else:
        hp = hm = rep_t = None
    return (pieces, glob, ep, hp, hm, rep_t)


def make_fast_v7(model, mode: str, device):
    """Convert a loaded MambaGM v7 model into PrunedFastV7 (bf16/fp32) or StaticFP8 (fp8pc/fp8)."""
    mode = mode.strip().lower()
    assert mode in ("bf16", "bf16_ptx", "fp16", "fp16acc", "fp16acc_ptx", "fp32", "fp8pc", "fp8"), f"unknown CM_FAST_V7={mode}"
    core = getattr(model, "_orig_mod", model)
    assert getattr(core.cfg, "los_bias", False) and getattr(core.cfg, "no_film", False), \
        "CM_FAST_V7 only supports v7-family all-attention los_bias no_film models"
    assert all(getattr(layer, "attn", None) is not None for layer in core.layers), \
        "CM_FAST_V7 requires all-attention layers"
    for bad_flag in ("tactics", "n_global", "hist_mamba", "perm_groups", "smolgen_every"):
        assert not getattr(core.cfg, bad_flag, 0), f"CM_FAST_V7 does not support {bad_flag}={getattr(core.cfg, bad_flag, 0)}"

    use_ptx = mode.endswith("_ptx")
    base_mode = mode[:-4] if use_ptx else mode
    if base_mode == "fp16acc":
        assert hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"), \
            "CM_FAST_V7=fp16acc requires PyTorch >= 2.7 (allow_fp16_accumulation)"
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
    dtype = torch.float32 if base_mode == "fp32" else (torch.float16 if base_mode in ("fp16", "fp16acc") else torch.bfloat16)
    core = core.to(device=device, dtype=dtype).eval()
    if use_ptx:
        import cmkern_v7
        ok_ptx = cmkern_v7.load(device)
        print(f"info string cmkern_v7 load={ok_ptx} status={cmkern_v7.STATUS.get(device)}", flush=True)
        use_ptx = bool(ok_ptx)
    fm = PrunedFastV7(core, dtype=dtype, use_ptx=use_ptx).to(device).eval()
    if base_mode in ("bf16", "fp16", "fp16acc", "fp32"):
        print(f"info string fast_v7 mode={mode} ptx={use_ptx} ready", flush=True)
        return fm

    assert device.type == "cuda", "CM_FAST_V7=fp8/fp8pc requires CUDA"
    cc = torch.cuda.get_device_capability(device)
    assert cc[0] >= 9 or (cc[0] == 8 and cc[1] >= 9), f"FP8 requires SM89+, got SM{cc[0]}{cc[1]}"
    target_names = ("qkv", "out_proj", "w12", "w3")
    per_ch = (mode == "fp8pc")
    K = max(0, getattr(core.cfg, "hist_k", 0) - 1)
    calib_all = _synth_calib_batch(device, K=K, n_pos=256)
    amaxes = {}
    hooks = []

    def make_hook(key):
        def fn(_mod, inp, _out):
            v = float(inp[0].detach().abs().amax().item())
            amaxes[key] = max(amaxes.get(key, 0.0), v)
        return fn

    for name, mod in fm.named_modules():
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in target_names:
            hooks.append(mod.register_forward_hook(make_hook(name)))
    with torch.no_grad():
        for s in range(0, 256, 64):
            sl = tuple(t[s:s + 64].contiguous() if t is not None else None for t in calib_all)
            fm(*sl)
    for h in hooks:
        h.remove()

    replaced = 0
    for name, mod in list(fm.named_modules()):
        if name in amaxes:
            parent_name, attr = name.rsplit(".", 1)
            parent = fm.get_submodule(parent_name)
            setattr(parent, attr, StaticFP8Linear(mod, amaxes[name], per_channel=per_ch).to(device))
            replaced += 1
    print(f"info string fast_v7 mode={mode} replaced={replaced} linears (per_ch={per_ch})", flush=True)
    return fm

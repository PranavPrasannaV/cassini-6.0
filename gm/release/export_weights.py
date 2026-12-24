"""Export a Cassini 6.4 training checkpoint (e.g. v8p4c/ema0017000.pt) into a compact,
tensors-only release weights file readable with torch.load(..., weights_only=True).

Every nn.Linear weight/bias is verified to fit cleanly in float16 (max |w| << 65504) and stored
in float16 (3 extra mantissa bits over bf16 -> 3-4x lower Q error and exact match to fp16acc on
RTX 4080 / Ampere+ GPUs), while norms/embeddings remain fp32. File size drops from ~1.42 GB to
~385 MB with zero pickled code.

    python export_weights_v8.py --ckpt v8p4c_ema0017000.pt --out cassini-6.4.pt [--check 8]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(GM, "data"))
sys.path.insert(0, GM)


def plain(x):
    return isinstance(x, (int, float, str, bool, type(None))) or (
        isinstance(x, (list, tuple)) and all(plain(y) for y in x)
    )


def export(ckpt, out, linear_dtype="fp16"):
    from model import GMConfig, MambaGM

    dt = torch.float16 if linear_dtype == "fp16" else torch.bfloat16
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    assert all(plain(v) for v in cfg.values()), {k: type(v) for k, v in cfg.items() if not plain(v)}

    m = MambaGM(GMConfig(**{**cfg, "use_triton_scan": False, "grad_checkpoint": False}))
    m.load_state_dict(ck["model"])
    m.eval()

    n_lin = 0
    max_w = 0.0
    for mod in m.modules():
        if isinstance(mod, nn.Linear):
            mw = float(mod.weight.data.abs().max().item())
            if mod.bias is not None:
                mw = max(mw, float(mod.bias.data.abs().max().item()))
            max_w = max(max_w, mw)
            assert mw < 1000.0, f"Linear weight magnitude {mw} unsafe for {linear_dtype}"
            mod.weight.data = mod.weight.data.to(dt)
            if mod.bias is not None:
                mod.bias.data = mod.bias.data.to(dt)
            n_lin += 1

    sd = {k: v.detach().clone().contiguous() for k, v in m.state_dict().items()}
    meta = {
        "format": "cassini-6.4-release-1",
        "cfg": cfg,
        "model": sd,
        "source": os.path.basename(ckpt),
        "linear_dtype": linear_dtype,
        "cast_linears": n_lin,
        "max_linear_abs": round(max_w, 6),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    torch.save(meta, tmp)
    os.replace(tmp, out)

    back = torch.load(out, map_location="cpu", weights_only=True)
    assert back["format"] == "cassini-6.4-release-1" and set(back["model"]) == set(sd)
    n_cast = sum(1 for v in sd.values() if v.dtype == dt)
    return {
        "params": sum(p.numel() for p in m.parameters()),
        "tensors": len(sd),
        "cast_tensors": n_cast,
        "cast_linears": n_lin,
        "linear_dtype": linear_dtype,
        "max_linear_abs": round(max_w, 6),
        "bytes": os.path.getsize(out),
        "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest(),
        "d_model": cfg.get("d_model"),
        "n_layer": cfg.get("n_layer"),
        "hist_k": cfg.get("hist_k"),
    }


@torch.no_grad()
def check_parity(ckpt, out, n_pos=8):
    """Compare PrunedFastV7(fp32) policy top-1 and WDL value between full fp32 ckpt and exported weights."""
    import chess
    import random
    from chessbench_map import board_key
    from fast_v7 import PrunedFastV7
    from loader import decode_board, decode_hist
    from model import GMConfig, MambaGM

    rng = random.Random(42)
    keys, hists, reps = [], [], []
    K = 7
    while len(keys) < n_pos:
        b = chess.Board()
        ring = []
        for _ in range(rng.randint(8, 50)):
            ms = list(b.legal_moves)
            if not ms or b.is_game_over():
                break
            ring.append(np.frombuffer(board_key(b.fen()), np.uint8).copy())
            b.push(rng.choice(ms))
        if b.is_game_over():
            continue
        keys.append(np.frombuffer(board_key(b.fen()), np.uint8).copy())
        h_arr = np.zeros((K, 35), dtype=np.uint8)
        for j in range(min(K, len(ring))):
            h_arr[j] = ring[-1 - j]
        hists.append(h_arr)
        reps.append(1 if b.is_repetition(2) else 0)

    boards = torch.from_numpy(np.stack(keys))
    pieces, glob, ep = decode_board(boards)
    hp, hm = decode_hist(torch.from_numpy(np.stack(hists)), glob[:, 14].bool())
    rep_t = torch.tensor(reps, dtype=torch.long)

    outs = []
    for path, wo in ((ckpt, False), (out, True)):
        ck = torch.load(path, map_location="cpu", weights_only=wo)
        m = MambaGM(GMConfig(**{**ck["cfg"], "use_triton_scan": False, "grad_checkpoint": False}))
        m.load_state_dict(ck["model"])
        fm = PrunedFastV7(m.eval(), dtype=torch.float32, use_ptx=False).eval()
        pol, wdl = fm(pieces, glob, ep, hist=hp, hist_mask=hm, rep=rep_t)
        p_wdl = torch.softmax(wdl.float(), dim=-1)
        val = (p_wdl[:, 0] - p_wdl[:, 2]).numpy()
        outs.append((pol.float().numpy(), val))

    (p0, v0), (p1, v1) = outs
    top1_agree = float((p0.argmax(axis=1) == p1.argmax(axis=1)).mean())
    v_mae = float(np.abs(v0 - v1).mean())
    v_max = float(np.abs(v0 - v1).max())
    return {
        "positions": n_pos,
        "top1_agree": top1_agree,
        "val_mae": round(v_mae, 6),
        "val_max_abs": round(v_max, 6),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="fp16", choices=("fp16", "bf16"))
    ap.add_argument("--check", type=int, default=8)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    t0 = time.time()
    rep = {"export": export(a.ckpt, a.out, linear_dtype=a.dtype)}
    if a.check > 0:
        rep["parity_cpu_fp32"] = check_parity(a.ckpt, a.out, n_pos=a.check)
    rep["secs"] = round(time.time() - t0, 1)
    print(json.dumps(rep, indent=2))
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rep, f, indent=2)
    if a.check > 0 and rep["parity_cpu_fp32"]["val_mae"] > 0.005:
        sys.exit(2)


if __name__ == "__main__":
    main()

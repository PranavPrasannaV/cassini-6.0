"""GPU check of the evaluator's opt-in architecture flags.

1. Equivalence, per flag set (excl_scan; excl_scan + ray_reset 0.5; bc_bias), on one xknight layer of the
   checkpoint's shape with random weights: grouped_mamba's reference path (rt=None: the per-group scans, the
   reference recurrence where a reset is on) vs the Triton inference kernel (INFER_SCAN exact, no grad) and vs the
   Triton training op (RAY_TRAIN, grad): forward outputs, and the gradients of the training op vs autograd through
   the reference (inputs and every block parameter). The ray_reset kernels are generated from the plain ones
   (patch_d8b.py).
0. The default path bit for bit: the evaluator's outputs on 4,096 real leaves through the engine's path, the live
   code vs the frozen copies of model.py / mamba.py / triton_scan.py in frozen_v6/.
2. Latency: the engine's evaluator path (PuctRS, compile default, bucket 64, CUDA graphs) for the checkpoint's
   config with fresh weights: ms per batch-64 forward for the default and each flag set, and the ratio to the
   default.

    python d_kcheck.py --ckpt V5.pt --out kcheck.json
"""
import argparse, json, os, random, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
# --frozen-dump: this process imports the frozen copies (frozen_v6/: model.py, mamba.py, triton_scan.py) ahead of
# the live ones, for the bit-identity check of the default path
FROZEN = os.path.join(HERE, "frozen_v6")
if "--frozen-dump" in sys.argv:
    sys.path.insert(0, FROZEN)
import model as M  # noqa: E402   (first: model.py puts ../engine on sys.path; frozen: frozen_v6/ is first already)
import mamba as MB  # noqa: E402
from model import GMConfig, MambaGM  # noqa: E402

ARMS = {"default": {}, "d8a_excl": {"excl_scan": True}, "d8b_excl_reset": {"excl_scan": True, "ray_reset": 0.5},
        "d1b_bcbias": {"bc_bias": True}, "d8b_d1b": {"excl_scan": True, "ray_reset": 0.5, "bc_bias": True},
        # latency only (plain config changes, no new GPU path to check): SwiGLU 2.75 x d (base config 1.0)
        # and deeper-not-wider L24 d640 (about the base parameter count)
        "d5_mlp275": {"mlp_mult": 2.75}, "d5_l24d640": {"n_layer": 24, "d_model": 640},
        # per-sample scan groups replacing the last two knight chains (model.perm_groups)
        "d4_king": {"perm_groups": "kown,kopp"}, "d9_plist": {"perm_groups": "plist,plist"},
        # attention layers with the smolgen bias (no scan path to check): 4 / 2 of 16 layers, and all-attention
        "d6_attn4": {"attn_layers": "every:4"}, "d6_attn2": {"attn_layers": "every:8"}, "d6_all": {"attn_layers": "all"},
        # all-attention sizes: wider, BT4's shape (d1024 x 15 layers, 32 heads) and deeper; heads stay d // 32
        "d6_all_d896": {"attn_layers": "all", "d_model": 896},
        "d6_all_bt4": {"attn_layers": "all", "d_model": 1024, "n_layer": 15},
        "d6_all_l24": {"attn_layers": "all", "n_layer": 24}}
LAT_ONLY = {"d5_mlp275", "d5_l24d640", "d6_attn4", "d6_attn2", "d6_all", "d6_all_d896", "d6_all_bt4", "d6_all_l24"}


def rel(a, b):
    return float((a - b).abs().max() / (b.abs().max() + 1e-12))


def layer_check(cfg, flags, dev, seed=0):
    """One GMLayer (layer 0) of cfg + flags, random weights: reference vs Triton inference vs Triton training."""
    torch.manual_seed(seed)
    c = GMConfig(**dict(cfg, **flags, use_triton_scan=True))
    lay = MambaGM(c).layers[0].to(dev)
    with torch.no_grad():                    # non-trivial values everywhere the flags touch
        for n, p in lay.named_parameters():
            if n.endswith(("b_bias", "c_bias")):
                p.uniform_(0.5, 1.5)
    blk = lay.mamba
    B = 8
    x = torch.randn(B, 64, c.d_model, device=dev)
    occ = (torch.rand(B, 64, device=dev) < 0.4).float()
    grp = [(c0, c1, getattr(lay, f"g_idx{j}"), S, Lr, getattr(lay, f"g_where{j}")) for j, (c0, c1, S, Lr) in enumerate(lay.groups)]
    ex = (lay.excl_prev, lay.excl_pm, lay.excl_next, lay.excl_nm) if lay.excl else None
    rs = (occ, lay.reset_rc) if lay.reset else None
    rt = (lay.ray_tbl, lay.ray_len)
    pg = None
    if getattr(lay, "perm_kinds", None):              # random positions with exactly one king a side
        pcs = torch.randint(0, 13, (B, 64), device=dev)
        pcs = torch.where(pcs == 6, torch.ones_like(pcs), torch.where(pcs == 12, torch.full_like(pcs, 7), pcs))
        ar = torch.arange(B, device=dev)
        k1 = torch.randint(0, 64, (B,), device=dev)
        k2 = (k1 + torch.randint(1, 64, (B,), device=dev)) % 64
        pcs[ar, k1] = 6
        pcs[ar, k2] = 12
        P = M.perm_orders(list(lay.perm_kinds.values()), pcs, M.king_spiral().to(dev))
        pg = ({j: P[k] for j, k in lay.perm_kinds.items()}, lay.pg_tbl, lay.pg_len)

    def ref(xx):
        return M.grouped_mamba(blk, xx, grp, rt=None, excl=ex, reset=rs, **({"pg": pg} if pg else {}))

    out = {}
    old_inf, old_rt = MB.INFER_SCAN, M.RAY_TRAIN
    try:
        with torch.no_grad():
            M.RAY_TRAIN = False
            MB.INFER_SCAN = ""
            y_ref = ref(x)
            MB.INFER_SCAN = "exact"
            y_inf = M.grouped_mamba(blk, x, grp, rt=rt, excl=ex, reset=rs, **({"pg": pg} if pg else {}))
        out["infer_vs_ref_rel"] = rel(y_inf, y_ref)
        MB.INFER_SCAN = ""
        # gradients: reference autograd vs the training op
        x1 = x.clone().requires_grad_(True)
        w = torch.randn_like(y_ref)
        blk.zero_grad(set_to_none=True)
        M.RAY_TRAIN = False
        (ref(x1) * w).sum().backward()
        g_ref = {n: p.grad.clone() for n, p in blk.named_parameters() if p.grad is not None}
        gx_ref = x1.grad.clone()
        x2 = x.clone().requires_grad_(True)
        blk.zero_grad(set_to_none=True)
        M.RAY_TRAIN = True
        y_tr = M.grouped_mamba(blk, x2, grp, rt=rt, excl=ex, reset=rs, **({"pg": pg} if pg else {}))
        (y_tr * w).sum().backward()
        out["train_fwd_vs_ref_rel"] = rel(y_tr.detach(), y_ref)
        out["grad_x_rel"] = rel(x2.grad, gx_ref)
        gp = {}
        for n, p in blk.named_parameters():
            if p.grad is not None and n in g_ref:
                gp[n] = round(rel(p.grad, g_ref[n]), 7)
        out["grad_param_rel"] = gp
        out["grad_param_rel_max"] = max(gp.values()) if gp else None
        out["params_without_grad"] = [n for n, p in blk.named_parameters() if p.requires_grad and p.grad is None]
    finally:
        MB.INFER_SCAN, M.RAY_TRAIN = old_inf, old_rt
    return out


def boards(n, seed=0):
    rng = random.Random(seed)
    out, b = [], chess.Board()
    while len(out) < n:
        if b.is_game_over() or len(b.move_stack) > 80:
            b = chess.Board()
        ms = list(b.legal_moves)
        b.push(rng.choice(ms))
        if not b.is_game_over() and len(b.move_stack) > 6:
            out.append(b.copy())
    return out


def latency(cfg, flags, dev, rows, reps=60):
    from puct_rs import PuctRS
    from b2_check import ms64
    torch.manual_seed(0)
    m = MambaGM(GMConfig(**dict(cfg, **flags, use_triton_scan=True))).to(dev).eval()
    eng = PuctRS(m, dev, batch=64, syzygy=None, reuse=False, nncache=0, compile="default", compile_buckets=(64,))
    t0 = time.time()
    eng.warmup()
    start = time.time() - t0
    ms = [ms64(eng, rows, reps) for _ in range(3)]
    del eng, m
    torch.cuda.empty_cache()
    return {"startup_s": round(start, 1), "ms_b64": [round(x, 3) for x in ms], "ms_b64_min": round(min(ms), 3)}


def engine_outputs(ckpt, dev, rows):
    """The evaluator's outputs (priors, Q, values) on rows through the engine's path (PuctRS: compile default,
    bucket 64, CUDA graphs)."""
    from uci_gm import load
    from puct_rs import PuctRS
    from compile_check import evaluate
    cuda = dev.type == "cuda"
    eng = PuctRS(load(ckpt, dev), dev, batch=64, syzygy=None, reuse=False, nncache=0, compile="default" if cuda else "",
                 compile_buckets=(64,) if cuda else ())
    eng.warmup()
    return evaluate(eng, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint: weights for the bit-identity check, config for the rest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--frozen-dump", default="", help="internal: write outputs of the frozen_v6/ code here and exit")
    ap.add_argument("--device", default="cuda", help="cpu = a plumbing smoke test: part 0 without compile, no Triton parts")
    a = ap.parse_args()
    dev = torch.device(a.device)
    from compile_check import leaf_rows
    rows = leaf_rows(boards(96), 4096)
    if a.frozen_dump:
        assert os.path.dirname(os.path.abspath(M.__file__)) == FROZEN and os.path.dirname(os.path.abspath(MB.__file__)) == FROZEN
        p, q, v = engine_outputs(a.ckpt, dev, rows)
        np.savez(a.frozen_dump, p=p, q=q, v=v)
        print("FROZEN DUMP OK", flush=True)
        return
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"], grad_checkpoint=False)
    del ck
    R = {"gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "cfg": {k: cfg[k] for k in ("d_model", "n_layer", "d_state", "expand", "scan_mode")},
         "env": {k: os.environ.get(k) for k in ("CM_SCAN_INFER", "CM_SCAN_BD", "CM_SCAN_WARPS", "CM_SCAN_STAGES", "CM_BF16W")},
         "equivalence": {}, "latency": {}}
    # 0. the default path, bit for bit, against the frozen code (a separate process: Triton kernels and torch.compile
    # caches must not be shared between the two module sets)
    import subprocess
    dump = a.out + ".frozen.npz"
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--ckpt", a.ckpt, "--out", a.out, "--frozen-dump", dump,
                        "--device", a.device], capture_output=True, text=True)
    print(r.stdout[-400:], r.stderr[-1500:] if r.returncode else "", flush=True)
    assert r.returncode == 0, "frozen dump failed"
    f = np.load(dump)
    p, q, v = engine_outputs(a.ckpt, dev, rows)
    R["bit_identical_default"] = {"priors": bool(np.array_equal(p, f["p"])), "q": bool(np.array_equal(q, f["q"])),
                                  "values": bool(np.array_equal(v, f["v"])), "leaves": int(len(rows[0])),
                                  "max_abs_diff": [float(np.abs(p - f["p"]).max()), float(np.abs(q - f["q"]).max()),
                                                   float(np.abs(v - f["v"]).max())]}
    print("bit identity vs frozen", json.dumps(R["bit_identical_default"]), flush=True)
    if not all(R["bit_identical_default"][k] for k in ("priors", "q", "values")):
        # noise floor: the frozen code against itself in a second process, in case compile is nondeterministic
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--ckpt", a.ckpt, "--out", a.out,
                            "--frozen-dump", dump + "2.npz", "--device", a.device], capture_output=True, text=True)
        f2 = np.load(dump + "2.npz")
        R["frozen_vs_frozen_identical"] = all(np.array_equal(f[k], f2[k]) for k in ("p", "q", "v"))
        print("frozen vs frozen identical:", R["frozen_vs_frozen_identical"], flush=True)
    json.dump(R, open(a.out, "w"), indent=1)
    if dev.type != "cuda":
        print("KCHECK CPU SMOKE OK (Triton parts skipped)")
        return
    torch.cuda.empty_cache()
    arms = [x for x in a.arms.split(",") if x]
    for k in arms:
        if k == "default" or k in LAT_ONLY:
            continue
        R["equivalence"][k] = layer_check(cfg, ARMS[k], dev)
        print("equivalence", k, json.dumps(R["equivalence"][k]), flush=True)
        json.dump(R, open(a.out, "w"), indent=1)
    for k in arms:
        R["latency"][k] = latency(cfg, ARMS[k], dev, rows)
        if k in LAT_ONLY or k == "default":
            c = dict(cfg, **ARMS[k])
            R["latency"][k]["params_m"] = round(sum(p.numel() for p in MambaGM(GMConfig(**c)).parameters()) / 1e6, 2)
        base = R["latency"].get("default", {}).get("ms_b64_min")
        if base:
            R["latency"][k]["ratio"] = round(R["latency"][k]["ms_b64_min"] / base, 4)
        print("latency", k, json.dumps(R["latency"][k]), flush=True)
        json.dump(R, open(a.out, "w"), indent=1)
    print("KCHECK OK")


if __name__ == "__main__":
    main()

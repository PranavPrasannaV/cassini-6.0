"""Uniform weight soup of two or more EMA checkpoints + val_lc0_ema / val_ema sanity check.

Modelled on eval_ckpt.py:42-52 and train.py:1024-1029.
Saves in exact uci_gm.load / fast_v7.make_fast_v7 format: {"model", "step", "cfg", "args"}.

Usage:
    python soup_ckpt.py --out /mnt/eval/v8p3s_ema0025000.pt --step 25000 \
        --ckpts A.pt B.pt [--val-lc0 /mnt/data/lc7m_e1_val] [--val-cb /mnt/data/val]
"""
import argparse, json, os, sys
from types import SimpleNamespace
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from model import MambaGM, GMConfig  # noqa: E402
from loader import lc0_fixed_batches, decode_lc0_val, fixed_batches  # noqa: E402
import targets  # noqa: E402
from train import losses  # noqa: E402


def make_soup(ckpt_paths, weights=None, step=0):
    assert len(ckpt_paths) >= 2, "Need at least 2 checkpoints to average"
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    if weights is None:
        weights = [1.0 / len(cks)] * len(cks)
    else:
        s = float(sum(weights))
        weights = [float(w) / s for w in weights]
    ref_cfg = cks[0]["cfg"]
    ref_keys = set(cks[0]["model"].keys())
    for i, c in enumerate(cks[1:], 1):
        assert set(c["model"].keys()) == ref_keys, f"Key mismatch in ckpt {i}"
        for k in ("d_model", "n_layer", "attn_layers", "mlp_mult", "hist_k"):
            assert c["cfg"].get(k) == ref_cfg.get(k), f"cfg[{k}] mismatch in ckpt {i}"
    st = {}
    for k, v0 in cks[0]["model"].items():
        if v0.is_floating_point():
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for w, c in zip(weights, cks):
                assert c["model"][k].shape == v0.shape, f"Shape mismatch on {k}"
                acc.add_(c["model"][k].float(), alpha=w)
            assert torch.isfinite(acc).all(), f"Non-finite weight in soup for {k}"
            st[k] = acc.to(v0.dtype)
        else:
            st[k] = v0.clone()
    args_dict = dict(cks[0].get("args") or {})
    args_dict["soup_sources"] = [os.path.basename(p) for p in ckpt_paths]
    args_dict["soup_weights"] = weights
    return {"model": st, "step": int(step or cks[0].get("step") or 0), "cfg": ref_cfg, "args": args_dict}


def _loss_args(cfg_dict):
    return SimpleNamespace(
        w_pol=1.0, w_q=1.0, w_v=1.0, w_ml=0.02, w_wdl=1.0, w_err=4.0, w_qst=0.25, w_opp=0.15,
        soft_pol_w=0.1, soft_pol_t=4.0, tau=0.03, overest=1.0,
        q_bins=int(cfg_dict.get("q_bins", 0)), rank_w=0.0, rank_margin=0.05,
        soft_pol=bool(cfg_dict.get("soft_pol", False)), mlh=bool(cfg_dict.get("mlh", False)),
        aux_heads="qst,opp,wdl,err",
    )


@torch.no_grad()
def eval_val_lc0(ck, val_prefix, dev, n_batches=32, batch_size=256):
    cfg_dict = dict(ck["cfg"])
    cfg = GMConfig(**{**cfg_dict, "use_triton_scan": dev.type == "cuda", "grad_checkpoint": False})
    model = MambaGM(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    hk = int(cfg_dict.get("hist_k", 0))
    raws = lc0_fixed_batches(val_prefix, batch_size, n_batches, w_root=0.75, aux7=True,
                             wdl=True, err=True, hist_k=hk, best_q=False, rank=0, world=1)
    a = _loss_args(cfg_dict)
    vacc = {}
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        for raw in raws:
            vb = decode_lc0_val(raw, dev, w_root=0.75, wdl=True, err=True, hist_k=hk, best_q=False)
            _, vm = losses(model, vb, a)
            for k, v in vm.items():
                vacc[k] = vacc.get(k, 0.0) + float(v) / n_batches
    return vacc


@torch.no_grad()
def eval_val_cb(ck, val_prefix, dev, n_batches=32, batch_size=256):
    cfg_dict = dict(ck["cfg"])
    cfg = GMConfig(**{**cfg_dict, "use_triton_scan": dev.type == "cuda", "grad_checkpoint": False})
    model = MambaGM(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    raws = fixed_batches(val_prefix, batch_size, n_batches, rank=0, world=1)
    a = _loss_args(cfg_dict)
    vacc = {}
    from loader import decode as cb_decode
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        for b, r, m, w in raws:
            vb = targets.from_cb(*cb_decode(b.to(dev), r.to(dev), m.to(dev), w.to(dev)))
            _, vm = losses(model, vb, a)
            for k, v in vm.items():
                vacc[k] = vacc.get(k, 0.0) + float(v) / n_batches
    return vacc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=int, default=25000)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--val-lc0", default="")
    ap.add_argument("--val-cb", default="")
    ap.add_argument("--val-batches", type=int, default=32)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    soup = make_soup(a.ckpts, a.weights, step=a.step)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    torch.save(soup, tmp)
    os.replace(tmp, a.out)
    print(f"Saved soup ({len(a.ckpts)} ckpts) -> {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB)", flush=True)

    report = {"out": a.out, "step": soup["step"], "sources": a.ckpts}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.val_cb and os.path.exists(a.val_cb + ".boards.npy"):
        res_cb = {}
        for i, p in enumerate(a.ckpts):
            c = torch.load(p, map_location="cpu", weights_only=False)
            m = eval_val_cb(c, a.val_cb, dev, n_batches=a.val_batches, batch_size=a.batch)
            res_cb[f"src{i}"] = m
            print(f"VAL_CB  src{i} ({os.path.basename(p)}): top1={m.get('pol_top1',0):.4f} reg={m.get('pol_regret',0):.5f} l_pol={m.get('l_pol',0):.4f} l_q={m.get('l_q',0):.4f}", flush=True)
        ms = eval_val_cb(soup, a.val_cb, dev, n_batches=a.val_batches, batch_size=a.batch)
        res_cb["soup"] = ms
        print(f"VAL_CB  soup: top1={ms.get('pol_top1',0):.4f} reg={ms.get('pol_regret',0):.5f} l_pol={ms.get('l_pol',0):.4f} l_q={ms.get('l_q',0):.4f}", flush=True)
        report["val_cb"] = res_cb
    if a.val_lc0 and os.path.exists(a.val_lc0 + ".boards.npy"):
        res = {}
        for i, p in enumerate(a.ckpts):
            c = torch.load(p, map_location="cpu", weights_only=False)
            m = eval_val_lc0(c, a.val_lc0, dev, n_batches=a.val_batches, batch_size=a.batch)
            res[f"src{i}"] = m
            print(f"VAL_LC0 src{i} ({os.path.basename(p)}): l_pol={m.get('l_pol',0):.4f} l_q={m.get('l_q',0):.4f} l_wdl={m.get('l_wdl',0):.4f} wdl_mae={m.get('wdl_mae',0):.5f}", flush=True)
        ms = eval_val_lc0(soup, a.val_lc0, dev, n_batches=a.val_batches, batch_size=a.batch)
        res["soup"] = ms
        print(f"VAL_LC0 soup: l_pol={ms.get('l_pol',0):.4f} l_q={ms.get('l_q',0):.4f} l_wdl={ms.get('l_wdl',0):.4f} wdl_mae={ms.get('wdl_mae',0):.5f}", flush=True)
        # Bug check: soup l_pol and l_wdl must NOT be worse than max(src0, src1) + 0.005
        max_pol = max(res[f"src{i}"]["l_pol"] for i in range(len(a.ckpts)))
        max_wdl = max(res[f"src{i}"]["l_wdl"] for i in range(len(a.ckpts)))
        assert ms["l_pol"] <= max_pol + 0.005, f"Soup l_pol regression: {ms['l_pol']} > {max_pol}"
        assert ms["l_wdl"] <= max_wdl + 0.005, f"Soup l_wdl regression: {ms['l_wdl']} > {max_wdl}"
        print("SOUP SANITY CHECK PASS!", flush=True)
        report["val_lc0"] = res
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

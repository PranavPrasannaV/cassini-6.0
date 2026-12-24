"""Build cmkern_v7.ptx via NVRTC, verify GPU self-test & PrunedFastV7 fp16acc_ptx accuracy, and benchmark eager vs eager+PTX vs compiled!"""
import argparse, json, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
DATA_DIR = os.path.join(HERE, "data")
if os.path.isdir(DATA_DIR) and DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)

import cmkern_v7
import fast_v7
import uci_gm
from bench_speed_v14 import load_real_inputs, slice_inp, bench_graph_fn, peak_tflops_bf16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rl", required=True)
    ap.add_argument("--ptx-out", required=True)
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    peak_tf = peak_tflops_bf16(gpu_name)
    print(f"=== Building cmkern_v7.ptx on {gpu_name} ===", flush=True)
    ptx, libp = cmkern_v7.build_ptx(arch="compute_75")
    with open(a.ptx_out, "w", encoding="utf-8", newline="\n") as f:
        f.write(ptx)
    print(f"Built {a.ptx_out} ({len(ptx)} bytes) via {libp}", flush=True)

    ok = cmkern_v7.load(dev, ptx_path=a.ptx_out)
    print(f"cmkern_v7.load: ok={ok} status={cmkern_v7.STATUS.get(dev)}", flush=True)
    assert ok, f"cmkern_v7 self-test failed: {cmkern_v7.STATUS}"

    all_inp, _ = load_real_inputs(a.rl, dev, n_pos=256)
    m_fp32 = uci_gm.load(a.ckpt, dev).float().eval()
    fm_fp32 = fast_v7.PrunedFastV7(m_fp32, dtype=torch.float32).to(dev).eval()
    ref_pols, ref_wdls = [], []
    with torch.no_grad():
        for s in range(0, 256, 64):
            p, w = fm_fp32(*slice_inp(all_inp, s, s + 64))
            ref_pols.append(p.detach().clone())
            ref_wdls.append(w.detach().clone())
    ref_pol = torch.cat(ref_pols, 0)
    ref_wdl = torch.cat(ref_wdls, 0)
    del m_fp32, fm_fp32
    torch.cuda.empty_cache()

    rep = {"gpu": gpu_name, "ptx_bytes": len(ptx), "results": {}}
    for mode, comp in [("fp16acc", "eager"), ("fp16acc_ptx", "eager"), ("fp16acc", "default")]:
        key = f"{mode}_{comp}"
        rep["results"][key] = {}
        m = uci_gm.load(a.ckpt, dev)
        fm = fast_v7.make_fast_v7(m, mode, dev)
        for B in (32, 48, 64):
            if comp == "eager":
                fn = fm
            else:
                torch._dynamo.reset()
                fn = torch.compile(fm, mode=comp, dynamic=False)
            r = bench_graph_fn(fn, all_inp, B, ref_pol, ref_wdl, peak_tf, iters=150)
            rep["results"][key][str(B)] = r
            print(f"  {key:20s} B={B:2d} -> {r['evals_s']:7.1f} evals/s ({r['ms_per_batch']:6.3f} ms, MFU={r['mfu_pct']:4.1f}%) | top1={r['top1_agree']} q_mae={r['q_mae']} nan={r['nonfinite']}", flush=True)
        del m, fm
        torch.cuda.empty_cache()

    # Speedup summary at B=64
    e0 = rep["results"]["fp16acc_eager"]["64"]["evals_s"]
    ep = rep["results"]["fp16acc_ptx_eager"]["64"]["evals_s"]
    ec = rep["results"]["fp16acc_default"]["64"]["evals_s"]
    rep["summary_B64"] = {
        "eager_evals_s": e0,
        "eager_ptx_evals_s": ep,
        "compiled_evals_s": ec,
        "ptx_over_eager": round(ep / e0, 3),
        "ptx_frac_of_compiled": round(ep / ec, 3),
    }
    print("SUMMARY B=64:", json.dumps(rep["summary_B64"]), flush=True)
    with open(a.json_out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()

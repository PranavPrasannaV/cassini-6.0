"""Compare the evaluator's heads in fp32 with the default (logits rounded to bf16 under autocast).

Run under the release engine's environment (norot scan, bf16 Linears; compile default, bucket 64; no evaluation
cache, so each search is deterministic). On compile_check's 400 validation positions relabelled by Stockfish 19:
  - output agreement on real leaves (priors, Q, values; policy and Q top-1), and ms per batch-64 forward
  - PUCT-RS at fixed visits (each of --sims): same-move share and the paired per-position regret difference
    (fp32 - default) with a 95% interval; a repeat of the default on the first --rep positions checks determinism
fp32 heads matter only if the regret difference falls outside its interval.

    python b2_check.py --ckpt CK --val /mnt/data/val --relabel rl.json --out b2.json [--sims 4000,16000]
"""
import argparse, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from search_diag import positions  # noqa: E402
from compile_check import leaf_rows, evaluate, agreement, bench  # noqa: E402


def engine(ckpt, dev, fp32, compile, buckets):
    m = load(ckpt, dev)
    m.fp32_heads = fp32
    eng = PuctRS(m, dev, batch=64, syzygy=None, reuse=False, nncache=0, compile=compile, compile_buckets=buckets)
    t0 = time.time()
    eng.warmup()
    return eng, time.time() - t0


def ms64(eng, rows, reps=40):
    keys, codes, counts = rows
    k = np.stack(keys[:64]); c = np.asarray(counts[:64]); cd = np.concatenate(codes[:64])
    for _ in range(3):
        eng.ev.run(k, c, cd)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        eng.ev.run(k, c, cd)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--relabel", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--leaves", type=int, default=4096)
    ap.add_argument("--sims", default="4000,16000")
    ap.add_argument("--rep", type=int, default=40, help="positions the default engine searches twice (determinism)")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--buckets", default="64")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="b2_check.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    comp = a.compile if dev.type == "cuda" else ""
    cb = tuple(int(x) for x in a.buckets.split(",") if x) if comp else ()
    pos = positions(a.val, a.n)
    rl = json.load(open(a.relabel))["positions"]
    assert all(r["fen"] == b.fen() for r, (b, _, _) in zip(rl, pos)), "relabel order"
    new = [r["new"] for r in rl]
    rows = leaf_rows([b for b, _, _ in pos], a.leaves)
    sims = [int(x) for x in a.sims.split(",") if x]
    R = {"gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "n": len(pos), "leaves": len(rows[0]),
         "env": {k: os.environ.get(k) for k in ("CM_SCAN_INFER", "CM_SCAN_BD", "CM_SCAN_WARPS", "CM_SCAN_STAGES",
                                                 "CM_BF16W")}, "compile": comp, "buckets": list(cb), "sims": sims}
    outs = {}
    for name, fp32 in (("default", False), ("fp32", True)):
        eng, start = engine(a.ckpt, dev, fp32, comp, cb)
        outs[name] = evaluate(eng, rows)
        r = {"startup_s": round(start, 1), "ms_b64": round(ms64(eng, rows), 3)}
        for s in sims:
            r[f"sims{s}"] = bench(eng, pos, new, s, 0.0)
        if name == "default" and a.rep:
            again = bench(eng, pos[:a.rep], new[:a.rep], sims[0], 0.0)
            r["determinism_same_move"] = float(np.mean([x == y for x, y in
                                                        zip(again["moves"], r[f"sims{sims[0]}"]["moves"][:a.rep])]))
        R[name] = r
        print(name, "startup", r["startup_s"], "s; ms b64", r["ms_b64"],
              "; regret", {s: round(r[f"sims{s}"]["regret"], 5) for s in sims},
              "; determinism", r.get("determinism_same_move"), flush=True)
        json.dump(R, open(a.out, "w"), indent=1)
        del eng
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    R["agreement"] = agreement(outs["default"], outs["fp32"], rows[2])
    for s in sims:
        b0, b1 = R["default"][f"sims{s}"], R["fp32"][f"sims{s}"]
        d = np.asarray(b1["regret_per_pos"]) - np.asarray(b0["regret_per_pos"])
        R[f"sims{s}_fp32_minus_default"] = {
            "same_move": float(np.mean([x == y for x, y in zip(b0["moves"], b1["moves"])])),
            "regret_diff": [float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))],
            "changed_positions": int((d != 0).sum())}
    json.dump(R, open(a.out, "w"), indent=1)
    print("agreement", json.dumps(R["agreement"]))
    for s in sims:
        print(f"sims {s}:", json.dumps(R[f"sims{s}_fp32_minus_default"]))
    print("B2CHECK OK")


if __name__ == "__main__":
    main()

"""Release weights: a training checkpoint -> {"format", "cfg", "model"} with tensors and plain values only
(torch.load(weights_only=True) reads it; no pickled code reaches a tester's machine).

Every nn.Linear that model.bf16_linears casts at start-up (CM_BF16W=1, as the engine runs) is stored in bf16, the rest
in fp32: loading copies bf16 into the fp32 parameters exactly, and bf16_linears then casts them back to the very same
bits, so the engine computes exactly what it did from the full checkpoint (checked below on real positions), from a
file of about half the size.

    python export_weights.py --ckpt /mnt/eval/v6_ema.pt --out weights.pt [--check 2048] [--fens fens.txt]
"""
import argparse, dataclasses, hashlib, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(GM, "data")); sys.path.insert(0, GM)


def plain(x):
    return isinstance(x, (int, float, str, bool, type(None))) or (
        isinstance(x, (list, tuple)) and all(plain(y) for y in x))


def export(ckpt, out):
    from model import MambaGM, GMConfig, bf16_linears
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    assert all(plain(v) for v in cfg.values()), {k: type(v) for k, v in cfg.items() if not plain(v)}
    m = MambaGM(GMConfig(**{**cfg, "use_triton_scan": False, "grad_checkpoint": False}))
    m.load_state_dict(ck["model"])
    n = bf16_linears(m)                  # the engine's start-up cast (eval_graph CM_BF16W=1)
    sd = {k: v.detach().clone().contiguous() for k, v in m.state_dict().items()}
    meta = {"format": "chessmamba-release-1", "cfg": cfg, "model": sd,
            "source": os.path.basename(ckpt), "bf16_linears": n}
    tmp = out + ".tmp"
    torch.save(meta, tmp); os.replace(tmp, out)
    back = torch.load(out, map_location="cpu", weights_only=True)
    assert back["format"] == "chessmamba-release-1" and set(back["model"]) == set(sd)
    nb = sum(1 for v in sd.values() if v.dtype == torch.bfloat16)
    return {"params": sum(p.numel() for p in m.parameters()), "tensors": len(sd), "bf16_tensors": nb,
            "bf16_linears": n, "bytes": os.path.getsize(out),
            "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest(),
            "attn_layers": cfg.get("attn_layers"), "d_model": cfg.get("d_model"), "n_layer": cfg.get("n_layer")}


def fens_for_check(path, n):
    import chess, random
    if path and os.path.exists(path):
        fs = [l.strip() for l in open(path) if l.strip()]
        return fs[:n]
    rng = random.Random(7)
    out = []
    while len(out) < n:                  # random legal play from the start, 6..80 plies
        b = chess.Board()
        for _ in range(rng.randint(6, 80)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        if not b.is_game_over():
            out.append(b.fen())
    return out


@torch.no_grad()
def check(ckpt, out, fens, device):
    """Evaluator outputs (priors, Q, leaf values) of the full checkpoint (uci_gm.load, the match engine's loader) and
    of the release file (cassini.load_net), each through GraphedEvaluator with CM_BF16W=1: must be bitwise equal."""
    import chess
    os.environ["CM_BF16W"] = "1"
    sys.path.insert(0, HERE)
    from uci_gm import load
    from eval_graph import GraphedEvaluator
    from chessbench_map import board_key, move_code
    import cassini
    res = []
    for which in ("ckpt", "release"):
        m = load(ckpt, device) if which == "ckpt" else cassini.load_net(out, device)[0]
        ev = GraphedEvaluator(m, device, graphs=True, leaf="q")
        pr_all, q_all, v_all = [], [], []
        for s in range(0, len(fens), 64):
            part = fens[s:s + 64]
            keys = np.stack([np.frombuffer(board_key(f), np.uint8) for f in part])
            ms = [list(chess.Board(f).legal_moves) for f in part]
            counts = np.array([len(x) for x in ms], np.int64)
            codes = np.array([move_code(mv.uci()) for x in ms for mv in x], np.int64)
            pr, qv, val = ev.run(keys, counts, codes)
            pr_all.append(pr); q_all.append(qv); v_all.append(val)
        res.append((np.concatenate(pr_all), np.concatenate(q_all), np.concatenate(v_all)))
        del ev, m
        torch.cuda.empty_cache()
    (p0, q0, v0), (p1, q1, v1) = res
    return {"positions": len(fens), "moves": int(len(p0)),
            "max_abs_diff": {"prior": float(np.abs(p0 - p1).max()), "q": float(np.abs(q0 - q1).max()),
                             "value": float(np.abs(v0 - v1).max())},
            "bitwise_equal": bool(np.array_equal(p0, p1) and np.array_equal(q0, q1) and np.array_equal(v0, v1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", type=int, default=2048, help="positions for the equality check (0 = skip)")
    ap.add_argument("--fens", default="", help="FEN file for the check (default: random legal play)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    t0 = time.time()
    rep = {"export": export(a.ckpt, a.out)}
    if a.check:
        rep["check"] = check(a.ckpt, a.out, fens_for_check(a.fens, a.check), torch.device("cuda"))
    rep["secs"] = round(time.time() - t0, 1)
    print(json.dumps(rep, indent=1))
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
    if a.check and not rep["check"]["bitwise_equal"]:
        sys.exit(2)


if __name__ == "__main__":
    main()

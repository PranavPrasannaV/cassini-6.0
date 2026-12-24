"""Two-speed v6, gate 1 (Nov league push, 2026-10-27): how good is the evaluator read out after only K of its layers?

Small exit heads (copies of the final norm + policy / Q / value heads, initialised from them) are trained on the frozen
trunk's state after layer K, to reproduce the full network's own outputs (no new labels): policy KL over the legal
moves, Q cross-entropy per legal move against sigmoid(full Q), value-bin cross-entropy. Then, on held-out positions,
each exit and the full network are compared:
  vs the full net: top-1 policy agreement, argmax-Q agreement, |leaf - full leaf| (mean, RMSE), |value - full value|
  vs Stockfish (the train pack's per-move win, every legal move has one): leaf RMSE (leaf = max over legal moves of
    sigmoid(Q), the value the search backs up, vs the best move's win) and move regret of argmax Q / argmax policy
    (best win - win of the chosen move)
  "untrained": the final heads applied to the layer-K state as they are (shows what the training bought)
  cost: eager bf16 time of a batch-64 forward through K layers + the exit head, over the full forward (CUDA synced)
Positions: q_probe's pool (unread by v5; v6 trained over the whole pack for several epochs, so these are training
positions for v6 - the full net and the exits are read on the same ones).
Gate (V6_FINAL_PLAN 2026-10-27): an exit K passes if cost <= 0.65, leaf RMSE vs SF <= 1.10 x the full net's and
argmax-Q regret <= 1.25 x the full net's.

    python exit_probe.py --ckpt EV.pt --out exit.json [--exits 5,7,9,11] [--n-train 200000] [--n-val 20000]
"""
import argparse, copy, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from model import VALUE_BINS  # noqa: E402
import q_probe as QP  # noqa: E402


def fetch(rd, g, a):
    """Board key, legal move codes and Stockfish's win per legal move (4 range reads)."""
    o = rd.rows(f"{a.pack}.offsets.npy", g, g + 2).astype(np.int64)
    m0, m1 = int(o[0]), int(o[1])
    board = rd.rows(f"{a.pack}.boards.npy", g, g + 1)[0]
    codes = rd.rows(f"{a.pack}.moves.npy", m0, m1).astype(np.int64)
    sfw = rd.rows(f"{a.pack}.win.npy", m0, m1).astype(np.float64) / 65535.0
    return {"g": int(g), "board": np.asarray(board, np.uint8), "codes": codes, "sfw": sfw}


def fetch_retry(rd, g, a, tries=4, wait=60):
    for t in range(tries):
        try:
            return fetch(rd, g, a)
        except SystemExit:
            if t + 1 < tries:
                time.sleep(wait * (t + 1))
    return None


def embed(net, pieces, glob, ep_sq):
    """MambaGM.forward up to the layer loop (the non-perm path)."""
    x = net.piece(pieces) + net.square + net.glob(glob).unsqueeze(1)
    ep = F.one_hot(ep_sq, 65)[:, :64].to(x.dtype).unsqueeze(-1)
    x = x + ep * net.ep_mark
    if net.cfg.tactics:
        tsq, tg = net._tactics(pieces)
        x = x + net.tac_sq(tsq.to(x.dtype)) + net.tac_glob(tg.to(x.dtype)).unsqueeze(1)
    if net.cfg.n_global:
        g = net.gtok.to(x.dtype).unsqueeze(0) + net.glob(glob).unsqueeze(1)
        x = torch.cat([x, g.expand(x.shape[0], -1, -1).to(x.dtype)], 1)
    occ = (pieces != 0).float() if net.cfg.ray_reset > 0 or net.cfg.ssd_los > 0 else None
    return x, occ


def run_layer(net, layer, x, occ):
    return layer(x, net.gen) if occ is None else layer(x, net.gen, occ)


class Exit(nn.Module):
    """The final norm + heads, copied from the network (same init), read on a layer-K state."""

    def __init__(self, net):
        super().__init__()
        self.norm, self.policy = copy.deepcopy(net.norm), copy.deepcopy(net.policy)
        self.qhead, self.value = copy.deepcopy(net.qhead), copy.deepcopy(net.value)
        self.n_global = net.cfg.n_global

    def forward(self, x):
        h = self.norm(x)
        if self.n_global:
            h = h[:, :64]
        pooled = torch.cat([h.mean(1), h.amax(1)], dim=-1)
        return self.policy(h), self.qhead(h), self.value(pooled)


def legal(pl, ql, vl, P, dev, glob):
    """Per-legal-move logits (B, L) padded: policy (-inf pad), Q (-30 pad), value logits; and the mask."""
    n = torch.tensor([len(p["codes"]) for p in P], device=dev)
    rows = torch.repeat_interleave(torch.arange(len(P), device=dev), n)
    codes = torch.from_numpy(np.concatenate([p["codes"] for p in P])).to(dev)
    idx = move_index(codes, glob[:, 14].bool()[rows])
    L = int(n.max())
    col = torch.arange(len(codes), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    lp = torch.full((len(P), L), float("-inf"), device=dev)
    lp[rows, col] = pl[rows, idx].float()
    lq = torch.full((len(P), L), -30.0, device=dev)
    lq[rows, col] = ql[rows, idx].float()
    mask = torch.zeros((len(P), L), dtype=torch.bool, device=dev)
    mask[rows, col] = True
    return lp, lq, vl.float(), mask


def batch_in(P, dev):
    boards = torch.from_numpy(np.stack([p["board"] for p in P])).to(dev)
    return decode_board(boards)


def distill_loss(s, t, mask):
    """Exit (s) vs full (t), each (lp, lq, lv): policy KL + Q BCE (legal moves) + value CE."""
    tp = t[0].softmax(1)
    kl = (tp * (torch.log(tp.clamp_min(1e-12)) - s[0].log_softmax(1).masked_fill(~mask, 0))).masked_fill(~mask, 0).sum(1).mean()
    tq = torch.sigmoid(t[1])
    bce = F.binary_cross_entropy_with_logits(s[1], tq, reduction="none").masked_fill(~mask, 0).sum() / mask.sum()
    ce = -(t[2].softmax(1) * s[2].log_softmax(1)).sum(1).mean()
    return kl + bce + ce, (float(kl.detach()), float(bce.detach()), float(ce.detach()))


def metrics(outs, full, P, mask):
    """outs / full: (lp, lq, lv) per-legal logits on the val set (CPU tensors); P: positions with sfw."""
    centers = (torch.arange(VALUE_BINS, dtype=torch.float32) + 0.5) / VALUE_BINS
    L = mask.shape[1]
    sfw = torch.full((len(P), L), -1.0)
    for i, p in enumerate(P):
        sfw[i, :len(p["sfw"])] = torch.from_numpy(p["sfw"]).float()
    best = sfw.max(1).values

    def read(o):
        q = torch.sigmoid(o[1]).masked_fill(~mask, -1.0)
        leaf = q.max(1).values
        aq, ap = q.argmax(1), o[0].argmax(1)
        v = (o[2].softmax(1) * centers).sum(1)
        return leaf, aq, ap, v

    lf, aqf, apf, vf = read(full)
    le, aqe, ape, ve = read(outs)
    ar = torch.arange(len(P))
    r = lambda x: round(float(x), 5)
    return {"vs_full": {"top1_policy_agree": r((ape == apf).float().mean()), "argmax_q_agree": r((aqe == aqf).float().mean()),
                        "leaf_abs_mean": r((le - lf).abs().mean()), "leaf_rmse": r(((le - lf) ** 2).mean().sqrt()),
                        "value_abs_mean": r((ve - vf).abs().mean())},
            "vs_sf": {"leaf_rmse": r(((le - best) ** 2).mean().sqrt()), "leaf_bias": r((le - best).mean()),
                      "q_regret": r((best - sfw[ar, aqe]).mean()), "policy_regret": r((best - sfw[ar, ape]).mean()),
                      "q_best_share": r((sfw[ar, aqe] >= best - 1e-9).float().mean())}}


@torch.no_grad()
def collect(net, exits, dev, P, ks, bs=512, untrained=None):
    """Per-legal logits on P for the full net and every exit (and the untrained final heads at each K)."""
    res = {"full": [], **{k: [] for k in ks}, **({f"u{k}": [] for k in ks} if untrained is not None else {})}
    masks = []
    for s in range(0, len(P), bs):
        B = P[s:s + bs]
        pieces, glob, ep = batch_in(B, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x, occ = embed(net, pieces, glob, ep)
            for i, layer in enumerate(net.layers):
                x = run_layer(net, layer, x, occ)
                if i + 1 in ks:
                    lp, lq, lv, m = legal(*exits[i + 1](x), B, dev, glob)
                    res[i + 1].append((lp.cpu(), lq.cpu(), lv.cpu()))
                    if untrained is not None:
                        res[f"u{i + 1}"].append(tuple(t.cpu() for t in legal(*untrained(x), B, dev, glob)[:3]))
            pl, ql, vl = net(pieces, glob, ep)
            lp, lq, lv, m = legal(pl, ql, vl, B, dev, glob)
        res["full"].append((lp.cpu(), lq.cpu(), lv.cpu()))
        masks.append(m.cpu())
    L = max(m.shape[1] for m in masks)
    pad = lambda t, v: F.pad(t, (0, L - t.shape[1]), value=v)
    out = {k: (torch.cat([pad(a[0], float("-inf")) for a in v]), torch.cat([pad(a[1], -30.0) for a in v]),
               torch.cat([a[2] for a in v])) for k, v in res.items()}
    return out, torch.cat([pad(m, False) for m in masks])


@torch.no_grad()
def cost(net, exits, dev, P, ks, reps=40):
    """Median eager bf16 time of a batch-64 forward: through K layers + exit K, and the full forward."""
    if dev.type != "cuda":
        return {}
    pieces, glob, ep = batch_in(P[:64], dev)

    def t(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            a = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - a)
        return float(np.median(ts))

    def upto(k):
        def fn():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x, occ = embed(net, pieces, glob, ep)
                for layer in net.layers[:k]:
                    x = run_layer(net, layer, x, occ)
                exits[k](x)
        return fn

    def full():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            net(pieces, glob, ep)
    tf = t(full)
    return {"full_ms": round(1000 * tf, 3), **{f"exit{k}": {"ms": round(1000 * t(upto(k)), 3),
                                                          "ratio": round(t(upto(k)) / tf, 4)} for k in ks}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exits", default="5,7,9,11")
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--n-val", type=int, default=20_000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--pack", default="packed/train")
    ap.add_argument("--total", type=int, default=520_432_900)
    ap.add_argument("--head", type=int, default=64_000_000)
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--consumed", type=int, default=500_000 * 256)
    ap.add_argument("--margin", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=256)
    ap.add_argument("--local", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    ks = [int(k) for k in a.exits.split(",")]
    dev = torch.device(a.device)
    net = load(a.ckpt, dev)
    assert not net.cfg.perm_groups and not getattr(net.cfg, "los_bias", False) and net.act is None, "non-perm path only"
    assert all(1 <= k < len(net.layers) for k in ks), (ks, len(net.layers))
    for p in net.parameters():
        p.requires_grad_(False)
    N = a.n_train + a.n_val
    g = QP.unseen(N, a.seed, a.total, a.head, a.ranks, a.consumed, a.margin)
    rd = QP.Local(a.local) if a.local else QP.Remote()
    done_n = [0]

    def fetch_count(x):
        r = fetch_retry(rd, int(x), a)
        done_n[0] += 1
        if done_n[0] % 10000 == 0:
            print(f"fetched {done_n[0]} of {N} ({time.time() - t0:.0f} s)", flush=True)
        return r

    print(f"fetching {N} positions with {a.workers} workers", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        pos = list(ex.map(fetch_count, g))
    lost = sum(p is None for p in pos)
    if lost > 0.005 * N:
        raise SystemExit(f"exit_probe: {lost} of {N} positions unreadable after retries (> 0.5%)")
    pos = [p for p in pos if p is not None and len(p["codes"]) > 0]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(pos))
    va = [pos[i] for i in perm[:a.n_val]]
    tr = [pos[i] for i in perm[a.n_val:]]
    print(f"{len(pos)} positions ({len(tr)} train, {len(va)} val), {lost} unreadable ({time.time() - t0:.0f} s)", flush=True)
    torch.manual_seed(a.seed)
    exits = {k: Exit(net).to(dev).float() for k in ks}
    untrained = Exit(net).to(dev).float().eval()
    params = [p for e in exits.values() for p in e.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * (len(tr) // a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    log, step = [], 0
    for ep in range(a.epochs):
        order = rng.permutation(len(tr))
        for s in range(0, len(order) - a.bs + 1, a.bs):
            B = [tr[i] for i in order[s:s + a.bs]]
            pieces, glob, ep_sq = batch_in(B, dev)
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                x, occ = embed(net, pieces, glob, ep_sq)
                xs = {}
                for i, layer in enumerate(net.layers):
                    x = run_layer(net, layer, x, occ)
                    if i + 1 in ks:
                        xs[i + 1] = x.detach()
                tl = legal(*net(pieces, glob, ep_sq), B, dev, glob)
            t = tuple(v.detach() for v in tl[:3]); mask = tl[3]
            total, parts = 0.0, {}
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                for k in ks:
                    so = legal(*exits[k](xs[k]), B, dev, glob)
                    l, pr = distill_loss(so[:3], t, mask)
                    total = total + l; parts[k] = pr
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0 or step == 1:
                row = {"step": step, "epoch": ep, **{f"exit{k}": [round(v, 4) for v in parts[k]] for k in ks}}
                log.append(row)
                print(json.dumps(row), f"({time.time() - t0:.0f} s)", flush=True)
    for e in exits.values():
        e.eval()
    outs, mask = collect(net, exits, dev, va, ks, untrained=untrained)
    res = {"ckpt": a.ckpt, "layers": len(net.layers), "exits": ks, "n_train": len(tr), "n_val": len(va),
           "epochs": a.epochs, "steps": step, "lr": a.lr, "dropped_unreadable": int(lost),
           "full": metrics(outs["full"], outs["full"], va, mask)["vs_sf"],
           "exit": {k: metrics(outs[k], outs["full"], va, mask) for k in ks},
           "untrained": {k: metrics(outs[f"u{k}"], outs["full"], va, mask) for k in ks},
           "cost": cost(net, exits, dev, va, ks), "train_log": log}
    pcs = np.array([int((batch_in([p], torch.device("cpu"))[0] != 0).sum()) for p in va])
    res["by_phase"] = {}
    for nm, m in (("pieces<=12", pcs <= 12), ("pieces13-24", (pcs >= 13) & (pcs <= 24)), ("pieces>=25", pcs >= 25)):
        idx = torch.from_numpy(np.flatnonzero(m))
        if len(idx) < 50:
            continue
        sub = [va[i] for i in idx.tolist()]
        sl = lambda o: tuple(t[idx] for t in o)
        res["by_phase"][nm] = {"n": int(len(idx)), "full": metrics(sl(outs["full"]), sl(outs["full"]), sub, mask[idx])["vs_sf"],
                               **{f"exit{k}": metrics(sl(outs[k]), sl(outs["full"]), sub, mask[idx]) for k in ks}}
    fl = res["full"]
    gate = {}
    for k in ks:
        e, c = res["exit"][k]["vs_sf"], res["cost"].get(f"exit{k}", {}).get("ratio")
        gate[k] = {"cost": c, "leaf_rmse_x": round(e["leaf_rmse"] / fl["leaf_rmse"], 4),
                   "q_regret_x": round(e["q_regret"] / fl["q_regret"], 4) if fl["q_regret"] > 0 else None}
        gate[k]["pass"] = bool(c is not None and c <= 0.65 and gate[k]["leaf_rmse_x"] <= 1.10
                               and gate[k]["q_regret_x"] is not None and gate[k]["q_regret_x"] <= 1.25)
    res["gate"] = {"rule": "cost <= 0.65, leaf RMSE vs SF <= 1.10 x full, argmax-Q regret <= 1.25 x full", "per_exit": gate,
                   "pass": any(v["pass"] for v in gate.values())}
    res["secs"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1)
    torch.save({"exits": {k: e.state_dict() for k, e in exits.items()}, "ks": ks}, os.path.splitext(a.out)[0] + ".pt")
    print(json.dumps({"full": fl, "exit": {k: res["exit"][k] for k in ks}, "cost": res["cost"], "gate": res["gate"]}, indent=1))
    print(f"EXIT PROBE {'PASS' if res['gate']['pass'] else 'FAIL'} ({res['secs']:.0f} s)")


if __name__ == "__main__":
    main()

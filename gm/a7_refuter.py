"""V10 A7 stages 2-3 (2026-11-08): the refuter. A small net that flags SF replies v6 underrates.

Data: a7_refdata.py's records (labels/a7/pNN.jsonl). One example per non-terminal candidate child (SF to move):
its legal replies with v6's prior p and Q q (SF's POV), and SF's W - L per reply sq (SF's POV, v6's Q scale).
  danger label y(m) = 1 when reply m is one of SF's best (sq(m) >= max sq - EPS) and v6 underrates it
                      (sq(m) - q(m) >= TAU): the reply search should be made to look at.
Model: a small MambaGM (ray scan, v5's design) or its attention twin; per reply
  qref(m)   = 2 sigmoid(Q head) - 1, regressed on sq (dense signal: SF's view of every reply);
  danger(m) = policy-head logit + a q(m) + b qref(m) + c log p(m) + d  (a..d learned scalars: the net sees v6's
              numbers linearly, so it only has to learn where they are wrong), BCE on y with pos_weight.
SF's numbers train only this detector; it never changes a value in search (plan design rule 2).

Stage 3 (offline, held-out games, hash(g) % 10 == 0): per-reply AUC; among children with a danger reply, how often one
is in the top 1 / 2 by the refuter vs by v6's prior, by v6's Q, and at random; the child switch (max danger) AUC.
Offline numbers are bug checks and a go/no-go for building stage 4, never an adoption (games decide).

    python a7_refuter.py pack OUT.npz L1.jsonl [L2.jsonl ...]
    python a7_refuter.py train DATA.npz OUTDIR [--arch mamba|attn] [--epochs 6] [--batch 512] [--lr 1e-3]
    python a7_refuter.py eval DATA.npz CKPT [CKPT ...]
"""
import argparse, hashlib, json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))

TAU, EPS = 0.25, 0.05
WHY = {"big": 0, "dis": 1, "quiet": 2}
ARCH = {"mamba": dict(d_model=256, n_layer=6, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0, scan_mode="xknight"),
        "attn": dict(d_model=160, n_layer=4, d_state=16, expand=1, mimo_p=1, mlp_mult=1.0, scan_mode="xknight",
                     attn_layers="all")}


def sq_of(sfq, cp):
    """SF's W - L in [-1, 1]; from centipawns (SF's 100 cp ~ 50% win) when the engine gave no WDL."""
    if sfq is not None:
        return sfq / 1000.0
    return math.tanh(cp / 250.0)


def pack(out, files):
    import chess
    import mars_tree
    keys, cnt, codes, p, q, sq, cp, v, why, played, rank, gid, val = ([] for _ in range(13))
    nroot = 0
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.endswith("\n"):
                continue
            r = json.loads(line)
            nroot += 1
            g = int(hashlib.md5(r["g"].encode()).hexdigest()[:8], 16)
            for ci, c in enumerate(r["cands"]):
                ch = c["child"]
                if "term" in ch or "sf" not in ch or any(x is None for x in ch["sf"]):
                    continue
                t = mars_tree.gmcore.Tree(ch["fen"], None)
                cd = np.asarray(t.root_legal(), np.int64)
                assert [mars_tree._uci(int(x)) for x in cd] == ch["r"], ("reply order", r["g"], r["k"])
                keys.append(np.frombuffer(t.root_key(), np.uint8))
                cnt.append(len(cd)); codes.append(cd.astype(np.uint16))
                p.append(np.asarray(ch["p"], np.float32)); q.append(np.asarray(ch["q"], np.float32))
                sfq = ch.get("sfq") or [None] * len(cd)
                sq.append(np.asarray([sq_of(a, b) for a, b in zip(sfq, ch["sf"])], np.float32))
                cp.append(np.asarray(ch["sf"], np.int32)); v.append(ch["v"])
                why.append(WHY[r["why"]]); played.append(c["m"] == r["played"]); rank.append(ci)
                gid.append(g); val.append(g % 10 == 0)
    off = np.r_[0, np.cumsum(cnt)].astype(np.int64)
    np.savez(out, keys=np.stack(keys), cnt=np.asarray(cnt, np.int32), off=off, codes=np.concatenate(codes),
             p=np.concatenate(p), q=np.concatenate(q), sq=np.concatenate(sq), cp=np.concatenate(cp),
             v=np.asarray(v, np.float32), why=np.asarray(why, np.int8), played=np.asarray(played, bool),
             rank=np.asarray(rank, np.int8), gid=np.asarray(gid, np.int64), val=np.asarray(val, bool))
    y = labels(np.load(out))
    print(f"pack: {nroot} roots -> {len(cnt)} children ({int(np.sum(val))} held out), {off[-1]} replies; "
          f"danger replies {int(y.sum())} ({y.mean():.3%}), children with one "
          f"{np.mean(np.add.reduceat(y, off[:-1]) > 0):.2%}", flush=True)


def labels(D):
    off, sq, q = D["off"], D["sq"], D["q"]
    best = np.repeat(np.maximum.reduceat(sq, off[:-1]), D["cnt"])
    return ((sq >= best - EPS) & (sq - q >= TAU)).astype(np.float32)


def build(arch, dev):
    from model import MambaGM, GMConfig
    import torch
    cfg = GMConfig(**ARCH[arch], use_triton_scan=dev.type == "cuda")
    m = MambaGM(cfg).to(dev)
    m.mix = torch.nn.Parameter(torch.tensor([-4.0, 4.0, 0.0, -2.0], device=dev))   # a q, b qref, c log p, d
    return m


def forward(m, D, idx, dev, y_all=None):
    """children idx -> (danger logits, qref, mask, padded q / sq / p / y), (B, Lb) tensors."""
    import torch
    from loader import move_index
    from mars_tree import decode_board_graph
    from model import amp_dtype
    cnt = D["cnt"][idx]; Lb = int(cnt.max()); B = len(idx)
    off = D["off"]
    rows = np.repeat(np.arange(B), cnt)
    cols = np.concatenate([np.arange(c) for c in cnt])
    src = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])

    def pad(a, fill=0.0, dt=np.float32):
        o = np.full((B, Lb), fill, dt); o[rows, cols] = a[src]; return torch.from_numpy(o).to(dev)
    codes = pad(D["codes"].astype(np.int64), 0, np.int64)
    mask = torch.from_numpy(np.arange(Lb)[None, :] < cnt[:, None]).to(dev)
    keys = torch.from_numpy(D["keys"][idx].astype(np.int64)).to(dev)
    pieces, glob, ep = decode_board_graph(keys)
    with torch.autocast(dev.type, dtype=amp_dtype(), enabled=dev.type == "cuda"):
        pol, qh, _ = m(pieces, glob, ep)
    mi = move_index(codes, glob[:, 14].bool().unsqueeze(1).expand_as(codes))
    hp, hq = pol.float().gather(1, mi), qh.float().gather(1, mi)
    qref = 2 * torch.sigmoid(hq) - 1
    q6, p6, sq = pad(D["q"]), pad(D["p"], 1.0), pad(D["sq"])
    a, b, c, d = m.mix
    danger = hp + a * q6 + b * qref + c * torch.log(p6.clamp_min(1e-6)) + d
    y = pad(y_all) if y_all is not None else None
    return danger, qref, mask, q6, sq, p6, y


def load_refuter(ck, dev):
    """A trained refuter (train()'s checkpoint), in eval mode, on dev. -> (model, meta)."""
    import torch
    s = torch.load(ck, map_location=dev)
    m = build(s["arch"], dev)
    m.load_state_dict(s["state"])
    m.eval()
    return m, {k: s.get(k) for k in ("arch", "epoch", "tau", "eps")}


def infer(m, keys, codes, p, q, dev):
    """Search-time use (stage 4): positions (keys (n, 35) uint8; per position its legal codes and v6's RAW prior and Q
    per code, the mover's view) -> per position the danger probability per code, in the given order."""
    import torch
    cnt = np.asarray([len(c) for c in codes], np.int32)
    D = {"keys": np.asarray(keys, np.uint8), "cnt": cnt, "off": np.r_[0, np.cumsum(cnt)].astype(np.int64),
         "codes": np.concatenate(codes).astype(np.int64), "p": np.concatenate(p).astype(np.float32),
         "q": np.concatenate(q).astype(np.float32)}
    D["sq"] = np.zeros_like(D["q"])
    with torch.no_grad():
        danger, _, mask, *_ = forward(m, D, np.arange(len(cnt)), dev)
        pr = torch.sigmoid(danger.float()).cpu().numpy()
    return [pr[i, :cnt[i]] for i in range(len(cnt))]


def train(data, outdir, arch, epochs, batch, lr, seed):
    import torch
    torch.manual_seed(seed)
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda" and arch == "mamba":
        import model as _model
        _model.RAY_TRAIN = True
    D = dict(np.load(data))
    y_all = labels(D)
    tr = np.flatnonzero(~D["val"]); va = np.flatnonzero(D["val"])
    pw = float((1 - y_all.mean()) / max(y_all.mean(), 1e-6)) ** 0.5     # sqrt balance: rare positives, not overweighted
    m = build(arch, dev)
    npar = sum(x.numel() for x in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr) / batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    print(f"train {arch}: {npar / 1e6:.2f}M params, {len(tr)} train / {len(va)} held-out children, pos_weight {pw:.1f}, "
          f"{steps} steps on {dev}", flush=True)
    t0, k = time.time(), 0
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            danger, qref, mask, q6, sq, p6, y = forward(m, D, idx, dev, y_all)
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                danger[mask], y[mask], pos_weight=torch.tensor(pw, device=dev))
            mse = ((qref - sq) ** 2)[mask].mean()
            loss = bce + mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sch.step(); k += 1
            if k % 200 == 0:
                print(f"  step {k}/{steps} ep {ep} bce {bce.item():.4f} mse {mse.item():.4f} "
                      f"mix {[round(x, 2) for x in m.mix.tolist()]} {(time.time() - t0) / 60:.1f} min", flush=True)
        ck = os.path.join(outdir, f"refuter_{arch}.pt")
        torch.save({"arch": arch, "cfg": ARCH[arch], "state": m.state_dict(), "epoch": ep, "tau": TAU, "eps": EPS}, ck)
        res = evaluate(D, y_all, va, m, dev)
        res.update(arch=arch, epoch=ep, params=npar)
        print("  held-out:", json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(outdir, f"refuter_{arch}_eval.json"), "w"), indent=1)
    return res


def auc(score, y):
    o = np.argsort(score, kind="stable"); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return float((r[y > 0].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def evaluate(D, y_all, va, m, dev, batch=1024):
    import torch
    m.eval()
    off, cnt = D["off"], D["cnt"]
    sc = np.zeros(len(D["q"]), np.float32); qr = np.zeros(len(D["q"]), np.float32)
    with torch.no_grad():
        for s in range(0, len(va), batch):
            idx = va[s:s + batch]
            danger, qref, mask, *_ = forward(m, D, idx, dev)
            src = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
            sc[src] = danger[mask].float().cpu().numpy(); qr[src] = qref[mask].float().cpu().numpy()
    src = np.concatenate([np.arange(off[i], off[i + 1]) for i in va])
    y = y_all[src]
    res = {"replies": int(len(src)), "danger_rate": round(float(y.mean()), 4), "auc_reply": round(auc(sc[src], y), 4),
           "auc_reply_v6prior": round(auc(D["p"][src], y), 4), "auc_reply_v6q": round(auc(D["q"][src], y), 4),
           "qref_mse": round(float(np.mean((qr[src] - D["sq"][src]) ** 2)), 4),
           "v6q_mse": round(float(np.mean((D["q"][src] - D["sq"][src]) ** 2)), 4)}
    hit = {k: {"refuter": 0, "v6prior": 0, "v6q": 0, "random": 0.0} for k in (1, 2)}
    npos, cs, cy = 0, [], []
    for i in va:
        a, b = off[i], off[i + 1]
        yy = y_all[a:b]
        cs.append(float(sc[a:b].max())); cy.append(float(yy.max()))
        if yy.max() == 0:
            continue
        npos += 1
        for k in (1, 2):
            for name, s in (("refuter", sc[a:b]), ("v6prior", D["p"][a:b]), ("v6q", D["q"][a:b])):
                hit[k][name] += int(yy[np.argsort(-s, kind="stable")[:k]].max() > 0)
            hit[k]["random"] += 1 - math.comb(int(b - a - yy.sum()), k) / math.comb(int(b - a), k) if b - a >= k else 1.0
    res["children_with_danger"] = npos
    res["top1"] = {n: round(v / max(npos, 1), 4) for n, v in hit[1].items()}
    res["top2"] = {n: round(v / max(npos, 1), 4) for n, v in hit[2].items()}
    res["auc_child_switch"] = round(auc(np.asarray(cs), np.asarray(cy)), 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a1 = sp.add_parser("pack"); a1.add_argument("out"); a1.add_argument("files", nargs="+")
    a2 = sp.add_parser("train"); a2.add_argument("data"); a2.add_argument("outdir")
    a2.add_argument("--arch", default="mamba", choices=tuple(ARCH)); a2.add_argument("--epochs", type=int, default=6)
    a2.add_argument("--batch", type=int, default=512); a2.add_argument("--lr", type=float, default=1e-3)
    a2.add_argument("--seed", type=int, default=0)
    a3 = sp.add_parser("eval"); a3.add_argument("data"); a3.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.out, a.files)
    elif a.cmd == "train":
        train(a.data, a.outdir, a.arch, a.epochs, a.batch, a.lr, a.seed)
    else:
        import torch
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        D = dict(np.load(a.data)); y_all = labels(D); va = np.flatnonzero(D["val"])
        for ck in a.ckpts:
            s = torch.load(ck, map_location=dev)
            m = build(s["arch"], dev); m.load_state_dict(s["state"])
            print(ck, json.dumps(evaluate(D, y_all, va, m, dev)), flush=True)


if __name__ == "__main__":
    main()

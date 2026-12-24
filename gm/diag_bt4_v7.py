"""Head-to-head diagnostic: BT4-it332 vs v6 vs v7 1M across ALL heads of the same trunk:
  - v7_wdl    : current leaf evaluator (trained on poisoned root_q)
  - v7_qst    : short-term value head (trained on Lc0 V7 q_st, mean -0.011)
  - v7_q_pol  : Q_head(argmax_legal(pol)) (trained directly on best_q!)
  - v7_q_max  : max_legal Q_head (trained on best_q/played_q)
  - v7_q_mix  : sum_legal softmax(pol) * Q_head
  - parent-level Q_head move ranking at root (v6_q_parent, v7_q_parent)

Evaluated on BOTH relabel_n400_5s (unbiased general, n=400) and rl_lwa/b/c (SF19 loss windows, n=1,831),
with 1,000-resample paired bootstrap 95% CIs vs BT4 and vs v7_wdl.
"""
import argparse, json, os, sys, time
import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402
from model import value_from_bins  # noqa: E402


def load_positions(paths):
    out = []
    for path in paths:
        d = json.load(open(path, encoding="utf-8"))
        tag = os.path.basename(path)
        for p in d["positions"]:
            new = p.get("new") or {}
            if len(new) < 2:
                continue
            ms = sorted(new)
            b = chess.Board(p["fen"])
            win = np.array([new[u] for u in ms], np.float64)
            child_fens, child_term = [], []
            for u in ms:
                b.push_uci(u)
                if b.is_checkmate():
                    child_fens.append(None)
                    child_term.append(0.0)
                elif b.is_stalemate() or b.is_insufficient_material() or b.can_claim_fifty_moves():
                    child_fens.append(None)
                    child_term.append(0.5)
                else:
                    child_fens.append(b.fen())
                    child_term.append(None)
                b.pop()
            out.append({
                "src": tag,
                "fen": p["fen"],
                "board": np.frombuffer(board_key(p["fen"]), np.uint8).copy(),
                "moves": ms,
                "codes": np.array([move_code(u) for u in ms], np.int64),
                "win": win,
                "sf_best_i": int(np.argmax(win)),
                "child_fens": child_fens,
                "child_term": child_term,
            })
    return out


def collect_unique_children(pos):
    uniq_fens = {}
    for p in pos:
        for cf in p["child_fens"]:
            if cf is not None and cf not in uniq_fens:
                uniq_fens[cf] = len(uniq_fens)
    fens_list = [None] * len(uniq_fens)
    for f, i in uniq_fens.items():
        fens_list[i] = f
    boards = np.zeros((len(fens_list), 35), np.uint8)
    legal_codes = []
    for i, f in enumerate(fens_list):
        boards[i] = np.frombuffer(board_key(f), np.uint8)
        b = chess.Board(f)
        legal_codes.append(np.array([move_code(m.uci()) for m in b.legal_moves], np.int64))
    return uniq_fens, fens_list, boards, legal_codes


def eval_bt4_all(net_path, pos, child_fens_list, batch=512):
    import lczero.backends as lb
    w = lb.Weights(net_path)
    pybind = type(lb.Backend).__name__ == "pybind11_type"
    be = lb.Backend(w, "cuda-fp16", f"gpu=0,max_batch={batch}")

    pols, vs = [], []
    for s in range(0, len(pos), batch):
        P = pos[s:s + batch]
        gss = [lb.GameState(p["fen"]) for p in P]
        inps = [g.as_input(be) for g in gss]
        outs = be.evaluate(inps) if pybind else be.evaluate(*inps)
        for p, g, o in zip(P, gss, outs):
            mv_to_idx = dict(zip(g.moves(), g.policy_indices()))
            idxs = [mv_to_idx[u] for u in p["moves"]]
            raw = np.array(o.p_raw(idxs) if pybind else o.p_raw(*idxs), dtype=np.float64)
            raw -= raw.max()
            pr = np.exp(raw)
            pr /= pr.sum()
            pols.append(pr)
            vs.append(0.5 * (1.0 + float(o.q())))

    cvs = np.zeros(len(child_fens_list), np.float64)
    for s in range(0, len(child_fens_list), batch):
        F = child_fens_list[s:s + batch]
        gss = [lb.GameState(f) for f in F]
        inps = [g.as_input(be) for g in gss]
        outs = be.evaluate(inps) if pybind else be.evaluate(*inps)
        for j, o in enumerate(outs):
            cvs[s + j] = 0.5 * (1.0 + float(o.q()))
    return pols, np.array(vs, np.float64), cvs


@torch.no_grad()
def eval_gm_multihead(ckpt_path, dev, pos, child_boards, child_legal_codes, bs=512):
    net = load(ckpt_path, dev)
    net.eval()
    core = getattr(net, "_orig_mod", net)
    has_wdl = getattr(core, "wdl_head", None) is not None
    has_qst = getattr(core, "qst_head", None) is not None

    pols = []
    qvecs = []
    heads_p = {"bins": [], "q_pol": [], "q_max": [], "q_mix": []}
    if has_wdl:
        heads_p["wdl"] = []
    if has_qst:
        heads_p["qst"] = []

    for s in range(0, len(pos), bs):
        P = pos[s:s + bs]
        boards = torch.from_numpy(np.stack([p["board"] for p in P])).to(dev)
        n = torch.tensor([len(p["codes"]) for p in P], device=dev)
        rows = torch.repeat_interleave(torch.arange(len(P), device=dev), n)
        codes = torch.from_numpy(np.concatenate([p["codes"] for p in P])).to(dev)
        pieces, glob, ep = decode_board(boards)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = net(pieces, glob, ep, extras=True)
        vb = value_from_bins(o["value"]).cpu().numpy()
        vw = None
        if has_wdl:
            wp = o["wdl"].float().softmax(-1)
            vw = (wp[:, 0] + 0.5 * wp[:, 1]).cpu().numpy()
        vqst = value_from_bins(o["qst"]).cpu().numpy() if has_qst else None
        idx = move_index(codes, glob[:, 14].bool()[rows])
        pm = o["pol"][rows, idx].float().cpu().numpy()
        qm = torch.sigmoid(o["q"][rows, idx].float()).cpu().numpy()
        off = 0
        for bi, p in enumerate(P):
            k = len(p["codes"])
            lg = pm[off:off + k].astype(np.float64)
            qv = qm[off:off + k].astype(np.float64)
            off += k
            lg -= lg.max()
            pr = np.exp(lg)
            pr /= pr.sum()
            pols.append(pr)
            qvecs.append(qv)
            heads_p["bins"].append(float(vb[bi]))
            heads_p["q_pol"].append(float(qv[int(np.argmax(pr))]))
            heads_p["q_max"].append(float(qv.max()))
            heads_p["q_mix"].append(float((pr * qv).sum()))
            if has_wdl:
                heads_p["wdl"].append(float(vw[bi]))
            if has_qst:
                heads_p["qst"].append(float(vqst[bi]))

    heads_p = {k: np.array(v, np.float64) for k, v in heads_p.items()}
    N_c = len(child_boards)
    heads_c = {k: np.zeros(N_c, np.float64) for k in heads_p}

    for s in range(0, N_c, bs):
        e = min(N_c, s + bs)
        cb = torch.from_numpy(child_boards[s:e]).to(dev)
        lens = [len(child_legal_codes[i]) for i in range(s, e)]
        n = torch.tensor(lens, device=dev)
        rows = torch.repeat_interleave(torch.arange(e - s, device=dev), n)
        codes = torch.from_numpy(np.concatenate([child_legal_codes[i] for i in range(s, e)])).to(dev)
        pieces, glob, ep = decode_board(cb)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = net(pieces, glob, ep, extras=True)
        heads_c["bins"][s:e] = value_from_bins(o["value"]).cpu().numpy()
        if has_wdl:
            wp = o["wdl"].float().softmax(-1)
            heads_c["wdl"][s:e] = (wp[:, 0] + 0.5 * wp[:, 1]).cpu().numpy()
        if has_qst:
            heads_c["qst"][s:e] = value_from_bins(o["qst"]).cpu().numpy()
        idx = move_index(codes, glob[:, 14].bool()[rows])
        pm = o["pol"][rows, idx].float().cpu().numpy()
        qm = torch.sigmoid(o["q"][rows, idx].float()).cpu().numpy()
        off = 0
        for bi, k in enumerate(lens):
            lg = pm[off:off + k].astype(np.float64)
            qv = qm[off:off + k].astype(np.float64)
            off += k
            lg -= lg.max()
            pr = np.exp(lg)
            pr /= pr.sum()
            heads_c["q_pol"][s + bi] = float(qv[int(np.argmax(pr))])
            heads_c["q_max"][s + bi] = float(qv.max())
            heads_c["q_mix"][s + bi] = float((pr * qv).sum())

    del net
    torch.cuda.empty_cache()
    return pols, qvecs, heads_p, heads_c


def per_pos_leaf(pols, vs, cvs, pos, uniq_fens):
    N = len(pos)
    sf_v = np.zeros(N)
    zsum_sf = np.zeros(N)
    c_reg = np.zeros(N)
    c_pair_acc = np.full(N, np.nan)
    c_corr = np.full(N, np.nan)
    for i, p in enumerate(pos):
        w = p["win"]
        sf_v[i] = w.max()
        reg = w.max() - w
        k = len(w)
        cv = np.zeros(k)
        for j in range(k):
            cv[j] = p["child_term"][j] if p["child_fens"][j] is None else cvs[uniq_fens[p["child_fens"][j]]]
        zsum_sf[i] = 2.0 * (vs[i] + cv[p["sf_best_i"]] - 1.0)
        pv = 1.0 - cv
        c_reg[i] = reg[int(np.argmax(pv))]
        dw = w[:, None] - w[None, :]
        dp = pv[:, None] - pv[None, :]
        m = dw >= 0.05
        if m.any():
            c_pair_acc[i] = float(np.mean(dp[m] > 0) + 0.5 * np.mean(dp[m] == 0))
        if np.std(w) > 1e-6 and np.std(pv) > 1e-6:
            c_corr[i] = float(np.corrcoef(w, pv)[0, 1])
    return {"sf_v": sf_v, "v": vs, "zsum_sf": zsum_sf, "c_reg": c_reg, "c_pair_acc": c_pair_acc, "c_corr": c_corr}


def per_pos_parent_q(qvecs, pos):
    N = len(pos)
    q_reg = np.zeros(N)
    q_pair = np.full(N, np.nan)
    q_corr = np.full(N, np.nan)
    for i, p in enumerate(pos):
        w = p["win"]
        reg = w.max() - w
        qv = qvecs[i]
        q_reg[i] = reg[int(np.argmax(qv))]
        dw = w[:, None] - w[None, :]
        dq = qv[:, None] - qv[None, :]
        m = dw >= 0.05
        if m.any():
            q_pair[i] = float(np.mean(dq[m] > 0) + 0.5 * np.mean(dq[m] == 0))
        if np.std(w) > 1e-6 and np.std(qv) > 1e-6:
            q_corr[i] = float(np.corrcoef(w, qv)[0, 1])
    return {"q_reg": q_reg, "q_pair": q_pair, "q_corr": q_corr}


def boot_ci(a, b, n_boot=1000, seed=42):
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if len(d) < 5:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return (float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def run_dataset(label, pos, bt4_path, v6_path, v7_path, dev):
    print(f"\n==================== DATASET: {label} (n={len(pos)}) ====================", flush=True)
    t0 = time.time()
    uniq_fens, child_fens_list, child_boards, child_legal_codes = collect_unique_children(pos)
    print(f"Unique non-terminal children: {len(child_fens_list):,} (prepped in {time.time() - t0:.1f}s)", flush=True)

    mdata = {}
    t1 = time.time()
    b_pols, b_vs, b_cvs = eval_bt4_all(bt4_path, pos, child_fens_list)
    mdata["bt4"] = per_pos_leaf(b_pols, b_vs, b_cvs, pos, uniq_fens)
    print(f"  bt4 done in {time.time() - t1:.1f}s", flush=True)

    t1 = time.time()
    v6_pols, v6_qvecs, v6_hp, v6_hc = eval_gm_multihead(v6_path, dev, pos, child_boards, child_legal_codes)
    mdata["v6_bins"] = per_pos_leaf(v6_pols, v6_hp["bins"], v6_hc["bins"], pos, uniq_fens)
    mdata["v6_q_pol"] = per_pos_leaf(v6_pols, v6_hp["q_pol"], v6_hc["q_pol"], pos, uniq_fens)
    v6_qp = per_pos_parent_q(v6_qvecs, pos)
    print(f"  v6 done in {time.time() - t1:.1f}s", flush=True)

    t1 = time.time()
    v7_pols, v7_qvecs, v7_hp, v7_hc = eval_gm_multihead(v7_path, dev, pos, child_boards, child_legal_codes)
    for hk in ("wdl", "qst", "q_pol", "q_max", "q_mix"):
        if hk in v7_hp:
            mdata[f"v7_{hk}"] = per_pos_leaf(v7_pols, v7_hp[hk], v7_hc[hk], pos, uniq_fens)
    v7_qp = per_pos_parent_q(v7_qvecs, pos)
    print(f"  v7 done in {time.time() - t1:.1f}s", flush=True)

    sf_v = mdata["bt4"]["sf_v"]
    bins = [
        ("ALL", np.ones(len(pos), dtype=bool)),
        ("losing [0.00,0.25)", (sf_v >= 0.00) & (sf_v < 0.25)),
        ("worse  [0.25,0.425)", (sf_v >= 0.25) & (sf_v < 0.425)),
        ("equal  [0.425,0.575)", (sf_v >= 0.425) & (sf_v < 0.575)),
        ("ahead  [0.575,0.75)", (sf_v >= 0.575) & (sf_v < 0.75)),
        ("win    [0.75,1.00]", (sf_v >= 0.75) & (sf_v <= 1.001)),
    ]

    order = ["bt4", "v6_bins", "v6_q_pol", "v7_wdl", "v7_qst", "v7_q_pol", "v7_q_max", "v7_q_mix"]
    order = [k for k in order if k in mdata]
    out = {"n": len(pos), "bins": {}, "parent_q": {}, "boot_vs_v7_wdl": {}, "boot_vs_bt4": {}}

    print("\n--- 1. LEAF HEAD COMPARISON ACROSS EVAL BINS ---")
    for bname, mask in bins:
        cnt = int(mask.sum())
        if cnt < 3:
            continue
        out["bins"][bname] = {"n": cnt}
        bv = mdata["bt4"]["v"][mask]
        print(f"\n  Bin {bname} (n={cnt}):")
        for mn in order:
            d = mdata[mn]
            v = d["v"][mask]
            sf = d["sf_v"][mask]
            bias_sf = float(np.mean(v - sf))
            db_mae = float(np.mean(np.abs((v - bias_sf) - sf)))
            bias_bt4 = float(np.mean(v - bv))
            z_sf = float(np.mean(d["zsum_sf"][mask]))
            c_reg = float(np.mean(d["c_reg"][mask]))
            c_pa = float(np.nanmean(d["c_pair_acc"][mask]))
            c_co = float(np.nanmean(d["c_corr"][mask]))
            out["bins"][bname][mn] = {
                "bias_sf": round(bias_sf, 5), "bias_bt4": round(bias_bt4, 5), "db_mae": round(db_mae, 5),
                "zsum_sf_Q": round(z_sf, 5), "child_reg": round(c_reg, 5),
                "child_pair_acc": round(c_pa, 4), "child_corr": round(c_co, 4),
            }
            print(f"    {mn:<10} | bias_bt4={bias_bt4:+.4f} db_mae={db_mae:.4f} | Q+Q'={z_sf:+.4f} | "
                  f"ch_reg={c_reg:.4f} ch_pair={c_pa:.4f} ch_corr={c_co:.4f}")

    print("\n--- 2. DEPTH-0 PARENT Q_HEAD MOVE RANKING (NO CHILDREN NEEDED) ---")
    for name, qp in [("v6_q_parent", v6_qp), ("v7_q_parent", v7_qp)]:
        r, pa, co = float(np.mean(qp["q_reg"])), float(np.nanmean(qp["q_pair"])), float(np.nanmean(qp["q_corr"]))
        out["parent_q"][name] = {"q_reg": round(r, 5), "q_pair_acc": round(pa, 4), "q_corr": round(co, 4)}
        print(f"  {name:<12}: q_reg={r:.5f}  q_pair_acc={pa:.4f}  q_corr={co:.4f}")

    print("\n--- 3. PAIRED BOOTSTRAP 95% CIs ON ALL POSITIONS: CANDIDATE HEADS vs v7_wdl AND vs BT4 ---")
    for ref_name in ("v7_wdl", "bt4"):
        ref = mdata[ref_name]
        key_out = "boot_vs_" + ref_name
        print(f"\n  Delta vs {ref_name}:")
        for mn in [k for k in ("v7_qst", "v7_q_pol", "v7_q_max", "v7_q_mix") if k in mdata]:
            d = mdata[mn]
            out[key_out][mn] = {}
            parts = []
            for kname, am, ar in [
                ("zsum_sf_Q", d["zsum_sf"], ref["zsum_sf"]),
                ("child_reg", d["c_reg"], ref["c_reg"]),
                ("child_pair", d["c_pair_acc"], ref["c_pair_acc"]),
                ("child_corr", d["c_corr"], ref["c_corr"]),
            ]:
                mu, lo, hi = boot_ci(am, ar)
                out[key_out][mn][kname] = {"delta": round(mu, 5), "ci95": [round(lo, 5), round(hi, 5)]}
                parts.append(f"{kname}={mu:+.4f}[{lo:+.4f},{hi:+.4f}]")
            print(f"    {mn:<10}: " + "  ".join(parts))

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", nargs="+", required=True)
    ap.add_argument("--general", default=None)
    ap.add_argument("--bt4", required=True)
    ap.add_argument("--v6", required=True)
    ap.add_argument("--v7", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    report = {}
    if a.general and os.path.isfile(a.general):
        report["relabel_n400_5s"] = run_dataset("relabel_n400_5s (UNBIASED GENERAL)", load_positions([a.general]), a.bt4, a.v6, a.v7, dev)
    report["rl_lw"] = run_dataset("rl_lwa/b/c (LOSS WINDOWS)", load_positions(a.rl), a.bt4, a.v6, a.v7, dev)

    json.dump(report, open(a.out, "w"), indent=2)
    print("\nSaved full report to", a.out, flush=True)


if __name__ == "__main__":
    main()

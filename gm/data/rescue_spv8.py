"""V13 Rescue: Repair lc7merged/spv8_4m.* -> lc7merged/spv8_4m_r.* in one batched GPU pass (zero new self-play!).

Fixes all 3 bugs audited by Claude Opus (2026-12-08):
1. WDL head got ZERO gradients on 100% of spv8 rows (root_d=NaN -> wdlmask=False):
   Runs the per-game generating net (hist_k=8 via _gather_hist_rep) -> (W,D,L)_net, q_net = W-L,
   r = clamp(D_net / max(1 - |q_net|, 1e-4), 0, 1), and sets root_d = r * (1 - |root_q|),
   best_d = r * (1 - |best_q|). Exact E[W-L] == root_q, always feasible (d <= 1-|q|), zero clipping.
2. Forced moves (visits==1, root_q==0.0) had fake value 0.0 polluting root_q, qall, and q_st:
   Repairs prov==1 (tablebase) -> result_q; single-move -> -root_q[i+1] (exact search value of next ply
   in same game, fallback q_net); updates qall on forced move and recomputes backward EMA q_st.
3. Policy-target collapse loop (zero-visit moves set to exact 0.0):
   Mixes pol_new = 0.6 * pol_visits + 0.4 * p_net (normalized over legal moves) so unvisited moves
   stay alive while deep 5.8k-visit search improvements dominate.

Never overwrites input prefix; writes a brand-new output prefix.
"""
import argparse, json, os, shutil, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
GM_DIR = os.path.abspath(os.path.join(HERE, ".."))
if os.path.isdir(os.path.join(GM_DIR, "data")):
    sys.path.insert(0, os.path.join(GM_DIR, "data"))
    sys.path.insert(0, GM_DIR)
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uci_gm import load  # noqa: E402
from fast_v7 import make_fast_v7  # noqa: E402
from loader import decode_board, decode_hist, move_index, _gather_hist_rep, _decode_lc0_item  # noqa: E402


@torch.no_grad()
def _forward_chunk(fm, boards_np, hboards_t, rep_t, offsets_np, moves_np, s, e, device):
    """Run batched forward pass on rows [s, e) -> (q_net, d_net, pol_net_flat)."""
    b_t = torch.from_numpy(np.array(boards_np[s:e], copy=True)).to(device, non_blocking=True)
    pieces, glob, ep = decode_board(b_t)
    black = glob[:, 14].bool()
    if getattr(fm, "K", 0) > 0:
        hp, hm = decode_hist(hboards_t.to(device, non_blocking=True), black)
        rp = rep_t.to(device, dtype=torch.long, non_blocking=True).clamp(0, 2)
        pol_logits, wdl_logits = fm(pieces, glob, ep, hist=hp, hist_mask=hm, rep=rp)
    else:
        pol_logits, wdl_logits = fm(pieces, glob, ep)
    wp = F.softmax(wdl_logits.float(), dim=-1)
    q_net = (wp[:, 0] - wp[:, 2]).cpu().numpy().astype(np.float32)
    d_net = wp[:, 1].cpu().numpy().astype(np.float32)

    # Legal-move softmax over each position's moves in [offsets[s], offsets[e])
    o0 = int(offsets_np[s])
    o1 = int(offsets_np[e])
    cnts = np.diff(offsets_np[s:e + 1])
    B = e - s
    mv_slice = np.ascontiguousarray(moves_np[o0:o1])
    row_np = np.repeat(np.arange(B, dtype=np.int64), cnts)
    row_t = torch.from_numpy(row_np).to(device, non_blocking=True)
    mv_t = torch.from_numpy(mv_slice.astype(np.int64)).to(device, non_blocking=True)
    midx = move_index(mv_t, black[row_t])
    lg = pol_logits.float()[row_t, midx]
    # Segment softmax per row
    max_per_row = torch.full((B,), -1e9, device=device, dtype=torch.float32)
    max_per_row.scatter_reduce_(0, row_t, lg, reduce="amax", include_self=True)
    ex = torch.exp(lg - max_per_row[row_t])
    denom = torch.zeros((B,), device=device, dtype=torch.float32)
    denom.scatter_add_(0, row_t, ex)
    p_net = (ex / denom[row_t].clamp_min(1e-12)).cpu().numpy().astype(np.float32)
    return q_net, d_net, p_net


def rescue_pack(in_prefix, out_prefix, ckpt_a, ckpt_b="", split_pos=0, batch=512,
                pol_alpha=0.6, device="cuda", max_rows=0, verify_n=10000):
    assert os.path.abspath(in_prefix) != os.path.abspath(out_prefix), "Refusing to overwrite input prefix!"
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    mode = "bf16" if dev.type == "cuda" else "fp32"

    boards = np.load(in_prefix + ".boards.npy", mmap_mode="r")
    offsets = np.load(in_prefix + ".offsets.npy", mmap_mode="r")
    moves = np.load(in_prefix + ".moves.npy", mmap_mode="r")
    pol_in = np.load(in_prefix + ".pol.npy", mmap_mode="r")
    lc0_in = np.load(in_prefix + ".lc0.npy", mmap_mode="r")
    lc7_in = np.load(in_prefix + ".lc7.npy", mmap_mode="r")
    qall_in = np.load(in_prefix + ".qall.npy", mmap_mode="r")
    qmask_in = np.load(in_prefix + ".qmask.npy", mmap_mode="r")

    N = len(boards) if max_rows <= 0 else min(len(boards), int(max_rows))
    M = int(offsets[N])
    print(f"rescue_spv8: N={N:,} positions, M={M:,} moves, dev={dev}, mode={mode}, pol_alpha={pol_alpha}", flush=True)

    # Load mutable copies of arrays we modify (lc0, lc7, pol, qall)
    lc0 = np.array(lc0_in[:N], copy=True)
    lc7 = np.array(lc7_in[:N], copy=True)
    pol_out = np.empty(M, dtype=np.uint16)
    qall_out = np.array(qall_in[:M], copy=True)
    game_arr = lc7["game"]
    ply_arr = lc7["ply"]

    # Load net(s)
    net_a = make_fast_v7(load(ckpt_a, dev), mode, dev)
    hist_k = int(getattr(net_a.cfg, "hist_k", 0))
    net_b = make_fast_v7(load(ckpt_b, dev), mode, dev) if (ckpt_b and split_pos > 0 and split_pos < N) else None

    q_net_all = np.empty(N, dtype=np.float32)
    d_net_all = np.empty(N, dtype=np.float32)

    t0 = time.time()
    for s in range(0, N, batch):
        e = min(N, s + batch)
        # Keep net_a and net_b clean across split_pos boundary
        if net_b is not None and s < split_pos < e:
            segs = [(s, split_pos, net_a), (split_pos, e, net_b)]
        else:
            fm = net_b if (net_b is not None and s >= split_pos) else net_a
            segs = [(s, e, fm)]
        for sa, ea, fm in segs:
            idx = np.arange(sa, ea, dtype=np.int64)
            hb, rp = _gather_hist_rep(boards, idx, hist_k, game_arr, ply_arr)
            qn, dn, pn = _forward_chunk(fm, boards, hb, rp, offsets, moves, sa, ea, dev)
            q_net_all[sa:ea] = qn
            d_net_all[sa:ea] = dn
            o0, o1 = int(offsets[sa]), int(offsets[ea])
            pv = pol_in[o0:o1].astype(np.float32) / 65535.0
            # Re-normalize pv per row before mixing (handles uint16 rounding cleanly)
            pmix = pol_alpha * pv + (1.0 - pol_alpha) * pn
            # Normalize per row so each row sums to 1.0
            cnts = np.diff(offsets[sa:ea + 1])
            row_id = np.repeat(np.arange(ea - sa, dtype=np.int64), cnts)
            rsum = np.bincount(row_id, weights=pmix, minlength=ea - sa).astype(np.float32)
            pmix = pmix / np.maximum(rsum[row_id], 1e-12)
            pol_out[o0:o1] = np.clip(np.rint(pmix * 65535.0), 0, 65535).astype(np.uint16)
        if e == N or (e % (batch * 200) < batch):
            el = max(time.time() - t0, 1e-6)
            print(f"  forward {e:,}/{N:,} ({100*e/N:.1f}%) | {e/el:,.0f} pos/s", flush=True)

    # Step 2: Repair forced rows (visits == 1 and |root_q| < 1e-6 -> fake v=0.0 from puct_rs single/tablebase!)
    forced_mask = (lc7["visits"] == 1) & (np.abs(lc0["root_q"]) < 1e-6)
    forced_idx = np.nonzero(forced_mask)[0]
    n_forced_tb = n_forced_next = n_forced_net = 0
    for i in forced_idx:
        if lc7["prov"][i] == 1:
            q_fix = float(lc0["result_q"][i])
            n_forced_tb += 1
        elif (i + 1 < N and game_arr[i + 1] == game_arr[i]
              and ply_arr[i + 1] == ply_arr[i] + 1 and lc7["visits"][i + 1] > 1):
            q_fix = float(-lc0["root_q"][i + 1])
            n_forced_next += 1
        else:
            q_fix = float(q_net_all[i])
            n_forced_net += 1
        q_fix = max(-1.0, min(1.0, q_fix))
        lc0["root_q"][i] = q_fix
        lc0["best_q"][i] = q_fix
        lc0["played_q"][i] = q_fix
        o0, o1 = int(offsets[i]), int(offsets[i + 1])
        qm_row = qmask_in[o0:o1]
        if qm_row.any():
            q_u16 = int(round(max(0.0, min(1.0, (1.0 + q_fix) * 0.5)) * 65535.0))
            qall_out[o0:o1][qm_row > 0] = q_u16

    # Step 3: Exact unbiased feasible WDL draw share r = D_net / (1 - |q_net|), d = r * (1 - |q|)
    undec = np.maximum(1.0 - np.abs(q_net_all), 1e-4)
    r_draw = np.clip(d_net_all / undec, 0.0, 1.0)
    rq_clip = np.clip(lc0["root_q"].astype(np.float32), -1.0, 1.0)
    bq_clip = np.clip(lc0["best_q"].astype(np.float32), -1.0, 1.0)
    rd_new = (r_draw * (1.0 - np.abs(rq_clip))).astype(np.float32)
    bd_new = (r_draw * (1.0 - np.abs(bq_clip))).astype(np.float32)
    # Exact tablebase forced rows have exact result_d (0 or 1)
    tb_forced = forced_mask & (lc7["prov"] == 1)
    rd_new[tb_forced] = lc0["result_d"][tb_forced]
    bd_new[tb_forced] = lc0["result_d"][tb_forced]
    # Enforce strict triangle feasibility d <= 1 - |q|
    rd_new = np.minimum(rd_new, np.maximum(0.0, 1.0 - np.abs(rq_clip)))
    bd_new = np.minimum(bd_new, np.maximum(0.0, 1.0 - np.abs(bq_clip)))
    lc0["root_q"] = rq_clip
    lc0["best_q"] = bq_clip
    lc0["root_d"] = rd_new
    lc0["best_d"] = bd_new

    # Step 4: Recompute backward EMA q_st & d_st per game
    q_st = np.empty(N, dtype=np.float32)
    d_st = np.empty(N, dtype=np.float32)
    for i in range(N - 1, -1, -1):
        if i == N - 1 or game_arr[i + 1] != game_arr[i] or ply_arr[i + 1] != ply_arr[i] + 1:
            q_st[i] = rq_clip[i]
            d_st[i] = rd_new[i]
        else:
            q_st[i] = (1.0 / 6.0) * rq_clip[i] + (5.0 / 6.0) * (-q_st[i + 1])
            d_st[i] = (1.0 / 6.0) * rd_new[i] + (5.0 / 6.0) * d_st[i + 1]
    lc7["q_st"] = q_st
    lc7["d_st"] = d_st
    lc7["q_st_c"] = q_st
    lc7["d_st_c"] = d_st

    # Assertions before writing!
    assert np.isfinite(lc0["root_d"]).all() and np.isfinite(lc0["best_d"]).all(), "Non-finite root_d/best_d!"
    feas_err = float(np.max(lc0["root_d"] - (1.0 - np.abs(lc0["root_q"]))))
    assert feas_err <= 1e-6, f"Feasibility violation: max(d - (1-|q|)) = {feas_err}"

    # Write output pack cleanly
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    if max_rows <= 0:
        for k in ("boards", "offsets", "moves", "win", "qmask"):
            shutil.copy2(f"{in_prefix}.{k}.npy", f"{out_prefix}.{k}.npy")
    else:
        np.save(out_prefix + ".boards.npy", np.array(boards[:N]))
        np.save(out_prefix + ".offsets.npy", np.array(offsets[:N + 1]))
        np.save(out_prefix + ".moves.npy", np.array(moves[:M]))
        np.save(out_prefix + ".win.npy", np.zeros(M, dtype=np.uint16))
        np.save(out_prefix + ".qmask.npy", np.array(qmask_in[:M]))
    np.save(out_prefix + ".pol.npy", pol_out)
    np.save(out_prefix + ".qall.npy", qall_out)
    np.save(out_prefix + ".lc0.npy", lc0)
    np.save(out_prefix + ".lc7.npy", lc7)

    # End-to-end verification through real loader._decode_lc0_item on verify_n rows!
    vn = min(N, verify_n)
    vidx = np.linspace(0, N - 1, vn, dtype=np.int64)
    # Build loader-equivalent item tuple directly from saved arrays
    from loader import gather
    arrs = (
        np.load(out_prefix + ".boards.npy", mmap_mode="r"),
        np.load(out_prefix + ".offsets.npy", mmap_mode="r"),
        np.load(out_prefix + ".moves.npy", mmap_mode="r"),
        np.load(out_prefix + ".win.npy", mmap_mode="r"),
    )
    v_pol = np.load(out_prefix + ".pol.npy", mmap_mode="r")
    v_lc0 = np.load(out_prefix + ".lc0.npy", mmap_mode="r")
    v_qa = np.load(out_prefix + ".qall.npy", mmap_mode="r")
    v_qm = np.load(out_prefix + ".qmask.npy", mmap_mode="r")
    bs_t, row_t, mv_t, _ = gather(arrs, vidx)
    o_starts = arrs[1][vidx]
    o_ends = arrs[1][vidx + 1]
    sel_m = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(o_starts, o_ends)])
    pol_t = torch.from_numpy(np.array(v_pol[sel_m], dtype=np.int32))
    lsub = v_lc0[vidx]
    codes_t = torch.from_numpy(np.stack([lsub["best_code"], lsub["played_code"]], axis=1).astype(np.int32))
    fdict = {k: torch.from_numpy(np.array(lsub[k], dtype=np.float32))
             for k in ("root_q", "root_d", "best_q", "best_d", "played_q", "result_q", "result_d", "plies_left")}
    fdict["qall"] = torch.from_numpy(np.array(v_qa[sel_m], dtype=np.float32))
    fdict["qmask_all"] = torch.from_numpy(np.array(v_qm[sel_m], dtype=np.uint8))
    dec = _decode_lc0_item((bs_t, row_t, mv_t, pol_t, codes_t, fdict),
                           torch.device("cpu"), w_root=0.75, qmin=0.0, policy_only=False,
                           wdl=True, err=True, hist_k=0)
    wdl_frac = float(dec["wdlmask"].float().mean().item())
    ewl = dec["wdlt"][:, 0] - dec["wdlt"][:, 2]
    target_q = 0.75 * fdict["root_q"] + 0.25 * fdict["result_q"]
    max_ewl_err = float((ewl - target_q).abs().max().item())
    pol_sum_err = float((dec["pol"].sum(-1) - 1.0).abs().max().item())
    nonzero_pol = float(((dec["pol"] > 0) & dec["legal"]).float().sum() / dec["legal"].float().sum())
    assert wdl_frac > 0.999, f"wdlmask fraction too low: {wdl_frac}"
    assert max_ewl_err < 1e-5, f"E[W-L] mismatch: {max_ewl_err}"
    assert pol_sum_err < 1e-5, f"pol sum mismatch: {pol_sum_err}"

    stats = {
        "positions": int(N),
        "moves": int(M),
        "forced_total": int(len(forced_idx)),
        "forced_tb": int(n_forced_tb),
        "forced_next": int(n_forced_next),
        "forced_net": int(n_forced_net),
        "wdlmask_frac": round(wdl_frac, 6),
        "max_ewl_err": max_ewl_err,
        "max_feas_err": feas_err,
        "pol_sum_err": pol_sum_err,
        "legal_pol_nonzero_frac": round(nonzero_pol, 4),
        "mean_root_d": round(float(np.mean(rd_new)), 4),
        "mean_abs_root_q": round(float(np.mean(np.abs(rq_clip))), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out_prefix + ".json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_prefix")
    ap.add_argument("out_prefix")
    ap.add_argument("--ckpt-a", required=True)
    ap.add_argument("--ckpt-b", default="")
    ap.add_argument("--split-pos", type=int, default=0)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--pol-alpha", type=float, default=0.6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rows", type=int, default=0)
    a = ap.parse_args()
    rescue_pack(a.in_prefix, a.out_prefix, a.ckpt_a, a.ckpt_b, a.split_pos,
                a.batch, a.pol_alpha, a.device, a.max_rows)


if __name__ == "__main__":
    main()

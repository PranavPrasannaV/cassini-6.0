"""V13 Decisive Diagnostic Replay (agreed with Claude Opus in Debate Round 2).

Tests all 11 v7 1M losses (5 H100 v11s10h + 6 A100 v11w8) + 100 drawn-game control positions
using exact v11s10h settings (CM_FAST_V7=bf16 CM_RUST_CACHE=1) to classify each loss into:
  Bucket A: SF refutation had <= 1 visit AND raw 1-visit GPU eval flags it (build Candidate F iff A>=4/11 & ctrl_fp<=15%)
  Bucket B: Refutation visited, Q still wrong even at 8x visits (pure Evaluator v8 problem)
  Bucket C: Refutation visited with right Q, but root W/N inertia kept blunder (even-handed Stage-3 LCB root cap)
  Bucket D: Blunder fixed at <= 4x visits (Speed + Calibrated Danger-Gated Time)

Usage:
    env CM_FAST_V7=bf16 CM_RUST_CACHE=1 python v13_replay.py --ckpt /mnt/eval/v7_ema1000000.pt \
        --pos /mnt/gmcode/gm/infra/v13_replay_positions.json --out /mnt/eval/v13_replay.json
"""
import argparse, json, os, sys, time
import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from mars_tree import gmcore, _uci  # noqa: E402


def board_from_moves(moves):
    b = chess.Board()
    for u in moves:
        b.push_uci(u)
    return b


def eval_all_replies_raw(eng, board_after_our_move):
    """Evaluate 100% of legal opponent replies after our_move in ONE batched GPU call.
    Returns dict: reply_uci -> (v_opp_raw, v_our_raw) where v_opp_raw is opponent's expected score in [-1, 1].
    """
    legal = list(board_after_our_move.legal_moves)
    if not legal:
        return {}
    # History frames for hist_k=8 from the parent position + each reply
    # Build board keys + hist for each child
    hist_k = eng.hist_k
    # Stack of board keys up to board_after_our_move (real orientation, 35 bytes each)
    b_tmp = chess.Board()
    stack_keys = []
    for m in board_after_our_move.move_stack:
        b_tmp.push(m)
        t = gmcore.Tree(b_tmp.fen(), None)
        stack_keys.append(np.frombuffer(t.root_key(), np.uint8).copy())
    # stack_keys[-1] is board_after_our_move; prior boards are stack_keys[-2], ...
    out = {}
    pend_u, pend_keys, pend_hist, pend_rep, pend_codes, pend_cnts = [], [], [], [], [], []
    for m in legal:
        b2 = board_after_our_move.copy(stack=False)
        b2.push(m)
        u = m.uci()
        if b2.is_checkmate():
            out[u] = 1.0  # opponent just mated us -> +1.0 for opponent
            continue
        if b2.is_stalemate() or b2.is_insufficient_material() or b2.can_claim_fifty_moves():
            out[u] = 0.0
            continue
        t2 = gmcore.Tree(b2.fen(), None)
        rk = np.frombuffer(t2.root_key(), np.uint8).copy()
        rc = np.asarray(t2.root_legal(), np.int64)
        # History for b2 (side to move is US again): prior hist_k-1 boards are stack_keys[-1], stack_keys[-2], ...
        hb = np.zeros((hist_k - 1, 35), np.uint8)
        for k in range(1, hist_k):
            if len(stack_keys) >= k:
                hb[k - 1] = stack_keys[-k]
        # Clean exact rep count on b2's full move stack
        rep = 0
        key34 = rk[:34]
        hm = int(rk[34])
        if hm >= 4:
            full_keys = stack_keys + [rk]
            idx = len(full_keys) - 1
            for d in range(2, min(hm, idx) + 1, 2):
                if np.array_equal(full_keys[idx - d][:34], key34):
                    rep = min(rep + 1, 2)
        pend_u.append(u)
        pend_keys.append(rk)
        pend_hist.append(hb)
        pend_rep.append(rep)
        pend_codes.append(rc)
        pend_cnts.append(len(rc))
    if pend_u:
        # Evaluate in chunks of 64
        for off in range(0, len(pend_u), 64):
            sl = slice(off, off + 64)
            ks = np.ascontiguousarray(np.stack(pend_keys[sl]))
            hs = np.ascontiguousarray(np.stack(pend_hist[sl]))
            rs = np.asarray(pend_rep[sl], np.int64)
            cs = np.concatenate(pend_codes[sl])
            cnts = np.asarray(pend_cnts[sl], np.int64)
            hkw = {"hist": hs, "rep": rs} if hist_k > 1 else {}
            _, _, vals = eng.ev.run(ks, cnts, cs, **hkw)
            # vals[i] is from side-to-move's POV at b2 (which is US) -> opponent POV is -vals[i]
            for u, v_us in zip(pend_u[sl], vals):
                out[u] = float(-v_us)
    return out


def inspect_tree_refutation(tree, our_move_uci, sf_ref_uci):
    """Inspect root move our_move_uci and opponent reply sf_ref_uci inside the searched tree."""
    codes_r, nv, wv = tree.root_stats()
    nv = np.asarray(nv, np.float64)
    wv = np.asarray(wv, np.float64)
    qv = wv / np.maximum(nv, 1e-9)
    order = np.argsort(-nv, kind="stable")
    best_uci = _uci(int(codes_r[order[0]]))
    best_q = float(qv[order[0]])
    best_n = int(nv[order[0]])

    our_idx = None
    for rank, i in enumerate(order):
        if _uci(int(codes_r[i])) == our_move_uci:
            our_idx = (rank, int(i), int(nv[i]), float(qv[i]), int(codes_r[i]))
            break

    ref_info = {"found_child": False, "prior_rank": -1, "prior": 0.0, "visits": 0, "q_opp": None}
    if our_idx is not None:
        our_code = our_idx[4]
        par, code, expd, term = tree.links()
        par = np.asarray(par, np.int64)
        code = np.asarray(code, np.int64)
        expd = np.asarray(expd, bool)
        kids0 = np.nonzero(par == 0)[0]
        child_node = None
        for k in kids0:
            if int(code[k]) == our_code:
                child_node = int(k)
                break
        if child_node is not None and expd[child_node]:
            rc, rp, _, rn, rw = tree.node_edges(child_node)
            rc = np.asarray(rc, np.int64)
            rp = np.asarray(rp, np.float64)
            rn = np.asarray(rn, np.float64)
            rw = np.asarray(rw, np.float64)
            p_order = np.argsort(-rp, kind="stable")
            for prk, ei in enumerate(p_order):
                if _uci(int(rc[ei])) == sf_ref_uci:
                    n_e = int(rn[ei])
                    q_e = float(rw[ei] / n_e) if n_e > 0 else None  # opponent's POV!
                    ref_info = {
                        "found_child": True,
                        "prior_rank": int(prk + 1),
                        "prior": round(float(rp[ei]), 5),
                        "visits": n_e,
                        "q_opp": round(q_e, 4) if q_e is not None else None,
                    }
                    break
    return {
        "pick": best_uci,
        "pick_n": best_n,
        "pick_q": round(best_q, 4),
        "our_rank": (our_idx[0] + 1) if our_idx else -1,
        "our_n": our_idx[2] if our_idx else 0,
        "our_q": round(our_idx[3], 4) if our_idx else None,
        "ref": ref_info,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pos", required=True)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = json.load(open(a.pos, encoding="utf-8"))
    losses = data["losses"]
    controls = data["controls"]

    eng = PuctRS(
        load(a.ckpt, dev), dev,
        sims=10000, batch=64,
        syzygy=a.syzygy if os.path.isdir(a.syzygy) else None,
        reuse=False, graphs=dev.type == "cuda",
        compile="default" if dev.type == "cuda" else "",
        compile_buckets=(8, 16, 32, 64),
        leaf="wdl", q0="fpu", fpu=0.33, ptemp=1.0,
        contempt_dyn="0.00,0.25,-0.15,0.15",
        nncache=1000000, sel_mult=4.0,
        tb_tree=5 if os.path.isdir(a.syzygy) else 0,
        rep=2, proven=True, hist_cache_k=0, popp=1.5,
    )
    eng.warmup()
    t0 = time.time()
    print(f"v13_replay: {len(losses)} losses + {len(controls)} controls on {dev}", flush=True)

    loss_results = []
    buckets = {"A": 0, "B": 0, "C": 0, "D": 0, "OTHER": 0}

    for idx, L in enumerate(losses):
        b = board_from_moves(L["moves_before"])
        our_m = L["our_move"]
        sf_r = L["sf_refutation"]
        # Base visits: actual new_n in game (clamped to [8000, 32000] for ladder feasibility)
        orig_n = max(int(L["our_new_n"]), 4000)
        base_n = min(max(orig_n, 8000), 32000)

        # 1. Raw 1-visit all-replies GPU eval after our_move
        b_after = b.copy()
        b_after.push_uci(our_m)
        raw_map = eval_all_replies_raw(eng, b_after)
        raw_sf_opp = raw_map.get(sf_r, None)
        raw_worst_opp = max(raw_map.values()) if raw_map else None
        raw_worst_mv = max(raw_map, key=raw_map.get) if raw_map else None

        # 2. 3x reruns at original visit count (fresh nncache clear? keep small or reset cache between runs for independence)
        reruns = []
        for r_i in range(3):
            eng._last = None
            eng._rcache = gmcore.NnCache(1000000)
            mv, info = eng.search(b.copy(), sims=orig_n)
            rep = inspect_tree_refutation(eng.last_tree, our_m, sf_r)
            reruns.append(rep)

        repro = sum(1 for r in reruns if r["pick"] == our_m)
        med_our_q = float(np.median([r["our_q"] for r in reruns if r["our_q"] is not None])) if any(r["our_q"] is not None for r in reruns) else 0.0
        med_ref_n = int(np.median([r["ref"]["visits"] for r in reruns]))
        ref_prk = reruns[0]["ref"]["prior_rank"]
        ref_q_list = [r["ref"]["q_opp"] for r in reruns if r["ref"]["q_opp"] is not None]
        med_ref_q_opp = float(np.median(ref_q_list)) if ref_q_list else None

        # Raw flag check: raw_sf_opp > -med_our_q + delta
        raw_gap = (raw_sf_opp - (-med_our_q)) if raw_sf_opp is not None else None
        flag_08 = (raw_gap is not None and raw_gap >= 0.08)
        flag_12 = (raw_gap is not None and raw_gap >= 0.12)

        # 3. Visit ladder: 2x, 4x, 8x
        ladder = {}
        fixed_at = None
        for mult in (2, 4, 8):
            sims = min(base_n * mult, 260000)
            eng._last = None
            eng._rcache = gmcore.NnCache(1000000)
            mv, info = eng.search(b.copy(), sims=sims)
            rep = inspect_tree_refutation(eng.last_tree, our_m, sf_r)
            rep["sims"] = sims
            ladder[f"{mult}x"] = rep
            if fixed_at is None and rep["pick"] != our_m:
                fixed_at = mult

        # Classify into Buckets A / B / C / D
        ref_8x_q = ladder["8x"]["ref"]["q_opp"]
        our_8x_q = ladder["8x"]["our_q"]
        if med_ref_n <= 1 and flag_08:
            bkt = "A"
        elif fixed_at in (2, 4):
            bkt = "D"
        elif med_ref_q_opp is not None and (med_ref_q_opp - (-med_our_q)) >= 0.10 and repro >= 2:
            bkt = "C"
        elif ladder["8x"]["pick"] == our_m or (ref_8x_q is not None and ref_8x_q < 0.25):
            bkt = "B"
        else:
            bkt = "OTHER"
        buckets[bkt] += 1

        rec = {
            "id": L["id"],
            "our_san": L["our_san"],
            "sf_ref_san": L["sf_ref_san"],
            "sf_jump_cp": L["sf_jump_cp"],
            "orig_n": orig_n,
            "repro_of_3": repro,
            "med_our_q": round(med_our_q, 4),
            "ref_prior_rank": ref_prk,
            "med_ref_visits": med_ref_n,
            "med_ref_q_opp": round(med_ref_q_opp, 4) if med_ref_q_opp is not None else None,
            "raw_sf_opp": round(raw_sf_opp, 4) if raw_sf_opp is not None else None,
            "raw_gap": round(raw_gap, 4) if raw_gap is not None else None,
            "raw_worst_opp": round(raw_worst_opp, 4) if raw_worst_opp is not None else None,
            "raw_worst_mv": raw_worst_mv,
            "flag_08": flag_08,
            "flag_12": flag_12,
            "fixed_at": fixed_at,
            "bucket": bkt,
            "reruns": reruns,
            "ladder": ladder,
        }
        loss_results.append(rec)
        print(
            f"[{idx+1:2d}/{len(losses)}] {L['id']:28s} | bkt={bkt} | repro={repro}/3 | "
            f"prk={ref_prk:2d} N_ref={med_ref_n:5d} Q_our={med_our_q:+.3f} Q_ref_opp={str(rec['med_ref_q_opp']):>7s} "
            f"raw_sf={str(rec['raw_sf_opp']):>7s} gap={str(rec['raw_gap']):>7s} | fixed@{fixed_at}",
            flush=True,
        )

    # 4. Drawn-game control false-flag check (Candidate F Stage 1 + 64-visit Stage 2 confirmation!)
    ctrl_flags = {0.08: 0, 0.12: 0, 0.15: 0}
    ctrl_conf_08 = 0
    ctrl_n = 0
    for ci, C in enumerate(controls):
        b = board_from_moves(C["moves_before"])
        our_m = C["our_move"]
        # Quick 4000-visit search to get realistic Q(our_move) and visited replies
        eng._last = None
        eng._rcache = gmcore.NnCache(1000000)
        _, _ = eng.search(b.copy(), sims=4000)
        rep = inspect_tree_refutation(eng.last_tree, our_m, C["sf_reply"])
        if rep["our_q"] is None:
            continue
        q_our = rep["our_q"]
        b_after = b.copy()
        b_after.push_uci(our_m)
        raw_map = eval_all_replies_raw(eng, b_after)
        if not raw_map:
            continue
        ctrl_n += 1
        worst_mv = max(raw_map, key=raw_map.get)
        worst_opp = raw_map[worst_mv]
        gap = worst_opp - (-q_our)
        for thr in (0.08, 0.12, 0.15):
            if gap >= thr:
                ctrl_flags[thr] += 1
        if gap >= 0.08:
            # Stage 2 64-visit confirmation on b_after + worst_mv!
            b_conf = b_after.copy()
            b_conf.push_uci(worst_mv)
            if not b_conf.is_game_over(claim_draw=True):
                eng._last = None
                _, info_c = eng.search(b_conf, sims=64)
                conf_opp = -float(info_c.get("value", 0.0))
                if conf_opp - (-q_our) >= 0.08:
                    ctrl_conf_08 += 1
        if (ci + 1) % 25 == 0:
            print(f"  controls {ci+1}/{len(controls)}: raw_fp@0.08={ctrl_flags[0.08]}/{ctrl_n} conf@0.08={ctrl_conf_08}/{ctrl_n}", flush=True)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "buckets": buckets,
        "ctrl_n": ctrl_n,
        "ctrl_raw_fp_08": round(ctrl_flags[0.08] / max(ctrl_n, 1), 4),
        "ctrl_raw_fp_12": round(ctrl_flags[0.12] / max(ctrl_n, 1), 4),
        "ctrl_raw_fp_15": round(ctrl_flags[0.15] / max(ctrl_n, 1), 4),
        "ctrl_conf64_fp_08": round(ctrl_conf_08 / max(ctrl_n, 1), 4),
        "losses": loss_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w", encoding="utf-8"), indent=2)
    print("\n=== V13 REPLAY SUMMARY ===", flush=True)
    print(f"Buckets: {buckets}", flush=True)
    print(
        f"Controls (n={ctrl_n}): raw_fp@0.08={summary['ctrl_raw_fp_08']:.1%}, "
        f"raw_fp@0.12={summary['ctrl_raw_fp_12']:.1%}, raw_fp@0.15={summary['ctrl_raw_fp_15']:.1%}, "
        f"conf64_fp@0.08={summary['ctrl_conf64_fp_08']:.1%} | elapsed={summary['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

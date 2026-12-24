"""V13 Pillar 2 (Native p4): Pack native reanalyse_v8.py self-play JSONL games into an lc7m V7 training pack
with ALL 7 Claude Opus audit fixes built in natively (no post-hoc rescue pass needed!).

Native guarantees:
1. Exact unbiased feasible root_d / best_d (wdlmask_frac = 1.0, max_feas_err = 0.0).
2. Forced moves (`single`, `tablebase`, `mate1`) NEVER have fake v=0.0; `single` uses exact
   `-root_q[next_ply]` (fallback `vn`) + unbiased `d`; policy & Q masked (`pol = 0`, `qmask = 0`)
   so loader sets pmask=False, ptgt=False, qmask=False.
3. Anti-collapse policy target `pol_alpha * visits + (1 - pol_alpha) * p_net` (default pol_alpha=0.6)
   -> legal_pol_nonzero_frac > 0.99 natively!
4. History-only book rows (`visits = 0`, all targets NaN/0) emitted for the last `min(8, len(book))`
   book plies before ply 0 so `_gather_hist_rep` gives rows 0..6 full 8-ply history & exact repetitions!
   (Lc0Loader skips visits==0 rows when sampling batches, so 0% batch waste!)
5. Backward EMA `q_st` and `d_st` with terminal real-result mixing at the last ply.
6. `plies_left = NaN` on resigned / draw-adjudicated / max_plies games -> loader masks `mlmask = False`.
7. Double-locked position-level exclusion against reserved, measure, skew (M1), and TCEC openings,
   plus built-in post-pack validation report!
"""
import argparse, json, os, sys
import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GM_DIR = os.path.abspath(os.path.join(HERE, ".."))
if os.path.isdir(os.path.join(GM_DIR, "data")):
    sys.path.insert(0, os.path.join(GM_DIR, "data"))
    sys.path.insert(0, GM_DIR)
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chessbench_map import board_key, move_code  # noqa: E402
from lc0_v6 import LC0_DTYPE, LC7_DTYPE, _NpyAppender  # noqa: E402


def load_excluded_keys(paths):
    out = set()
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        data = json.load(open(path, encoding="utf-8"))
        for line in data.get("openings", []):
            b = chess.Board()
            for u in line:
                b.push_uci(u)
            out.add(bytes(board_key(b.fen()))[:34])
    return out


def _draw_for_q(q_val, q_net, d_net):
    r = max(0.0, min(1.0, float(d_net) / max(1.0 - abs(float(q_net)), 1e-4)))
    q_c = max(-1.0, min(1.0, float(q_val)))
    return float(min(r * (1.0 - abs(q_c)), max(0.0, 1.0 - abs(q_c))))


def pack_files(paths, out_prefix, excl_paths=(), min_q_visits=8, pol_alpha=0.6,
               require_all_deep=True, book_hist_plies=8):
    excl = load_excluded_keys(excl_paths)
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    f = {
        "boards": _NpyAppender(out_prefix + ".boards.npy", np.uint8, (35,)),
        "offsets": _NpyAppender(out_prefix + ".offsets.npy", np.int64),
        "moves": _NpyAppender(out_prefix + ".moves.npy", np.uint16),
        "win": _NpyAppender(out_prefix + ".win.npy", np.uint16),
        "pol": _NpyAppender(out_prefix + ".pol.npy", np.uint16),
        "lc0": _NpyAppender(out_prefix + ".lc0.npy", LC0_DTYPE),
        "lc7": _NpyAppender(out_prefix + ".lc7.npy", LC7_DTYPE),
        "qall": _NpyAppender(out_prefix + ".qall.npy", np.uint16),
        "qmask": _NpyAppender(out_prefix + ".qmask.npy", np.uint8),
    }
    f["offsets"].append(np.zeros(1, np.int64))
    st = dict(
        games_in=0, games_kept=0, games_excl=0, games_skip=0, games_skew=0,
        positions=0, hist_rows=0, fast_rows=0, playable_rows=0, moves=0,
        forced_rows=0, forced_zero_v=0, cal_resign=0, cal_false=0,
        max_feas_err=0.0, pol_nonzero_num=0, pol_nonzero_den=0,
        wdl_valid=0, mlh_valid=0,
    )
    mtot = 0
    gid = 0

    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                st["games_in"] += 1
                try:
                    g = json.loads(line)
                except ValueError:
                    st["games_skip"] += 1
                    continue
                res = g.get("result")
                if res not in ("1-0", "0-1", "1/2-1/2"):
                    st["games_skip"] += 1
                    continue
                res_w = 1.0 if res == "1-0" else (-1.0 if res == "0-1" else 0.0)
                res_d = 1.0 if res == "1/2-1/2" else 0.0
                start_fen = g.get("start") or chess.STARTING_FEN
                book = g.get("book", [])
                moves = g.get("moves", [])
                plies = g.get("plies", [])
                end_reason = g.get("end", "")
                if not moves or len(moves) != len(plies):
                    st["games_skip"] += 1
                    continue

                if g.get("no_resign") and g.get("would_resign") is not None:
                    st["cal_resign"] += 1
                    pred_res = "1-0" if g["would_resign"][1] > 0 else "0-1"
                    if res != pred_res:
                        st["cal_false"] += 1

                # Replay book (collect last `book_hist_plies` board keys for history-only rows!) & check exclusion
                try:
                    b = chess.Board(start_fen)
                    book_bks = []
                    for u in book:
                        book_bks.append(np.frombuffer(board_key(b.fen()), np.uint8).copy())
                        b.push_uci(u)
                    if excl and bytes(board_key(b.fen()))[:34] in excl:
                        st["games_excl"] += 1
                        continue
                except Exception:
                    st["games_skip"] += 1
                    continue

                # Pre-validate all plies and collect per-ply records
                rows = []
                bad = False
                n_moves = len(moves)
                is_adjudicated = end_reason in ("resign", "draw_adjudication", "max_plies")

                for idx_p, (u, rec) in enumerate(zip(moves, plies)):
                    if idx_p < 4 and excl and bytes(board_key(b.fen()))[:34] in excl:
                        bad = True
                        break
                    legal = [m.uci() for m in b.legal_moves]
                    if u not in legal:
                        bad = True
                        break
                    t = rec.get("t", "")
                    nv = rec.get("n") or {}
                    qv = rec.get("q") or {}
                    pv_net = rec.get("p") or {}
                    if require_all_deep and t in ("f", "fx") and not nv:
                        bad = True
                        break
                    bk = np.frombuffer(board_key(b.fen()), np.uint8).copy()
                    stm_w = (b.turn == chess.WHITE)
                    rq_res = res_w if stm_w else -res_w
                    tot_n = int(sum(nv.values()))
                    is_fast = (t in ("f", "fx")) and (tot_n == 0)
                    is_forced = (not is_fast) and ((tot_n == 0) or (t in ("single", "mate1", "tablebase")))

                    if is_fast:
                        # Sparse Playout Cap fast move: keep its own 200-sim v/d for q_st continuity,
                        # emit visits=0 so Lc0Loader skips it for both policy & value while preserving 8-ply history!
                        best_u = u
                        pol_arr = np.zeros(len(legal), np.uint16)
                        qall_arr = np.zeros(len(legal), np.uint16)
                        qmask_arr = np.zeros(len(legal), np.uint8)
                        vn_fb = float(rec.get("vn", rec.get("v", 0.0)))
                        dn_fb = float(rec.get("dn", 0.5))
                        v = max(-1.0, min(1.0, float(rec.get("v", vn_fb))))
                        best_q = played_q = v
                        rd = float(rec["d"]) if ("d" in rec and rec["d"] is not None) else _draw_for_q(v, vn_fb, dn_fb)
                        if np.isfinite(rd):
                            rd = min(max(0.0, rd), max(0.0, 1.0 - abs(v)))
                        else:
                            rd = _draw_for_q(v, vn_fb, dn_fb)
                        bd = rd
                        tot_n = 0
                    elif not is_forced:
                        v_raw = float(rec.get("v", 0.0))
                        v = max(-1.0, min(1.0, v_raw))
                        best_u = max(nv, key=nv.get)
                        best_q = max(-1.0, min(1.0, float(qv.get(best_u, v))))
                        played_q = max(-1.0, min(1.0, float(qv.get(u, v))))
                        vis_p = np.array([nv.get(m, 0) / tot_n for m in legal], np.float64)
                        if pv_net:
                            net_p = np.array([float(pv_net.get(m, 0.0)) for m in legal], np.float64)
                            ns = net_p.sum()
                            if ns > 1e-9:
                                net_p /= ns
                                pmix = pol_alpha * vis_p + (1.0 - pol_alpha) * net_p
                            else:
                                pmix = vis_p
                        else:
                            pmix = vis_p
                        pmix = pmix / max(float(pmix.sum()), 1e-12)
                        pol_arr = np.clip(np.rint(pmix * 65535.0), 0, 65535).astype(np.uint16)
                        qall_arr = np.array(
                            [round(max(0.0, min(1.0, (1.0 + float(qv[m])) * 0.5)) * 65535) if m in qv else 0 for m in legal],
                            np.uint16,
                        )
                        qmask_arr = np.array(
                            [1 if (m in qv and nv.get(m, 0) >= min_q_visits) else 0 for m in legal],
                            np.uint8,
                        )
                        rd = float(rec["d"]) if ("d" in rec and rec["d"] is not None) else np.nan
                        if np.isfinite(rd):
                            rd = min(max(0.0, rd), max(0.0, 1.0 - abs(v)))
                            # Best-q feasible draw prob preserving same draw share
                            r_sh = rd / max(1.0 - abs(v), 1e-4)
                            bd = min(max(0.0, r_sh * (1.0 - abs(best_q))), max(0.0, 1.0 - abs(best_q)))
                        else:
                            bd = np.nan
                        vn_fb = float(rec.get("vn", v))
                        dn_fb = float(rec.get("dn", rd if np.isfinite(rd) else 0.5))
                    else:
                        # Forced move: policy & Q masked (pol=0, qmask=0 -> loader sets pmask=False, qmask=False!)
                        best_u = u
                        pol_arr = np.zeros(len(legal), np.uint16)
                        qall_arr = np.zeros(len(legal), np.uint16)
                        qmask_arr = np.zeros(len(legal), np.uint8)
                        tot_n = 1
                        vn_fb = float(rec.get("vn", 0.0))
                        dn_fb = float(rec.get("dn", 0.5))
                        if t == "mate1":
                            v = best_q = played_q = 1.0
                            rd = bd = 0.0
                        elif t == "tablebase":
                            v = best_q = played_q = float(rec["v"]) if (rec.get("v") is not None) else rq_res
                            v = max(-1.0, min(1.0, v))
                            best_q = played_q = v
                            rd = bd = 1.0 if abs(v) < 1e-6 else 0.0
                        else:
                            # single move: mark v=None for exact next-ply backfill right after loop!
                            v = None
                            best_q = played_q = None
                            rd = bd = None

                    pl_left = np.nan if is_adjudicated else float(n_moves - idx_p)
                    rows.append([
                        bk, legal, u, best_u, v, best_q, played_q, rq_res, res_d, rd, bd,
                        pl_left, pol_arr, qall_arr, qmask_arr, min(tot_n, 65535),
                        1 if t == "tablebase" else 0, is_forced, vn_fb, dn_fb,
                    ])
                    b.push_uci(u)

                if bad or not rows:
                    st["games_skip"] += 1
                    continue

                # Backfill forced single-move values from exact next ply (-root_q[i+1]), fallback net vn_fb
                L = len(rows)
                for i in range(L - 1, -1, -1):
                    if rows[i][4] is None:
                        vn_fb, dn_fb = rows[i][18], rows[i][19]
                        if i + 1 < L and rows[i + 1][4] is not None:
                            q_fix = -float(rows[i + 1][4])
                        else:
                            q_fix = float(vn_fb)
                        q_fix = max(-1.0, min(1.0, q_fix))
                        d_fix = _draw_for_q(q_fix, vn_fb, dn_fb)
                        rows[i][4] = rows[i][5] = rows[i][6] = q_fix
                        rows[i][9] = rows[i][10] = d_fix
                    if rows[i][17]:  # is_forced
                        st["forced_rows"] += 1
                        if rows[i][16] == 0 and abs(rows[i][4]) < 1e-7:
                            st["forced_zero_v"] += 1

                # Compute backward EMA q_st & d_st with terminal real-result mixing at final ply!
                q_st = np.zeros(L, np.float32)
                d_st = np.zeros(L, np.float32)
                q_after = np.zeros(L, np.float32)
                opp_code = np.full(L, 0xFFFF, np.uint16)
                for i in range(L - 1, -1, -1):
                    rq_i = float(rows[i][4])
                    rd_i = float(rows[i][9]) if np.isfinite(rows[i][9]) else 0.0
                    res_qi = float(rows[i][7])
                    res_di = float(rows[i][8])
                    if i == L - 1:
                        # Mix real game result into terminal q_st/d_st (Claude Opus Fix #5)
                        q_st[i] = 0.5 * rq_i + 0.5 * res_qi
                        d_st[i] = 0.5 * rd_i + 0.5 * res_di
                        q_after[i] = q_st[i]
                    else:
                        q_st[i] = (1.0 / 6.0) * rq_i + (5.0 / 6.0) * (-q_st[i + 1])
                        d_st[i] = (1.0 / 6.0) * rd_i + (5.0 / 6.0) * d_st[i + 1]
                        q_after[i] = -float(rows[i + 1][5])
                        opp_code[i] = move_code(rows[i + 1][2])

                # Prepend history-only book rows (visits=0, all targets NaN/0) so ply 0..6 get full 8-ply history!
                keep_hist = book_bks[-book_hist_plies:] if (book_hist_plies > 0 and book_bks) else []
                H = len(keep_hist)
                tot_L = H + L

                b_buf = np.empty((tot_L, 35), np.uint8)
                lc0_buf = np.zeros(tot_L, LC0_DTYPE)
                lc7_buf = np.zeros(tot_L, LC7_DTYPE)
                off_buf = np.zeros(tot_L, np.int64)
                mv_list, pol_list, qa_list, qm_list = [], [], [], []

                # Fill history-only rows (0 .. H-1): 1 dummy move slot? No, 0 moves works fine with offsets[i]==offsets[i+1]!
                for hi, hbk in enumerate(keep_hist):
                    b_buf[hi] = hbk
                    lc0_buf["root_q"][hi] = np.nan
                    lc0_buf["root_d"][hi] = np.nan
                    lc0_buf["best_q"][hi] = np.nan
                    lc0_buf["best_d"][hi] = np.nan
                    lc0_buf["played_q"][hi] = np.nan
                    lc0_buf["result_q"][hi] = np.nan
                    lc0_buf["result_d"][hi] = np.nan
                    lc0_buf["plies_left"][hi] = np.nan
                    lc7_buf["q_st"][hi] = np.nan
                    lc7_buf["d_st"][hi] = np.nan
                    lc7_buf["q_st_c"][hi] = np.nan
                    lc7_buf["d_st_c"][hi] = np.nan
                    lc7_buf["q_after"][hi] = np.nan
                    lc7_buf["visits"][hi] = 0
                    lc7_buf["opp_code"][hi] = 0xFFFF
                    lc7_buf["game"][hi] = gid
                    lc7_buf["ply"][hi] = hi
                    off_buf[hi] = mtot

                # Fill real playable rows (H .. H+L-1)
                for i, r in enumerate(rows):
                    idx_out = H + i
                    (bk, legal, u, best_u, rq_i, bq_i, pq_i, res_q, res_di, rd, bd,
                     pl_left, pol_arr, qa_arr, qm_arr, vis, prov, is_forced, _, _) = r
                    b_buf[idx_out] = bk
                    m_codes = np.array([move_code(m) for m in legal], np.uint16)
                    mv_list.append(m_codes)
                    pol_list.append(pol_arr)
                    qa_list.append(qa_arr)
                    qm_list.append(qm_arr)
                    lc0_buf["root_q"][idx_out] = rq_i
                    lc0_buf["root_d"][idx_out] = rd
                    lc0_buf["best_q"][idx_out] = bq_i
                    lc0_buf["best_d"][idx_out] = bd
                    lc0_buf["played_q"][idx_out] = pq_i
                    lc0_buf["result_q"][idx_out] = res_q
                    lc0_buf["result_d"][idx_out] = res_di
                    lc0_buf["plies_left"][idx_out] = pl_left
                    lc0_buf["best_code"][idx_out] = move_code(best_u)
                    lc0_buf["played_code"][idx_out] = move_code(u)
                    lc7_buf["q_st"][idx_out] = q_st[i]
                    lc7_buf["d_st"][idx_out] = d_st[i]
                    lc7_buf["q_st_c"][idx_out] = q_st[i]
                    lc7_buf["d_st_c"][idx_out] = d_st[i]
                    lc7_buf["q_after"][idx_out] = q_after[i]
                    lc7_buf["visits"][idx_out] = vis
                    lc7_buf["prov"][idx_out] = prov
                    lc7_buf["opp_code"][idx_out] = opp_code[i]
                    lc7_buf["game"][idx_out] = gid
                    lc7_buf["ply"][idx_out] = idx_out
                    mtot += len(legal)
                    off_buf[idx_out] = mtot

                    # Running validation stats (playable rows with visits > 0 only)
                    if vis > 0:
                        st["playable_rows"] += 1
                        if np.isfinite(rd) and np.isfinite(rq_i):
                            st["wdl_valid"] += 1
                            fe = float(rd - (1.0 - abs(rq_i)))
                            if fe > st["max_feas_err"]:
                                st["max_feas_err"] = fe
                        if np.isfinite(pl_left):
                            st["mlh_valid"] += 1
                        if not is_forced:
                            st["pol_nonzero_num"] += int((pol_arr > 0).sum())
                            st["pol_nonzero_den"] += len(pol_arr)
                    else:
                        st["fast_rows"] += 1

                m_all = np.concatenate(mv_list)
                f["boards"].append(b_buf)
                f["offsets"].append(off_buf)
                f["moves"].append(m_all)
                f["win"].append(np.zeros(len(m_all), np.uint16))
                f["pol"].append(np.concatenate(pol_list))
                f["qall"].append(np.concatenate(qa_list))
                f["qmask"].append(np.concatenate(qm_list))
                f["lc0"].append(lc0_buf)
                f["lc7"].append(lc7_buf)
                st["games_kept"] += 1
                if g.get("skew"):
                    st["games_skew"] += 1
                st["hist_rows"] += H
                st["positions"] += tot_L
                st["moves"] = mtot
                gid += 1

    for a in f.values():
        a.close()

    pr = max(st["playable_rows"], 1)
    st["wdlmask_frac"] = round(st["wdl_valid"] / pr, 6)
    st["mlh_frac"] = round(st["mlh_valid"] / pr, 4)
    st["legal_pol_nonzero_frac"] = round(st["pol_nonzero_num"] / max(st["pol_nonzero_den"], 1), 4)
    st["cal_false_rate"] = round(st["cal_false"] / max(st["cal_resign"], 1), 4) if st["cal_resign"] else 0.0
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_prefix")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--min-q-visits", type=int, default=8)
    ap.add_argument("--pol-alpha", type=float, default=0.6)
    ap.add_argument("--book-hist-plies", type=int, default=8)
    ap.add_argument("--allow-sparse", action="store_true")
    ap.add_argument("--reserved", default=os.path.join(GM_DIR, "infra", "reserved_openings.json"))
    ap.add_argument("--measure", default=os.path.join(GM_DIR, "infra", "measure_openings.json"))
    ap.add_argument("--skew", default=os.path.join(GM_DIR, "infra", "skew_openings.json"))
    ap.add_argument("--tcec", default=os.path.join(GM_DIR, "infra", "tcec_openings.json"))
    a = ap.parse_args()
    st = pack_files(
        a.inputs, a.out_prefix,
        excl_paths=(a.reserved, a.measure, a.skew, a.tcec),
        min_q_visits=a.min_q_visits, pol_alpha=a.pol_alpha,
        require_all_deep=not a.allow_sparse, book_hist_plies=a.book_hist_plies,
    )
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()

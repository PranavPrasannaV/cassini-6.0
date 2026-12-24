"""V13 Pillar 2 (Native p4): Self-Play & Deep-Search Reanalyse Data Factory for Cassini v8.

Native fixes (Claude Opus audit 2026-12-09):
1. Records exact unbiased root WDL draw probability `d = r * (1 - |q|)` from generating net's
   root WDL draw share `r = D_net / max(1 - |q_net|, 1e-4)` -> wdlmask = 100% natively!
2. Forced moves (`mate1`, `tablebase`, `single`) NEVER store fake v=0.0:
   - mate1: v=1.0, d=0.0
   - tablebase: exact Syzygy WDL v in {-1, 0, 1}, d = 1 - |v|
   - single: v=None, vn=q_net, dn=d_net (packer fills exact -root_q[next_ply], fallback vn)
3. Stores raw net legal policy `p` alongside visit counts `n` so pack_sp_v8.py natively builds
   the validated anti-collapse target `0.6 * visits + 0.4 * p_net`.
4. Stores full `book` move list (and `start` FEN for EPD skewed starts) so pack_sp_v8.py emits
   history-only book rows giving rows 0..6 full 8-ply history & repetition counts.
5. Resignation calibration: `--resign-off-frac 0.1` disables resignation on 10% of games,
   logs `would_resign` and tracks false-resign rate.
6. Stores per-game generating `net` tag.
7. Supports mixed balanced (`8moves_v3.pgn`, skip >= 350) + skewed (`--skew-book UHO_Lichess_4852_v1.epd`,
   `--skew-frac 0.30`) opening pools with position-level exclusion against reserved, measure,
   skew (M1), and TCEC benchmark openings.
"""
import argparse, json, os, random, sys, time

import chess
import chess.pgn
import chess.syzygy
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
GM_DIR = HERE if os.path.isfile(os.path.join(HERE, "uci_gm.py")) else os.path.dirname(HERE)
sys.path.insert(0, GM_DIR)
sys.path.insert(0, os.path.join(GM_DIR, "data"))
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from mars_tree import _uci  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402
from loader import decode_board, decode_hist, move_index  # noqa: E402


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


def book_lines(path, plies, skip=350, excl=()):
    """Load opening lines from PGN, strictly skipping `skip` lines and excluding all benchmark keys."""
    if "8moves_v3" in os.path.basename(path).lower():
        assert skip >= 350, f"REFUSING to load 8moves_v3 with book_skip={skip} < 350 (1-100 reserved, 101-350 benchmark!)"
    lines = []
    idx = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            idx += 1
            if idx <= skip:
                continue
            mv = [m.uci() for m in g.mainline_moves()][:plies]
            if not mv:
                continue
            if excl:
                b = chess.Board()
                ok = True
                for u in mv:
                    b.push_uci(u)
                if bytes(board_key(b.fen()))[:34] in excl:
                    ok = False
                if not ok:
                    continue
            lines.append(mv)
    return lines


def load_epd_fens(path, excl=()):
    """Load skewed opening FENs from an EPD/FEN file (e.g., UHO_Lichess_4852_v1.epd), excluding benchmark keys."""
    fens = []
    if not path or not os.path.exists(path):
        return fens
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            # EPD has 4 fields (board, side, castling, ep); pad halfmove=0 fullmove=1 if needed
            fen = " ".join(parts[:6]) if (len(parts) >= 6 and parts[4].isdigit() and parts[5].isdigit()) else (" ".join(parts[:4]) + " 0 1")
            try:
                b = chess.Board(fen)
            except ValueError:
                continue
            if b.is_game_over():
                continue
            if excl and bytes(board_key(b.fen()))[:34] in excl:
                continue
            fens.append(b.fen())
    return fens


def tb_result(tb, board):
    if tb is None or chess.popcount(board.occupied) > 5 or board.castling_rights:
        return None
    try:
        wdl = tb.probe_wdl(board)
    except (KeyError, chess.syzygy.MissingTableError, IndexError):
        return None
    if wdl == 0 or abs(wdl) == 1:
        return "1/2-1/2"
    white_wins = (wdl > 0) == (board.turn == chess.WHITE)
    return "1-0" if white_wins else "0-1"


def tb_stm_value(tb, board):
    """Exact tablebase value in {-1.0, 0.0, +1.0} from side-to-move perspective, or None."""
    if tb is None or chess.popcount(board.occupied) > 5 or board.castling_rights:
        return None
    try:
        wdl = tb.probe_wdl(board)
    except (KeyError, chess.syzygy.MissingTableError, IndexError):
        return None
    if wdl == 0 or abs(wdl) == 1:
        return 0.0
    return 1.0 if wdl > 0 else -1.0


@torch.no_grad()
def root_net_eval(eng, board, hist_keys):
    """Run one tiny forward pass of the generating net on `board` with exact 8-ply history & repetition.
    Returns (q_net, d_net, {uci: p_net}). Works for both PrunedFastV7 and raw MambaGM."""
    ev = getattr(eng, "_ev", None)
    mdl = getattr(ev, "model", None) if ev is not None else None
    if mdl is None:
        mdl = eng.model
    mdl = getattr(mdl, "_orig_mod", mdl)
    dev = eng.dev if hasattr(eng, "dev") else next(mdl.parameters()).device

    bk = np.frombuffer(board_key(board.fen()), np.uint8).copy()
    b_t = torch.from_numpy(bk[None, :]).to(dev)
    pieces, glob, ep = decode_board(b_t)
    black = glob[:, 14].bool()

    hk = int(getattr(getattr(mdl, "cfg", None), "hist_k", 0))
    K = max(0, hk - 1)
    hkw = {}
    if K > 0:
        h_arr = np.zeros((1, K, 35), dtype=np.uint8)
        n_h = min(K, len(hist_keys))
        for j in range(n_h):
            h_arr[0, j] = hist_keys[-1 - j]
        hb = torch.from_numpy(h_arr).to(dev)
        hp, hm = decode_hist(hb, black)
        rep_cnt = 2 if board.is_repetition(3) else (1 if board.is_repetition(2) else 0)
        hkw = {"hist": hp, "hist_mask": hm, "rep": torch.tensor([rep_cnt], dtype=torch.long, device=dev)}

    use_amp = (dev.type == "cuda")
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
        out = mdl(pieces, glob, ep, **hkw) if hasattr(mdl, "K") else mdl(pieces, glob, ep, extras=True, **hkw)
    if isinstance(out, tuple):
        pol_logits, wdl_logits = out
    else:
        pol_logits, wdl_logits = out["pol"], out["wdl"]

    wp = F.softmax(wdl_logits.float(), dim=-1)[0]
    q_net = float((wp[0] - wp[2]).item())
    d_net = float(wp[1].item())

    legal = [m.uci() for m in board.legal_moves]
    if not legal:
        return q_net, d_net, {}
    mv_codes = torch.tensor([move_code(u) for u in legal], dtype=torch.long, device=dev)
    midx = move_index(mv_codes, black.expand(len(legal)))
    lg = pol_logits.float()[0, midx]
    probs = F.softmax(lg, dim=-1).cpu().numpy()
    p_dict = {u: round(float(p), 5) for u, p in zip(legal, probs)}
    return q_net, d_net, p_dict


def draw_prob_for_q(q_val, q_net, d_net):
    """Exact unbiased feasible WDL draw prob: r = clamp(D_net / max(1-|q_net|, 1e-4), 0, 1), d = r*(1-|q|)."""
    r = max(0.0, min(1.0, d_net / max(1.0 - abs(q_net), 1e-4)))
    q_c = max(-1.0, min(1.0, float(q_val)))
    d_val = r * (1.0 - abs(q_c))
    d_val = min(d_val, max(0.0, 1.0 - abs(q_c)))
    return round(float(d_val), 4)


def play_game_pcr(eng, a, book, skew_fens, tb, rng, net_tag):
    """Play one native V13 self-play game with full WDL d, forced-move safety, p_net, and resign calibration."""
    use_skew = bool(skew_fens) and (rng.random() < a.skew_frac)
    hist_keys = []
    if use_skew:
        start_fen = skew_fens[rng.randrange(len(skew_fens))]
        board = chess.Board(start_fen)
        start_book = []
    else:
        start_fen = chess.STARTING_FEN
        board = chess.Board()
        line = book[rng.randrange(len(book))] if book else []
        for u in line:
            hist_keys.append(np.frombuffer(board_key(board.fen()), np.uint8).copy())
            board.push_uci(u)
        start_book = list(line)

    eng._last = None
    no_resign = (rng.random() < a.resign_off_frac)
    would_resign = None
    moves, plies = [], []
    resign_run = draw_run = 0
    result = end = None
    own = 0
    deep_cnt = 0

    while True:
        if board.is_game_over(claim_draw=True):
            out = board.outcome(claim_draw=True)
            result, end = out.result(), out.termination.name.lower()
            break
        r = tb_result(tb, board)
        if r is not None:
            result, end = r, "tablebase"
            break
        if len(board.move_stack) >= a.max_plies:
            result, end = "1/2-1/2", "max_plies"
            break

        # Raw generating-net eval at root for exact unbiased draw share & anti-collapse policy
        q_net, d_net, p_net = root_net_eval(eng, board, hist_keys)

        is_deep = (a.deep_prob >= 1.0) or (rng.random() < a.deep_prob) or (own < 2)
        sims = a.deep_sims if is_deep else a.fast_sims
        mv, info = eng.search(board.copy(), sims=sims)
        forced = next((k for k in ("mate1", "single", "tablebase") if info.get(k)), None)

        if forced == "mate1":
            v = 1.0
            d = 0.0
            rec = {"n": {}, "q": {}, "v": v, "d": d, "t": "mate1", "s": 0}
        elif forced == "tablebase":
            tv = tb_stm_value(tb, board)
            v = float(tv) if tv is not None else round(q_net, 4)
            d = 1.0 if abs(v) < 1e-6 else 0.0
            rec = {"n": {}, "q": {}, "v": round(v, 4), "d": d, "t": "tablebase", "s": 0}
        elif forced == "single":
            # Never store fake v=0.0! Store v=None + net fallback (vn, dn); packer fills exact -root_q[next_ply]!
            v = q_net
            rec = {"n": {}, "q": {}, "v": None, "vn": round(q_net, 4), "dn": round(d_net, 4), "t": "single", "s": 0}
        elif is_deep:
            v = round(float(info.get("value", q_net)), 4)
            d = draw_prob_for_q(v, q_net, d_net)
            rec = {"n": {}, "q": {}, "p": p_net, "v": v, "d": d, "t": "d", "s": sims}
            codes, nv, wv = (np.asarray(x) for x in eng.last_tree.root_stats())
            nv = nv.astype(np.float64)
            wv = wv.astype(np.float64)
            for c, n, w in zip(codes, nv, wv):
                if n > 0:
                    u = _uci(int(c))
                    rec["n"][u] = int(n)
                    rec["q"][u] = round(float(w / n), 4)
            deep_cnt += 1
            if own < a.temp_plies and a.temp > 0 and nv.sum() > 0:
                p = nv ** (1.0 / a.temp)
                p /= p.sum()
                k = int(np.searchsorted(np.cumsum(p), rng.random()))
                mv = chess.Move.from_uci(_uci(int(codes[min(k, len(codes) - 1)])))
                rec["t"] = "dx"
        else:
            v = round(float(info.get("value", q_net)), 4)
            d = draw_prob_for_q(v, q_net, d_net)
            rec = {"n": {}, "q": {}, "p": p_net, "v": v, "d": d, "t": "f", "s": sims}
            if own < a.temp_plies and a.temp > 0:
                codes, nv, _ = (np.asarray(x) for x in eng.last_tree.root_stats())
                nv = nv.astype(np.float64)
                if nv.sum() > 0:
                    p = nv ** (1.0 / a.temp)
                    p /= p.sum()
                    k = int(np.searchsorted(np.cumsum(p), rng.random()))
                    mv = chess.Move.from_uci(_uci(int(codes[min(k, len(codes) - 1)])))
                    rec["t"] = "fx"

        own += 1
        wv_ = v if board.turn == chess.WHITE else -v
        resign_run = resign_run + 1 if (forced is None and abs(v) >= a.resign) else 0
        draw_run = draw_run + 1 if (forced is None and abs(v) <= a.drawv and len(board.move_stack) >= a.draw_after) else 0
        plies.append(rec)
        moves.append(mv.uci())
        hist_keys.append(np.frombuffer(board_key(board.fen()), np.uint8).copy())
        board.push(mv)

        if resign_run >= a.resign_plies:
            if would_resign is None:
                would_resign = [len(moves) - 1, round(float(wv_), 4)]
            if not no_resign:
                result, end = ("1-0" if wv_ > 0 else "0-1"), "resign"
                break
        if draw_run >= a.draw_plies:
            result, end = "1/2-1/2", "draw_adjudication"
            break

    return {
        "net": net_tag,
        "start": start_fen,
        "book": start_book,
        "skew": use_skew,
        "no_resign": no_resign,
        "would_resign": would_resign,
        "moves": moves,
        "result": result,
        "end": end,
        "deep": deep_cnt,
        "plies": plies,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--net-tag", default="", help="Per-game generating net identifier")
    ap.add_argument("--deep-sims", type=int, default=1600)
    ap.add_argument("--fast-sims", type=int, default=1600)
    ap.add_argument("--deep-prob", type=float, default=1.0)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--book", default="/mnt/books/8moves_v3.pgn")
    ap.add_argument("--book-skip", type=int, default=350, help="Skip first N book lines (>=350 required for 8moves_v3!)")
    ap.add_argument("--book-plies", type=int, default=16)
    ap.add_argument("--skew-book", default="", help="Optional skewed EPD/FEN opening book (e.g. UHO_Lichess_4852_v1.epd)")
    ap.add_argument("--skew-frac", type=float, default=0.0, help="Fraction of games started from --skew-book (0 = off)")
    ap.add_argument("--temp-plies", type=int, default=16)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--resign", type=float, default=0.95)
    ap.add_argument("--resign-plies", type=int, default=6)
    ap.add_argument("--resign-off-frac", type=float, default=0.1, help="Fraction of games with resignation disabled for false-resign calibration")
    ap.add_argument("--drawv", type=float, default=0.05)
    ap.add_argument("--draw-plies", type=int, default=30)
    ap.add_argument("--draw-after", type=int, default=80)
    ap.add_argument("--max-plies", type=int, default=360)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--nncache", type=int, default=500000)
    ap.add_argument("--sel-mult", type=float, default=4.0)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--compile-buckets", default="8,16,32,64")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["g"])
                except (ValueError, KeyError):
                    pass

    excl_paths = [
        os.path.join(GM_DIR, "infra", name)
        for name in ("reserved_openings.json", "measure_openings.json", "skew_openings.json", "tcec_openings.json")
    ]
    excl = load_excluded_keys(excl_paths)
    book = book_lines(a.book, a.book_plies, skip=a.book_skip, excl=excl) if a.book and os.path.exists(a.book) else []
    skew_fens = load_epd_fens(a.skew_book, excl=excl) if (a.skew_book and a.skew_frac > 0) else []
    tb = chess.syzygy.open_tablebase(a.syzygy) if a.syzygy and os.path.isdir(a.syzygy) else None
    net_tag = a.net_tag or os.path.basename(a.ckpt)

    eng = PuctRS(
        load(a.ckpt, dev), dev,
        sims=a.deep_sims, batch=a.batch,
        syzygy=a.syzygy if tb else None,
        reuse=True, graphs=dev.type == "cuda",
        compile=a.compile if dev.type == "cuda" else "",
        compile_buckets=tuple(int(x) for x in a.compile_buckets.split(",") if x),
        leaf="wdl", q0="fpu", fpu=0.33, ptemp=1.0,
        nncache=a.nncache, sel_mult=a.sel_mult,
        tb_tree=5 if tb else 0, rep=2, proven=True, hist_cache_k=0,
    )
    eng.warmup()
    print(
        f"reanalyse_v8: net={net_tag} book={len(book)} (skip {a.book_skip}) skew={len(skew_fens)} ({a.skew_frac:.0%}) "
        f"excl={len(excl)} tb={'on' if tb else 'off'} deep={a.deep_sims} ({a.deep_prob:.0%}) "
        f"resign_off={a.resign_off_frac:.0%} | {len(done)}/{a.games} done",
        flush=True,
    )
    t0 = time.time()
    n_deep = n_tot = n_cal_res = n_cal_false = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a", encoding="utf-8", newline="\n") as out:
        for g in range(a.games):
            if g in done:
                continue
            rng = random.Random(a.seed * 100003 + g)
            rec = play_game_pcr(eng, a, book, skew_fens, tb, rng, net_tag)
            rec = {"g": g, **rec}
            out.write(json.dumps(rec, separators=(",", ":")) + "\n")
            out.flush()
            n_deep += rec["deep"]
            n_tot += len(rec["plies"])
            if rec["no_resign"] and rec["would_resign"] is not None:
                n_cal_res += 1
                pred_res = "1-0" if rec["would_resign"][1] > 0 else "0-1"
                if rec["result"] != pred_res:
                    n_cal_false += 1
            el = max(time.time() - t0, 1e-6)
            cal_str = f" cal_false={n_cal_false}/{n_cal_res}" if n_cal_res else ""
            print(
                f"game {g}: {rec['result']} {rec['end']} {len(rec['moves'])}p ({rec['deep']} deep, skew={int(rec['skew'])}) | "
                f"deep={n_deep} ({n_deep/el:.2f}/s) tot={n_tot}{cal_str} in {el/60:.1f}m",
                flush=True,
            )


if __name__ == "__main__":
    main()

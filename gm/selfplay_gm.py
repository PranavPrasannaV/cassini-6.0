"""Self-play games of PUCT-RS.

Cassini plays itself at a fixed node budget per move. Each game starts from a random line of
the match book (first BOOK_PLIES plies, as fastchess plays it), then the first TEMP_PLIES plies of
the engine's own play pick a move with probability proportional to visits^(1/temp); after that the
most visited move (the engine's normal rule). Every searched position is recorded with the root
visit counts and root Q of each visited move, so the same games serve as positions to relabel with
an Lc0 + BT4 search and as Cassini's own search targets.

Ends: checkmate / stalemate / insufficient material / 50 moves / threefold (python-chess, claimed);
5-man Syzygy WDL; resign when |value| >= RESIGN for RESIGN_PLIES consecutive plies (both sides'
searches agree); draw when |value| <= DRAWV for DRAW_PLIES consecutive plies after ply DRAW_AFTER;
draw at MAX_PLIES.

One JSON line per game (resumable: games already in OUT are skipped, game g uses seed SEED*100003+g):
  {"g": g, "start": fen, "book": [uci...], "moves": [uci...], "result": "1-0"|"0-1"|"1/2-1/2",
   "end": reason, "plies": [{"n": {uci: visits}, "q": {uci: Q}, "v": value, "t": tag} ...]}
plies[k] belongs to the position before moves[k]; "t" is "s" (searched), "x" (sampled at temperature)
or a forced-move tag ("mate1", "single", "tablebase") with empty n/q.

    python selfplay_gm.py --ckpt CK --sims 800 --games 200 --seed 1 --book 8moves_v3.pgn --out g.jsonl
"""
import argparse, json, os, random, sys, time

import chess
import chess.pgn
import chess.syzygy
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from mars_tree import _uci  # noqa: E402


def book_lines(path, plies):
    lines = []
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            mv = [m.uci() for m in g.mainline_moves()][:plies]
            if mv:
                lines.append(mv)
    return lines


def tb_result(tb, board):
    """'1-0' / '0-1' / '1/2-1/2' from 5-man Syzygy, or None."""
    if tb is None or chess.popcount(board.occupied) > 5 or board.castling_rights:
        return None
    try:
        wdl = tb.probe_wdl(board)
    except (KeyError, chess.syzygy.MissingTableError, IndexError):
        return None
    if wdl == 0 or abs(wdl) == 1:                   # draw, or a cursed win / blessed loss
        return "1/2-1/2"
    white_wins = (wdl > 0) == (board.turn == chess.WHITE)
    return "1-0" if white_wins else "0-1"


def play_game(eng, a, book, tb, rng):
    board = chess.Board()
    line = book[rng.randrange(len(book))] if book else []
    for u in line:
        board.push_uci(u)
    start_book = list(line)
    eng._last = None                                # tree reuse never spans games
    moves, plies = [], []
    resign_run = draw_run = 0
    result = end = None
    own = 0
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
        mv, info = eng.search(board.copy(), sims=a.sims)
        rec = {"n": {}, "q": {}, "v": round(float(info.get("value", 0.0)), 4), "t": "s"}
        forced = next((k for k in ("mate1", "single", "tablebase") if info.get(k)), None)
        if forced:
            rec["t"] = forced
        else:
            codes, nv, wv = (np.asarray(x) for x in eng.last_tree.root_stats())
            nv = nv.astype(np.float64); wv = wv.astype(np.float64)
            for c, n, w in zip(codes, nv, wv):
                if n > 0:
                    u = _uci(int(c))
                    rec["n"][u] = int(n); rec["q"][u] = round(float(w / n), 4)
            if own < a.temp_plies and a.temp > 0 and nv.sum() > 0:
                p = nv ** (1.0 / a.temp); p /= p.sum()
                k = int(np.searchsorted(np.cumsum(p), rng.random()))
                mv = chess.Move.from_uci(_uci(int(codes[min(k, len(codes) - 1)])))
                rec["t"] = "x"
        own += 1
        # resign / draw adjudication on the searching side's value (white's view for the run)
        v = rec["v"]
        wv_ = v if board.turn == chess.WHITE else -v
        resign_run = resign_run + 1 if (forced is None and abs(v) >= a.resign) else 0
        draw_run = draw_run + 1 if (forced is None and abs(v) <= a.drawv
                                    and len(board.move_stack) >= a.draw_after) else 0
        plies.append(rec); moves.append(mv.uci())
        board.push(mv)
        if resign_run >= a.resign_plies:
            result, end = ("1-0" if wv_ > 0 else "0-1"), "resign"
            break
        if draw_run >= a.draw_plies:
            result, end = "1/2-1/2", "draw_adjudication"
            break
    return {"start": chess.STARTING_FEN, "book": start_book, "moves": moves, "result": result,
            "end": end, "plies": plies}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--book", default="/mnt/books/8moves_v3.pgn")
    ap.add_argument("--book-plies", type=int, default=16)
    ap.add_argument("--temp-plies", type=int, default=10)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--resign", type=float, default=0.95)
    ap.add_argument("--resign-plies", type=int, default=6)
    ap.add_argument("--drawv", type=float, default=0.05)
    ap.add_argument("--draw-plies", type=int, default=30)
    ap.add_argument("--draw-after", type=int, default=80)
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--compile-buckets", default="64")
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
                    pass                            # a line cut off by an interrupted run: replayed
    book = book_lines(a.book, a.book_plies) if a.book and os.path.exists(a.book) else []
    tb = chess.syzygy.open_tablebase(a.syzygy) if a.syzygy and os.path.isdir(a.syzygy) else None
    eng = PuctRS(load(a.ckpt, dev), dev, sims=a.sims, syzygy=a.syzygy if tb else None, reuse=True,
                 graphs=dev.type == "cuda", compile=a.compile if dev.type == "cuda" else "",
                 compile_buckets=tuple(int(x) for x in a.compile_buckets.split(",") if x))
    eng.warmup()
    print(f"selfplay: {len(book)} book lines, tablebases {'on' if tb else 'off'}, "
          f"{len(done)} of {a.games} games already done", flush=True)
    t0 = time.time(); n_pos = 0
    with open(a.out, "a", encoding="utf-8") as out:
        for g in range(a.games):
            if g in done:
                continue
            rng = random.Random(a.seed * 100003 + g)
            rec = play_game(eng, a, book, tb, rng)
            rec = {"g": g, **rec}
            out.write(json.dumps(rec, separators=(",", ":")) + "\n"); out.flush()
            n_pos += len(rec["plies"])
            el = time.time() - t0
            print(f"game {g}: {rec['result']} {rec['end']} {len(rec['moves'])} plies | "
                  f"{n_pos} positions in {el / 60:.1f} min ({n_pos / max(el, 1e-9):.2f}/s)", flush=True)


if __name__ == "__main__":
    main()

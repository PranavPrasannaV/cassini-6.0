"""Time-allocation headroom: where does more search find a better move?

On the census positions in shell_a.json (surprise moves where the eval later collapsed, plus controls; every legal
move already graded by Stockfish), the search (PUCT-RS, bucket 64, fresh tree) picks a move at 4k, 16k (about a game
move) and 48k (3x) visits. Offline: the Stockfish loss of each pick per kind, so the headroom of 3x time on surprises
vs controls, and the root statistics a time rule could read (move changes 4k -> 16k, root Q, visit spread).

    python time_headroom.py --ckpt v3S.pt --shell shell_a.json --out head.json [--controls 98]
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shell", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--controls", type=int, default=98)
    ap.add_argument("--budgets", default="4000,16000,48000")
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", default="default")
    ap.add_argument("--limit", type=int, default=0, help="only the first N surprise positions (smoke test; 0 = all)")
    a = ap.parse_args()
    import chess
    import torch
    from mars_tree import _uci
    from puct_rs import PuctRS
    from uci_gm import load
    from wm_shell import _board
    rows = json.load(open(a.shell))["rows"]
    # the census positions with their game histories (repetition flags), matched by FEN
    hist = {p["fen"]: p for p in json.load(open(os.path.join(HERE, "data", "shell_pos.json")))}
    sur = [r for r in rows if r["kind"] == "surprise"]
    ctl = [r for r in rows if r["kind"] == "control"]
    rng = np.random.default_rng(0)
    ctl = [ctl[i] for i in sorted(rng.choice(len(ctl), min(a.controls, len(ctl)), replace=False))]
    if a.limit:
        sur = sur[:a.limit]
    pos = sur + ctl
    dev = torch.device(a.device)
    eng = PuctRS(load(a.ckpt, dev), dev, sims=4000, batch=64, syzygy=a.syzygy if os.path.isdir(a.syzygy) else None,
                 compile=a.compile, compile_buckets=(64,))
    budgets = [int(x) for x in a.budgets.split(",")]
    eng.search(chess.Board(), sims=256)                    # compile + capture outside the timings
    out, t0 = [], time.time()
    for k, r in enumerate(pos):
        b = _board(hist[r["fen"]])
        rec = {"fen": r["fen"], "kind": r["kind"], "game_move": r["game_move"], "searches": {}}
        for n in budgets:
            t1 = time.time()
            mv, info = eng.search(b.copy(), sims=n)
            codes, nv, wv = eng.last_tree.root_stats()
            nv = np.asarray(nv, float); wv = np.asarray(wv, float)
            order = np.argsort(-nv)[:5]
            rec["searches"][str(n)] = {
                "move": mv.uci() if mv else None, "value": info.get("value"), "nodes": info.get("nodes"),
                "secs": round(time.time() - t1, 2),
                "top": [(_uci(codes[i]), int(nv[i]), float(wv[i] / max(nv[i], 1))) for i in order]}
        out.append(rec)
        if k % 10 == 0:
            print(f"{k}/{len(pos)} {r['kind']}: game {r['game_move']} picks "
                  f"{[rec['searches'][str(n)]['move'] for n in budgets]} ({time.time() - t0:.0f}s)", flush=True)
        if k % 20 == 0:
            json.dump({"ckpt": a.ckpt, "budgets": budgets, "rows": out}, open(a.out, "w"))
    # scoring with the census's Stockfish grades of every legal move
    S = {}
    by_fen = {r["fen"]: r for r in rows}
    for kind in ("surprise", "control"):
        rs = [x for x in out if x["kind"] == kind]
        S[kind] = {"n": len(rs), "game_loss": float(np.mean([by_fen[x["fen"]]["loss"][x["game_move"]] for x in rs]))}
        for n in budgets:
            ls = [by_fen[x["fen"]]["loss"].get(x["searches"][str(n)]["move"], np.nan) for x in rs]
            S[kind][f"loss@{n}"] = float(np.nanmean(ls))
            S[kind][f"big@{n}"] = int(np.nansum(np.array(ls) > 0.1))
        d = [by_fen[x["fen"]]["loss"].get(x["searches"][str(budgets[1])]["move"], np.nan) -
             by_fen[x["fen"]]["loss"].get(x["searches"][str(budgets[2])]["move"], np.nan) for x in rs]
        d = np.array(d, float); d = d[~np.isnan(d)]
        S[kind]["gain_3x"] = float(d.mean()); S[kind]["gain_3x_ci95"] = float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))
        S[kind]["changed_3x"] = float(np.mean([x["searches"][str(budgets[1])]["move"] != x["searches"][str(budgets[2])]["move"] for x in rs]))
    json.dump({"ckpt": a.ckpt, "budgets": budgets, "summary": S, "rows": out}, open(a.out, "w"), indent=1)
    print(json.dumps(S, indent=1), flush=True)


if __name__ == "__main__":
    main()

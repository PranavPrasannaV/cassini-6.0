"""Does BT4 need the real move history?

    python c1_history.py --net BT4.pb.gz --ckpt V5.pt --pos c1_pos.json --out OUT.json [--fake-lc0] [--device cuda]

The BT4 training labels (data/bt4_label.py) are computed from a FEN alone: lc0 fills the missing history planes
(FillEmptyHistory::FEN_ONLY), while Lc0 in play sees the real last 8 positions. On positions from our own games
(c1_pos_build.py: openings 101+, plies 17-160, the game's moves as the history) this evaluates BT4 both ways, and the
--ckpt evaluator ("v5" below and in the output; it only ever sees the position), and reports:
  shift  = BT4 with history vs BT4 from the FEN: KL(hist || fen) of the policy over the legal moves (softmax of the
           raw logits, T = 1, as the labels were made), top-1 agreement, |expected score difference|
  v5 err = v5 vs BT4 from the FEN (what v5 was trained toward): KL(fen || v5), top-1, |expected score difference|
  ratio  = mean shift KL / mean v5 KL. Above 0.25, history changes the labels by more than a quarter of v5's own
           distillation error and is worth giving to the evaluator; below it, history can be ignored.
Broken down by whether a legal move repeats an earlier position of the game (the case only history can see), and
by ply. BT4's expected score = W + D/2 = (1 + q) / 2; v5's = its value head (trained toward BT4's).

The history state is checked: its legal moves must equal python-chess's for the position (else the history was
misparsed); castling in the history is tried as python-chess writes it (e1g1) and, on a mismatch, as lc0 writes it
internally (e1h1). Positions where neither matches are dropped and counted; more than 1% dropped fails the run.
--fake-lc0: a stand-in for lczero.backends (CPU plumbing test; numbers meaningless).
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import chess  # noqa: E402

TO_LC0 = {"e1g1": "e1h1", "e1c1": "e1a1", "e8g8": "e8h8", "e8c8": "e8a8"}
FROM_LC0 = {v: k for k, v in TO_LC0.items()}


class FakeLc0:
    """CPU stand-in with lc0's adapter interface: policy logits from a hash of (history, move), q from the history
    length, castling written king-takes-rook as lc0 does."""

    class _GS:
        def __init__(self, fen, moves):
            self.b = chess.Board(fen)
            for u in moves or []:
                self.b.push_uci(u)
            self.h = len(moves or [])

        def as_input(self, be):
            return self

        def moves(self):
            return [TO_LC0.get(m.uci(), m.uci()) if self.b.is_castling(m) else m.uci() for m in self.b.legal_moves]

        def policy_indices(self):
            return list(range(len(self.moves())))

    class _Out:
        def __init__(self, gs):
            self.gs = gs

        def q(self):
            return float(np.tanh(0.01 * self.gs.h))

        def d(self):
            return 0.3

    def __init__(self):
        self.be = None

    def state(self, fen, moves=None):
        return self._GS(fen, moves)

    def evaluate(self, inputs):
        return [self._Out(g) for g in inputs]

    def p_raw(self, o, idx):
        ms = o.gs.moves()
        return [(hash((o.gs.h % 3, ms[i])) % 1000) / 300.0 for i in idx]


def kl(p, q):
    p = np.clip(p, 1e-9, 1); q = np.clip(q, 1e-9, 1)
    return float((p * (np.log(p) - np.log(q))).sum())


def bt4_eval(lc, states, ucis):
    """BT4's (policy over ucis[i] in that order, expected score, ok) for each state; ok = its legal moves are
    exactly ucis[i] (castling mapped from lc0's king-takes-rook)."""
    outs = lc.evaluate([s.as_input(lc.be) for s in states])
    res = []
    for s, o, want in zip(states, outs, ucis):
        ms = [FROM_LC0.get(u, u) if FROM_LC0.get(u, u) in want and u not in want else u for u in s.moves()]
        raw = np.asarray(lc.p_raw(o, s.policy_indices()), np.float64)
        if set(ms) != set(want) or len(ms) != len(want):
            res.append((None, None, False))
            continue
        e = np.exp(raw - raw.max()); e /= e.sum()
        pm = dict(zip(ms, e))
        res.append((np.array([pm[u] for u in want]), (1.0 + o.q()) / 2.0, True))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fake-lc0", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    import torch
    from uci_gm import load, evaluate
    dev = torch.device(a.device)
    t0 = time.time()
    if a.fake_lc0:
        lc = FakeLc0()
    else:
        from bt4_label import Lc0
        lc = Lc0(a.net, "cuda-fp16", 0, 512)
    model = load(a.ckpt, dev)
    P = json.load(open(a.pos))
    games, samples = P["games"], P["samples"][:a.limit or None]

    # positions: board after `ply` moves, its legal moves (python-chess UCI), history flags
    rows = []
    for gi, ply in samples:
        g = games[gi]
        b = chess.Board(g["start"])
        for u in g["moves"][:ply]:
            b.push_uci(u)
        legal = [m.uci() for m in b.legal_moves]
        rep_child = False
        for m in b.legal_moves:
            b.push(m)
            rep_child |= b.is_repetition(2)
            b.pop()
        rows.append({"g": gi, "ply": ply, "board": b, "legal": legal, "rep_now": b.is_repetition(2),
                     "rep_child": rep_child, "hm": b.halfmove_clock})
    print(f"{len(rows)} positions from {len(games)} games; rep_child {sum(r['rep_child'] for r in rows)}, "
          f"rep_now {sum(r['rep_now'] for r in rows)} ({time.time() - t0:.0f}s)", flush=True)

    out = []
    enc = {"plain": 0, "lc0_castle": 0, "dropped": 0}
    for s in range(0, len(rows), a.batch):
        R = rows[s:s + a.batch]
        hist_moves = [games[r["g"]]["moves"][:r["ply"]] for r in R]
        H = bt4_eval(lc, [lc.state(games[r["g"]]["start"], m) for r, m in zip(R, hist_moves)], [r["legal"] for r in R])
        bad = [i for i, h in enumerate(H) if not h[2]]
        if bad:                                          # castling in lc0's own spelling
            alt = []
            for i in bad:
                r = R[i]
                b = chess.Board(games[r["g"]]["start"])
                ms = []
                for u in hist_moves[i]:
                    mv = chess.Move.from_uci(u)
                    ms.append(TO_LC0.get(u, u) if b.is_castling(mv) else u)
                    b.push(mv)
                alt.append(lc.state(games[r["g"]]["start"], ms))
            H2 = bt4_eval(lc, alt, [R[i]["legal"] for i in bad])
            for i, h in zip(bad, H2):
                H[i] = h
                enc["lc0_castle" if h[2] else "dropped"] += 1
        enc["plain"] += len(R) - len(bad)
        F = bt4_eval(lc, [lc.state(r["board"].fen()) for r in R], [r["legal"] for r in R])
        V = evaluate(model, [r["board"] for r in R], dev)
        for r, h, f, v in zip(R, H, F, V):
            if not (h[2] and f[2]):
                if h[2] and not f[2]:
                    enc["dropped"] += 1
                continue
            ms, pol, _, val = v
            assert [m.uci() for m in ms] == r["legal"]
            pv = torch.softmax(pol.float(), 0).numpy().astype(np.float64)
            ph, pf = h[0], f[0]
            out.append({"ply": r["ply"], "rep_child": r["rep_child"], "rep_now": r["rep_now"], "hm": r["hm"],
                        "n": len(r["legal"]), "kl_hf": kl(ph, pf), "kl_fv": kl(pf, pv), "kl_hv": kl(ph, pv),
                        "top_hf": int(ph.argmax() == pf.argmax()), "top_fv": int(pf.argmax() == pv.argmax()),
                        "top_hv": int(ph.argmax() == pv.argmax()),
                        "es_h": h[1], "es_f": f[1], "es_v": float(val),
                        "fen": r["board"].fen(), "best_h": r["legal"][int(ph.argmax())],
                        "best_f": r["legal"][int(pf.argmax())]})
        print(f"[{time.time() - t0:5.0f}s] {s + len(R)}/{len(rows)} {enc}", flush=True)
    n = len(rows)
    assert enc["dropped"] <= 0.01 * n, f"history check failed on {enc['dropped']} of {n} positions: {enc}"

    def summ(sel):
        if not sel:
            return {"n": 0}
        f = lambda k: float(np.mean([x[k] for x in sel]))
        es = lambda a_, b_: float(np.mean([abs(x[a_] - x[b_]) for x in sel]))
        d = {"n": len(sel), "kl_hist_fen": f("kl_hf"), "kl_fen_v5": f("kl_fv"), "kl_hist_v5": f("kl_hv"),
             "top1_hist_fen": f("top_hf"), "top1_fen_v5": f("top_fv"), "top1_hist_v5": f("top_hv"),
             "es_abs_hist_fen": es("es_h", "es_f"), "es_abs_fen_v5": es("es_f", "es_v"),
             "es_abs_hist_v5": es("es_h", "es_v")}
        d["ratio_kl"] = d["kl_hist_fen"] / max(d["kl_fen_v5"], 1e-12)
        d["ratio_es"] = d["es_abs_hist_fen"] / max(d["es_abs_fen_v5"], 1e-12)
        return d

    rep = {"positions": n, "kept": len(out), "history_encoding": enc, "net": os.path.basename(a.net) or "fake",
           "ckpt": a.ckpt, "all": summ(out), "rep_child": summ([x for x in out if x["rep_child"]]),
           "no_rep": summ([x for x in out if not x["rep_child"]]),
           "ply_17_40": summ([x for x in out if x["ply"] <= 40]),
           "ply_41_80": summ([x for x in out if 40 < x["ply"] <= 80]),
           "ply_81_160": summ([x for x in out if x["ply"] > 80]),
           "hm_ge_40": summ([x for x in out if x["hm"] >= 40]),
           "bar": "history matters if all.ratio_kl > 0.25 (V6_FINAL_PLAN C1a)",
           "largest_shift": sorted(({k: x[k] for k in ("fen", "ply", "kl_hf", "best_h", "best_f", "es_h", "es_f",
                                                         "rep_child")} for x in out), key=lambda x: -x["kl_hf"])[:15],
           "seconds": round(time.time() - t0)}
    rep["verdict"] = "HISTORY MATTERS" if rep["all"].get("ratio_kl", 0) > 0.25 else "history closed"
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("positions", "kept", "history_encoding", "all", "rep_child", "verdict")}),
          flush=True)
    print("C1HIST OK")


if __name__ == "__main__":
    main()

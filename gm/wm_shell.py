"""Root-shell census: would a cheap full-width shell at the root have caught the moves that lost
games, and what would it cost on the moves that did not?

Positions come from match PGNs: "surprise" = the engine's own eval fell >= --drop pawns by its
next move (from -1.5 <= eval < 3, --min-eval: a refutation it did not see); "control" = positions where it did not
fall (no drop >= 0.3), sampled from the same games. For every legal move m at the root, seven
estimates of the mover's win probability, all from the evaluator EVAL and the world model WM:

  Q0     the evaluator's Q head at the root (what PUCT's first-play values come from)
  E1     the evaluator on the child: 1 - max Q (opponent to move)
  E2     full width two plies, evaluator: min over replies of max Q at the grandchild
  W1/W2  the same with the world model's Q head, primed at the root, one / two O(1) steps
  W3     three plies (our move, every reply, our best answer) on the world model alone: ~27k
         steps per position, the depth the evaluator cannot afford in a game (skipped past 40k)
  E1v/W1v  E1/W1 from the value heads instead of max Q

Stockfish grades every legal move (win probability lost vs its best, --sf-nodes per analysis),
so any selection rule can be scored offline from the saved rows. Reported per kind (surprise / control): each estimate's
pick loss, and a VETO rule as an engine would use it: keep the game move unless the estimate
rates it more than delta below the estimate's own best move. A shell is worth building if a
veto cuts the surprise loss without adding loss on the controls.

    python wm_shell.py positions --pgn 'dir/*.pgn' --engines NAME1,NAME2 --out pos.json
    python wm_shell.py run --ckpt EVAL.pt --wm WM.pt --pos pos.json --sf /mnt/bin/stockfish --out shell.json
"""
import argparse, concurrent.futures as cf, glob, io, json, os, sys, time

import chess
import chess.pgn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))

EST = ("Q0", "E1", "E1v", "E2", "W1", "W1v", "W2", "W3")
DELTAS = (0.02, 0.05, 0.1, 0.2)


def _comment_eval(c):
    import re
    m = re.match(r"\s*([+-]?)(M?)([\d.]+)/\d+", c or "")
    if not m:
        return None
    v = 100.0 if m.group(2) else float(m.group(3))
    return -v if m.group(1) == "-" else v


def positions(a):
    files = [f for g in a.pgn for f in sorted(glob.glob(g))]
    engines = set(a.engines.split(","))
    sur, ctl = [], []
    for f in files:
        pg = io.StringIO(open(f, errors="replace").read())
        gi = 0
        while True:
            g = chess.pgn.read_game(pg)
            if g is None:
                break
            gi += 1
            for color in (chess.WHITE, chess.BLACK):
                name = g.headers.get("White" if color else "Black")
                if name not in engines:
                    continue
                b = g.board()
                mine = []
                for node in g.mainline():
                    if b.turn == color:
                        ev = _comment_eval(node.comment)
                        if ev is not None:
                            mine.append((b.copy(), node.move, ev))
                    b.push(node.move)
                for k, ((b0, mv, e0), (_, _, e1)) in enumerate(zip(mine, mine[1:])):
                    if abs(e0) >= 3 or e0 < a.min_eval or b0.legal_moves.count() < 2:
                        continue
                    rec = {"fen": b0.fen(), "moves": [m.uci() for m in b0.move_stack],
                           "start": g.headers.get("FEN", chess.STARTING_FEN), "game_move": mv.uci(),
                           "eval_before": e0, "eval_after": e1, "engine": name,
                           "game": f"{os.path.basename(f)}#{gi}", "result": g.headers.get("Result")}
                    if e1 <= e0 - a.drop:
                        sur.append({**rec, "kind": "surprise"})
                    elif e1 > e0 - 0.3:
                        ctl.append({**rec, "kind": "control"})
    rng = np.random.default_rng(0)
    n_ctl = min(len(ctl), a.ctrl * len(sur))
    keep = sorted(rng.choice(len(ctl), n_ctl, replace=False).tolist()) if n_ctl else []
    out = sur + [ctl[i] for i in keep]
    print(f"{len(sur)} surprise + {len(keep)} control positions (of {len(ctl)}) from {len(files)} files")
    json.dump(out, open(a.out, "w"), indent=1)


def _board(p):
    b = chess.Board(p["start"])
    for u in p["moves"]:
        b.push_uci(u)
    assert b.fen() == p["fen"]
    return b


def _terminal(b, mover):
    """Win probability for `mover` if b is over (claiming draws), else None."""
    o = b.outcome(claim_draw=True)
    if o is None:
        return None
    return 0.5 if o.winner is None else (1.0 if o.winner == mover else 0.0)


class Est:
    """Evaluator and world-model readouts for batches of boards."""

    def __init__(self, ckpt, wm, device):
        import torch
        from uci_gm import load
        from mars_wm import load_wm
        self.torch, self.dev = torch, torch.device(device)
        self.model = load(ckpt, self.dev)
        self.wm = load_wm(wm, self.dev) if wm else None

    def evaluate(self, boards):
        """-> per board (legal moves, Q win probs, value) for the side to move."""
        from uci_gm import evaluate
        out = []
        for i in range(0, len(boards), 512):
            out += [(ms, q.numpy().astype(np.float64), v) for ms, _, q, v in evaluate(self.model, boards[i:i + 512], self.dev)]
        return out

    def _enc(self, boards):
        torch = self.torch
        from loader import decode_board
        from chessbench_map import board_key
        keys = np.stack([np.frombuffer(board_key(b.fen()), np.uint8) for b in boards])
        legal = [list(b.legal_moves) for b in boards]
        pieces, glob, ep = decode_board(torch.from_numpy(keys).to(self.dev))
        extra = torch.tensor([[float(b.is_check()), len(l) / 64.0] for b, l in zip(boards, legal)], device=self.dev)
        return pieces, glob, ep, extra, legal

    def _read(self, heads, glob, legal):
        torch = self.torch
        from loader import move_index
        from chessbench_map import move_code
        from model import value_from_bins
        cnt = [len(l) for l in legal]
        rows = torch.from_numpy(np.repeat(np.arange(len(legal)), cnt)).to(self.dev)
        codes = torch.tensor([move_code(m.uci()) for l in legal for m in l], dtype=torch.long, device=self.dev)
        q = torch.sigmoid(heads[1][rows, move_index(codes, glob[:, 14].bool()[rows])].float()).cpu().numpy()
        v = value_from_bins(heads[2]).cpu().numpy()
        out, off = [], 0
        for i, n in enumerate(cnt):
            out.append((q[off:off + n].astype(np.float64), float(v[i])))
            off += n
        return out

    def wm_tree(self, root, kids, grand, grand3=None):
        """World model primed at root: heads at each child (one step), each grandchild (two
        steps) and, with grand3 (per kid, per grandchild, its live children), each great-
        grandchild (three steps). kids: boards; grand: per kid a list of boards (may be empty)."""
        torch = self.torch
        from world_model import select_state
        ac = torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda")
        with torch.no_grad(), ac:
            pr, gr, ep, er, _ = self._enc([root])
            _, _, _, h, _ = self.model(pr, gr, ep, return_hidden=True)
            _, st = self.wm.prime(h, pr, gr, er)
            pk, gk, _, ek, lk = self._enc(kids)
            n = len(kids)
            sk = select_state(st, torch.zeros(n, dtype=torch.long, device=self.dev))
            hk, sk = self.wm.step(sk, pk, gk, ek, pr.expand(n, -1), torch.ones(n, dtype=torch.long, device=self.dev))
            kid_out = self._read(hk, gk, lk)
            self.kid_drift = hk[4].float().cpu().numpy()        # drift head at each child
            flat = [(i, gi, g) for i, gs in enumerate(grand) for gi, g in enumerate(gs)]
            gr_out = [[] for _ in kids]
            g3_out = [[] for _ in kids]
            for s in range(0, len(flat), 512):
                part = flat[s:s + 512]
                idx = torch.tensor([i for i, _, _ in part], dtype=torch.long, device=self.dev)
                pg, gg, _, eg, lg = self._enc([g for _, _, g in part])
                hg, sg = self.wm.step(select_state(sk, idx), pg, gg, eg, pk[idx],
                                      torch.full((len(part),), 2, dtype=torch.long, device=self.dev))
                for (i, _, _), o in zip(part, self._read(hg, gg, lg)):
                    gr_out[i].append(o)
                if grand3 is None:
                    continue
                f3 = [(j, x) for j, (i, gi, _) in enumerate(part) for x in grand3[i][gi]]
                outs = [[] for _ in part]
                for s3 in range(0, len(f3), 1024):
                    p3 = f3[s3:s3 + 1024]
                    idx3 = torch.tensor([j for j, _ in p3], dtype=torch.long, device=self.dev)
                    ph, gh, _, eh, lh = self._enc([x for _, x in p3])
                    hh, _ = self.wm.step(select_state(sg, idx3), ph, gh, eh, pg[idx3],
                                         torch.full((len(p3),), 3, dtype=torch.long, device=self.dev))
                    for (j, _), o in zip(p3, self._read(hh, gh, lh)):
                        outs[j].append(o)
                for (i, _, _), o in zip(part, outs):
                    g3_out[i].append(o)
        return kid_out, gr_out, g3_out


def _quick_terminal(b, mover):
    """_terminal without repetition claims (no move stack): mate, stalemate, bare material."""
    if b.is_checkmate():
        return 0.0 if b.turn == mover else 1.0
    if b.is_stalemate() or b.is_insufficient_material():
        return 0.5
    return None


def shell(est, b, w3_cap=40000):
    """All estimates for every legal move of b, the mover's win probability."""
    mover = b.turn
    moves = list(b.legal_moves)
    kids, kterm = [], []
    for m in moves:
        c = b.copy(); c.push(m)
        kids.append(c); kterm.append(_terminal(c, mover))
    live = [i for i, t in enumerate(kterm) if t is None]
    root = est.evaluate([b])[0]
    q0 = dict(zip(root[0], root[1]))
    ev_k = dict(zip(live, est.evaluate([kids[i] for i in live])))
    grand, gterm = {}, {}
    for i in live:
        gs, ts = [], []
        for r in kids[i].legal_moves:
            g = kids[i].copy(); g.push(r)
            t = _terminal(g, mover)
            (ts if t is not None else gs).append(t if t is not None else g)
        grand[i], gterm[i] = gs, ts
    flat = [g for i in live for g in grand[i]]
    ev_g = iter(est.evaluate(flat))
    ev_gi = {i: [next(ev_g) for _ in grand[i]] for i in live}
    wk = wg = w3 = None
    g3, g3term = None, None
    if est.wm is not None and live:
        # three plies (our move, reply, our move): the great-grandchildren, without move stacks
        g3, g3term, total = {}, {}, 0
        for i in live:
            g3[i], g3term[i] = [], []
            for g in grand[i]:
                gb = g.copy(stack=False)
                xs, ts = [], []
                for s3 in gb.legal_moves:
                    x = gb.copy(stack=False); x.push(s3)
                    t = _quick_terminal(x, mover)
                    (ts if t is not None else xs).append(t if t is not None else x)
                g3[i].append(xs); g3term[i].append(ts)
                total += len(xs)
        if total > w3_cap:
            g3 = None
        res = est.wm_tree(b, [kids[i] for i in live], [grand[i] for i in live],
                          None if g3 is None else [g3[i] for i in live])
        wk, wg = dict(zip(live, res[0])), dict(zip(live, res[1]))
        est.last_drift = {moves[i].uci(): float(d) for i, d in zip(live, est.kid_drift)}
        w3 = dict(zip(live, res[2])) if g3 is not None else None
    R = {k: {} for k in EST}
    for j, m in enumerate(moves):
        u = m.uci()
        R["Q0"][u] = float(q0[m])
        if kterm[j] is not None:
            for k in EST[1:]:
                if k != "W3" or w3 is not None:
                    R[k][u] = kterm[j]
            continue
        _, qk, vk = ev_k[j]
        R["E1"][u] = 1.0 - float(qk.max())
        R["E1v"][u] = 1.0 - float(vk)
        vals = [float(x[1].max()) for x in ev_gi[j]] + gterm[j]
        R["E2"][u] = min(vals) if vals else R["E1"][u]
        if wk is not None:
            qw, vw = wk[j]
            R["W1"][u] = 1.0 - float(qw.max())
            R["W1v"][u] = 1.0 - float(vw)
            vals = [float(x[0].max()) for x in wg[j]] + gterm[j]
            R["W2"][u] = min(vals) if vals else R["W1"][u]
        if w3 is not None:
            vals = []
            for gi in range(len(grand[j])):
                ours = [1.0 - float(o[0].max()) for o in w3[j][gi]] + g3term[j][gi]
                vals.append(max(ours) if ours else float(wg[j][gi][0].max()))
            vals += gterm[j]
            R["W3"][u] = min(vals) if vals else R["W2"][u]
    return {k: v for k, v in R.items() if v}


def _wp(score, pov):
    s = score.pov(pov)
    if s.is_mate():
        return 1.0 if s.mate() > 0 else 0.0
    return 1.0 / (1.0 + 10 ** (-s.score() / 400.0))


def _grade(args):
    """Stockfish: win probability lost by each candidate move vs Stockfish's best."""
    sfpath, nodes, p, cands = args
    import chess.engine
    sf = chess.engine.SimpleEngine.popen_uci(sfpath)
    sf.configure({"Threads": 1, "Hash": 256})
    lim = chess.engine.Limit(nodes=nodes)
    b = _board(p)
    best = sf.analyse(b, lim)
    wb = _wp(best["score"], b.turn)
    loss = {}
    for u in cands:
        bb = b.copy(); bb.push_uci(u)
        t = _terminal(bb, b.turn)
        wp = t if t is not None else _wp(sf.analyse(bb, lim)["score"], b.turn)
        loss[u] = max(0.0, wb - wp)
    sf.quit()
    return wb, (best["pv"][0].uci() if best.get("pv") else None), loss


def run(a):
    est = Est(a.ckpt, a.wm, a.device)
    pos = json.load(open(a.pos))
    if a.n:
        pos = pos[:a.n]
    rows = []
    t0 = time.time()
    for k, p in enumerate(pos):
        b = _board(p)
        t1 = time.time()
        est.last_drift = None
        R = shell(est, b)
        picks = {e: max(v, key=v.get) for e, v in R.items()}
        rows.append({**{x: p[x] for x in ("fen", "game_move", "kind", "eval_before", "eval_after", "engine", "game")},
                     "est": R, "picks": picks, "s": time.time() - t1, "drift": est.last_drift})
        if k % 10 == 0:
            print(f"{k}/{len(pos)} {p['kind']}: game {p['game_move']} picks {picks} ({time.time() - t1:.1f}s)", flush=True)
    print(f"estimates done in {time.time() - t0:.0f}s; grading with Stockfish", flush=True)
    # every legal move is graded, so any veto / selection rule can be scored offline later
    jobs = [(a.sf, a.sf_nodes, p, sorted(r["est"]["Q0"])) for p, r in zip(pos, rows)]
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for r, (wb, best, loss) in zip(rows, ex.map(_grade, jobs)):
            r.update(sf_wp_best=wb, sf_best=best, loss=loss)
    out = {"ckpt": a.ckpt, "wm": a.wm, "sf_nodes": a.sf_nodes, "positions": len(rows), "summary": {}}
    for kind in ("surprise", "control"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        S = {"n": len(rs), "game_loss": float(np.mean([r["loss"][r["game_move"]] for r in rs])),
             "game_big": int(sum(r["loss"][r["game_move"]] > 0.1 for r in rs))}
        for e in EST:
            have = [r for r in rs if e in r["est"]]
            if not have:
                continue
            pl = [r["loss"][r["picks"][e]] for r in have]
            S[e] = {"pick_loss": float(np.mean(pl)), "pick_big": int(sum(x > 0.1 for x in pl)),
                    "pick_is_game": float(np.mean([r["picks"][e] == r["game_move"] for r in have]))}
            for d in DELTAS:
                fl, nv = [], 0
                for r in have:
                    v = r["est"][e]
                    veto = v[r["game_move"]] < v[r["picks"][e]] - d
                    nv += veto
                    fl.append(r["loss"][r["picks"][e] if veto else r["game_move"]])
                S[e][f"veto{d}"] = {"loss": float(np.mean(fl)), "vetoes": int(nv)}
        out["summary"][kind] = S
    out["rows"] = rows
    print(json.dumps(out["summary"], indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("positions", "run"))
    ap.add_argument("--pgn", nargs="+")
    ap.add_argument("--engines", default="")
    ap.add_argument("--drop", type=float, default=1.0)
    ap.add_argument("--ctrl", type=int, default=3, help="control positions per surprise position")
    ap.add_argument("--min-eval", type=float, default=-1.5, help="skip positions already this bad (pawns)")
    ap.add_argument("--ckpt"); ap.add_argument("--wm", default="")
    ap.add_argument("--pos"); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--sf", default="/mnt/bin/stockfish")
    ap.add_argument("--sf-nodes", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    positions(a) if a.mode == "positions" else run(a)


if __name__ == "__main__":
    main()

"""Leaf-value census: can cheap steps below a leaf make its value more accurate? Scored against
truth, not against the evaluator: BT4's 800-node search on positions of our engine's own games
(T1 pack labels; validation games only, the split of data/t1_lines.py, so a world model trained on
t1 lines is not scored on its own training games).

Per root (the leaf a search would value), the side to move's expected score from:
  Ev, EQ      the evaluator's value head / the max of its Q head (what PUCT-RS uses)
  E1, E1q     one full-width ply on the evaluator: max over moves of 1 - Ev(child) (/ 1 - EQ(child))
  W0q         the world model's max Q at its prime of the root
  W1, W1q     one full-width ply on the world model: one O(1) step per child from the root's prime
  QE*, QW*    (learned quiescence) a capture / promotion tree below the root (plus checks at
              the first ply, and every evasion of a check), MVV-LVA order, --width moves per node,
              --nodes per root, --depth plies; stand-pat negamax with the evaluator at every node
              (QE: the upper bound, each node there is an evaluator call) or the world model
              stepped down the same tree (QW: what the cheap step keeps), per depth limit, with
              the value head (v) or the max Q (q) as the stand-pat
  RE*, RW*    (AlphaGo's lambda mix) a greedy line of --plies moves from the root by the
              evaluator's policy (RE) or the world model's (RW); (1 - lambda) Ev + lambda V(ply n)
and per root move BT4 visited (first-play values; truth = its search Q for that move):
  Q0 (evaluator Q head at the root), E1 / E1q, W0 (world model Q at its prime), W1 / W1q.
Reported on all roots and on 'forcing' roots (BT4's best move a capture, promotion or check):
mae, bias, the share of |error| > .2, and each estimator's paired MAE difference against Ev
(95% normal CI). Trees, lines and per-move rows are saved (_rows.npz) for offline rules.

    python wm_leaf.py --ckpt EVAL.pt --wm WM.pt --pack /mnt/t1/t1a --roots 2000 --out leaf.json
"""
import argparse, hashlib, json, os, sys, time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from wm_shell import Est  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402
from validate_grouped import fen_of  # noqa: E402
from t1_lines import uci_of  # noqa: E402

PV = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
LAMBDAS = (0.25, 0.5, 1.0)


def roots_from_pack(prefix, n, scan, val_every=20, seed=0):
    """n validation-game positions from the first `scan` of a T1 pack, with BT4's labels."""
    B = np.asarray(np.load(prefix + ".boards.npy", mmap_mode="r")[:scan])
    m = len(B)
    lc = np.asarray(np.load(prefix + ".lc0.npy", mmap_mode="r")[:m])
    off = np.asarray(np.load(prefix + ".offsets.npy", mmap_mode="r")[:m + 1]).astype(np.int64)
    played = lc["played_code"].astype(np.int64)
    games, s = [], 0                              # data/t1_lines.games on the prefix
    for i in range(m - 1):
        b = chess.Board(fen_of(bytes(B[i])))
        ok = False
        try:
            b.push_uci(uci_of(int(played[i])))
            ok = board_key(b.fen()) == bytes(B[i + 1])
        except ValueError:
            pass
        if not ok:
            games.append((s, i + 1)); s = i + 1
    games.append((s, m))
    val = [i for s, e in games if int(hashlib.md5(bytes(B[s])).hexdigest(), 16) % val_every == 0
           for i in range(s, e)]
    rng = np.random.default_rng(seed)
    cand = rng.permutation(np.array(val, np.int64))
    mv = np.load(prefix + ".moves.npy", mmap_mode="r")
    qa = np.load(prefix + ".qall.npy", mmap_mode="r")
    qm = np.load(prefix + ".qmask.npy", mmap_mode="r")
    out = []
    for i in cand:
        if len(out) >= n:
            break
        b = chess.Board(fen_of(bytes(B[i])))
        legal = list(b.legal_moves)
        if len(legal) < 2 or b.is_game_over() or not np.isfinite(lc["root_q"][i]):
            continue
        sl = slice(off[i], off[i + 1])
        tq = {}
        for c, q, k in zip(mv[sl], qa[sl], qm[sl]):
            if k:
                try:
                    tq[b.parse_uci(uci_of(int(c))).uci()] = float(q) / 65535.0
                except ValueError:
                    pass
        if not tq:
            continue
        try:
            best = b.parse_uci(uci_of(int(lc["best_code"][i])))
        except ValueError:
            best = None
        forcing = best in legal and (b.is_capture(best) or best.promotion is not None or b.gives_check(best))
        out.append({"idx": int(i), "board": b, "T": (1.0 + float(lc["root_q"][i])) / 2.0,
                    "tq": tq, "forcing": bool(forcing)})
    print(f"roots: {len(out)} from {len(val)} validation positions of {len(games)} games "
          f"(first {m} positions)", flush=True)
    return out


def _term(b):
    """Value for the side to move if b is over (no repetition claims: keys carry no history)."""
    if b.is_checkmate():
        return 0.0
    if b.is_stalemate() or b.is_insufficient_material():
        return 0.5
    return None


def _forcing(b, first, width):
    """Quiescence moves at b, MVV-LVA first: every evasion in check (all = True when none was cut),
    else captures and promotions, plus checks at the first ply."""
    legal = list(b.legal_moves)
    if b.is_check():
        ms = legal
    else:
        ms = [m for m in legal if b.is_capture(m) or m.promotion is not None or (first and b.gives_check(m))]

    def key(m):
        v = PV[chess.PAWN] if b.is_en_passant(m) else (PV[b.piece_type_at(m.to_square)] if b.piece_type_at(m.to_square) else 0)
        return -(10 * v + (PV[m.promotion] if m.promotion else 0) - PV[b.piece_type_at(m.from_square)] / 10)
    ms.sort(key=key)
    return ms[:width], len(ms) <= width


def qtree(root, depth, width, cap):
    """BFS quiescence tree below root -> lists (boards, parent, depth, term, check, full); node 0
    is the root, parents always come before their children."""
    boards, parent, dep, term, chk, full = [root], [-1], [0], [None], [root.is_check()], [False]
    i = 0
    while i < len(boards) and len(boards) < cap:
        b, d = boards[i], dep[i]
        if d < depth and term[i] is None:
            ms, f = _forcing(b, d == 0, width)
            full[i] = f
            for m in ms:
                if len(boards) >= cap:
                    full[i] = False
                    break
                c = b.copy(stack=False); c.push(m)
                boards.append(c); parent.append(i); dep.append(d + 1); term.append(_term(c)); chk.append(c.is_check())
                full.append(False)
        i += 1
    return boards, parent, dep, term, chk, full


def negamax(parent, dep, term, chk, full, sp, limit):
    """Stand-pat negamax of one tree truncated at depth `limit` -> the root's value."""
    n = len(parent)
    kids = np.zeros(n, np.int64)
    for j in range(1, n):
        if dep[j] <= limit:
            kids[parent[j]] += 1
    val = np.empty(n)
    for j in range(n):
        t = term[j]
        must = chk[j] and full[j] and dep[j] < limit and kids[j] > 0
        val[j] = t if np.isfinite(t) else (-np.inf if must else sp[j])
    for j in range(n - 1, 0, -1):
        if dep[j] <= limit:
            p = parent[j]
            val[p] = max(val[p], 1.0 - val[j])
    return float(val[0])


def ev_batch(est, boards):
    """Evaluator over boards -> per board (dict uci -> (prior logit, Q), value, max Q)."""
    from uci_gm import evaluate
    out = []
    if not boards:
        return out
    for s in range(0, len(boards), 512):
        for ms, pol, q, v in evaluate(est.model, boards[s:s + 512], est.dev):
            q = q.numpy().astype(np.float64); pol = pol.numpy().astype(np.float64)
            out.append(({m.uci(): (float(p), float(x)) for m, p, x in zip(ms, pol, q)}, float(v),
                        float(q.max()) if len(q) else float("nan")))
    return out


def wm_read(est, heads, glob, legal):
    """World-model heads -> per row (dict uci -> (policy logit, Q), value, max Q)."""
    torch = est.torch
    from loader import move_index
    from model import value_from_bins
    cnt = [len(l) for l in legal]
    rows = torch.from_numpy(np.repeat(np.arange(len(legal)), cnt)).to(est.dev)
    codes = torch.tensor([move_code(m.uci()) for l in legal for m in l], dtype=torch.long, device=est.dev)
    if len(codes):
        mi = move_index(codes, glob[:, 14].bool()[rows])
        p = heads[0][rows, mi].float().cpu().numpy(); q = torch.sigmoid(heads[1][rows, mi].float()).cpu().numpy()
    else:
        p = q = np.zeros(0)
    v = value_from_bins(heads[2]).float().cpu().numpy()
    out, o = [], 0
    for i, l in enumerate(legal):
        k = len(l)
        out.append(({m.uci(): (float(a), float(b)) for m, a, b in zip(l, p[o:o + k], q[o:o + k])}, float(v[i]),
                    float(q[o:o + k].max()) if k else float("nan")))
        o += k
    return out


class WMLevels:
    """World-model states for a growing set of nodes, stepped one level at a time."""

    def __init__(self, est, boards):
        torch = self.torch = est.torch
        self.est = est
        self.ac = torch.autocast(est.dev.type, dtype=torch.bfloat16, enabled=est.dev.type == "cuda")
        with torch.no_grad(), self.ac:
            pr, gr, ep, er, lr = est._enc(boards)
            _, _, _, h, _ = est.model(pr, gr, ep, return_hidden=True)
            heads, self.state = est.wm.prime(h, pr, gr, er)
            self.out = wm_read(est, heads, gr, lr)
        self.pieces = pr

    def child(self, parent_idx, boards, ply, chunk=1024):
        """Step rows parent_idx of the current level into boards -> a new WMLevels-like level."""
        torch, est = self.torch, self.est
        from world_model import select_state
        outs, states, pieces = [], [], []
        with torch.no_grad(), self.ac:
            for s in range(0, len(boards), chunk):
                idx = torch.tensor(parent_idx[s:s + chunk], dtype=torch.long, device=est.dev)
                pk, gk, _, ek, lk = est._enc(boards[s:s + chunk])
                heads, st = est.wm.step(select_state(self.state, idx), pk, gk, ek, self.pieces[idx],
                                        torch.full((len(idx),), ply, dtype=torch.long, device=est.dev))
                outs += wm_read(est, heads, gk, lk); states.append(st); pieces.append(pk)
        nxt = object.__new__(WMLevels)
        nxt.torch, nxt.est, nxt.ac = torch, est, self.ac
        nxt.state = [tuple(torch.cat([st[l][k] for st in states]) for k in range(len(states[0][l])))
                     for l in range(len(states[0]))] if states else None
        nxt.pieces = torch.cat(pieces) if pieces else None
        nxt.out = outs
        return nxt


def run_chunk(est, R, a):
    """All readouts for a chunk of roots -> list of per-root dicts."""
    boards = [r["board"] for r in R]
    nr = len(R)
    ev0 = ev_batch(est, boards)
    w0 = WMLevels(est, boards)
    res = [{"Ev": ev0[i][1], "EQ": ev0[i][2], "W0q": w0.out[i][2], "moves": {}} for i in range(nr)]
    # one full-width ply: evaluator on the true children, world model one step each
    kids, owner, kmv = [], [], []
    for i, b in enumerate(boards):
        for m in b.legal_moves:
            c = b.copy(stack=False); c.push(m)
            kids.append(c); owner.append(i); kmv.append(m.uci())
    live = [j for j, c in enumerate(kids) if _term(c) is None]
    evk = dict(zip(live, ev_batch(est, [kids[j] for j in live])))
    w1 = w0.child([owner[j] for j in live], [kids[j] for j in live], 1)
    wk = dict(zip(live, w1.out))
    for j, c in enumerate(kids):
        i, u = owner[j], kmv[j]
        t = _term(c)
        e1 = 1.0 - (t if t is not None else evk[j][1])
        e1q = 1.0 - (t if t is not None else evk[j][2])
        x1 = 1.0 - (t if t is not None else wk[j][1])
        x1q = 1.0 - (t if t is not None else wk[j][2])
        res[i]["moves"][u] = {"Q0": ev0[i][0][u][1], "W0": w0.out[i][0][u][1], "E1": e1, "E1q": e1q,
                              "W1": x1, "W1q": x1q}
    for i in range(nr):
        M = res[i]["moves"]
        for k in ("E1", "E1q", "W1", "W1q"):
            res[i][k] = max(v[k] for v in M.values())
    # quiescence trees: evaluator at every node, world model stepped down the same tree
    T = [qtree(b, a.depth, a.width, a.nodes) for b in boards]
    flat = [(i, j) for i, t in enumerate(T) for j in range(1, len(t[0]))]
    nonterm = [(i, j) for i, j in flat if T[i][3][j] is None]
    evq = dict(zip(nonterm, ev_batch(est, [T[i][0][j] for i, j in nonterm])))
    wq = {}
    lvl, rowof = w0, {(i, 0): i for i in range(nr)}
    for d in range(1, a.depth + 1):
        nodes = [(i, j) for i, j in nonterm if T[i][2][j] == d and (i, T[i][1][j]) in rowof]
        if not nodes:
            break
        lvl = lvl.child([rowof[(i, T[i][1][j])] for i, j in nodes], [T[i][0][j] for i, j in nodes], d)
        rowof = {n: r for r, n in enumerate(nodes)}
        wq.update(zip(nodes, lvl.out))
    for i, (bs, par, dep, term, chk, full) in enumerate(T):
        n = len(bs)
        Ev = np.array([ev0[i][1]] + [evq[(i, j)][1] if (i, j) in evq else np.nan for j in range(1, n)])
        EQ = np.array([ev0[i][2]] + [evq[(i, j)][2] if (i, j) in evq else np.nan for j in range(1, n)])
        Wv = np.array([ev0[i][1]] + [wq[(i, j)][1] if (i, j) in wq else np.nan for j in range(1, n)])
        WQ = np.array([ev0[i][2]] + [wq[(i, j)][2] if (i, j) in wq else np.nan for j in range(1, n)])
        tv = np.array([np.nan if t is None else t for t in term])
        res[i]["tree"] = {"parent": np.array(par, np.int32), "depth": np.array(dep, np.int8), "term": tv,
                          "check": np.array(chk, bool), "full": np.array(full, bool),
                          "Ev": Ev, "EQ": EQ, "Wv": Wv, "WQ": WQ}
        for lim in range(1, a.depth + 1):
            for nm, sp in (("QEv", Ev), ("QEq", EQ), ("QWv", Wv), ("QWq", WQ)):
                res[i][f"{nm}{lim}"] = negamax(par, dep, tv, chk, full, sp, lim)
        res[i]["qnodes"] = n
    # greedy lines: evaluator policy (RE) and world-model policy (RW), value at each ply (mover's view)
    for kind in ("RE", "RW"):
        cur = [b.copy(stack=False) for b in boards]
        info = [ev0[i] for i in range(nr)] if kind == "RE" else list(w0.out)
        lvl = w0
        rows = list(range(nr))
        vals = np.full((nr, a.plies), np.nan)
        done = [None] * nr
        for p in range(1, a.plies + 1):
            step_i, step_b, step_par = [], [], []
            for i in range(nr):
                if done[i] is not None:
                    vals[i, p - 1] = done[i]; continue
                pol = info[i][0]
                u = max(pol, key=lambda k: pol[k][0])
                cur[i].push(chess.Move.from_uci(u))
                t = _term(cur[i])
                if t is not None:
                    done[i] = t if p % 2 == 0 else 1.0 - t      # the root mover's view
                    vals[i, p - 1] = done[i]
                    continue
                step_i.append(i); step_b.append(cur[i]); step_par.append(rows[i])
            if not step_i:
                continue
            if kind == "RE":
                o = ev_batch(est, step_b)
            else:
                lvl = lvl.child(step_par, step_b, p)
                o = lvl.out
            for r, (i, x) in enumerate(zip(step_i, o)):
                info[i] = x; rows[i] = r
                vals[i, p - 1] = x[1] if p % 2 == 0 else 1.0 - x[1]
        for i in range(nr):
            res[i][kind] = vals[i]
    return res


def root_stats(R, res, names, mask):
    T = np.array([r["T"] for r in R])[mask]
    base = np.array([x["Ev"] for x in res])[mask]
    out = {"n": int(mask.sum())}
    eb = np.abs(base - T)
    for k in names:
        x = np.array([x[k] for x in res], np.float64)[mask]
        ok = np.isfinite(x)
        e = x[ok] - T[ok]
        d = np.abs(e) - eb[ok]
        out[k] = {"mae": float(np.abs(e).mean()), "bias": float(e.mean()), "tail20": float((np.abs(e) > 0.2).mean()),
                  "d_mae_vs_Ev": float(d.mean()), "d_ci95": float(1.96 * d.std() / max(np.sqrt(len(d)), 1))}
    return out


def move_stats(R, res, names, mask):
    out = {}
    for k in names:
        err, top, regret = [], [], []
        for r, x, m in zip(R, res, mask):
            if not m:
                continue
            us = [u for u in r["tq"] if u in x["moves"]]
            if len(us) < 2:
                continue
            t = np.array([r["tq"][u] for u in us]); e = np.array([x["moves"][u][k] for u in us])
            err.append(e - t)
            top.append(int(np.argmax(e) == np.argmax(t)))
            regret.append(float(t.max() - t[np.argmax(e)]))
        allv = np.concatenate(err)
        within = np.mean([v.var() for v in err])
        out[k] = {"roots": len(err), "moves": int(len(allv)), "mae": float(np.abs(allv).mean()),
                  "bias": float(allv.mean()), "rho": float(1 - within / max(allv.var(), 1e-12)),
                  "top1": float(np.mean(top)), "regret": float(np.mean(regret))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--pack", required=True, help="prefix of a pack written by data/t1_pack.py")
    ap.add_argument("--roots", type=int, default=2000)
    ap.add_argument("--scan", type=int, default=300000, help="positions of the pack scanned for games")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--width", type=int, default=6)
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--plies", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    est = Est(a.ckpt, a.wm, a.device)
    R = roots_from_pack(a.pack, a.roots, a.scan)
    res = []
    for s in range(0, len(R), a.chunk):
        res += run_chunk(est, R[s:s + a.chunk], a)
        if (s // a.chunk) % 10 == 0:
            print(f"roots {len(res)}/{len(R)}  {time.time() - t0:.0f}s", flush=True)
    for x in res:                                  # lambda mixes of the greedy lines
        for kind in ("RE", "RW"):
            for p in (1, 2, 4, 8):
                if p <= a.plies:
                    v = x[kind][p - 1]
                    for lam in LAMBDAS:
                        x[f"{kind}{p}_l{lam}"] = (1 - lam) * x["Ev"] + lam * v if np.isfinite(v) else x["Ev"]
    names = ["Ev", "EQ", "E1", "E1q", "W0q", "W1", "W1q"]
    names += [f"{nm}{l}" for l in range(1, a.depth + 1) for nm in ("QEv", "QEq", "QWv", "QWq")]
    names += sorted(k for k in res[0] if k.startswith(("RE", "RW")) and "_l" in k)
    forcing = np.array([r["forcing"] for r in R])
    S = {"all": root_stats(R, res, names, np.ones(len(R), bool)),
         "forcing": root_stats(R, res, names, forcing),
         "quiet": root_stats(R, res, names, ~forcing),
         "moves_all": move_stats(R, res, ("Q0", "E1", "E1q", "W0", "W1", "W1q"), np.ones(len(R), bool)),
         "moves_forcing": move_stats(R, res, ("Q0", "E1", "E1q", "W0", "W1", "W1q"), forcing),
         "qnodes_mean": float(np.mean([x["qnodes"] for x in res]))}
    out = {"ckpt": a.ckpt, "wm": a.wm, "pack": a.pack, "roots": len(R), "args": vars(a),
           "secs": round(time.time() - t0, 1), "stats": S}
    json.dump(out, open(a.out, "w"), indent=1)
    # rows: everything needed to score other rules offline
    tr = [x["tree"] for x in res]
    np.savez_compressed(a.out.replace(".json", "_rows.npz"),
                        idx=np.array([r["idx"] for r in R]), T=np.array([r["T"] for r in R]), forcing=forcing,
                        root=json.dumps([{k: v for k, v in x.items() if k not in ("tree", "RE", "RW")} for x in res]),
                        tq=json.dumps([r["tq"] for r in R]), fen=np.array([r["board"].fen() for r in R]),
                        RE=np.stack([x["RE"] for x in res]), RW=np.stack([x["RW"] for x in res]),
                        t_len=np.array([len(t["parent"]) for t in tr]),
                        **{f"t_{k}": np.concatenate([t[k] for t in tr]) for k in tr[0]})
    for grp in ("all", "forcing"):
        print(f"== {grp} (n={S[grp]['n']})", flush=True)
        for k in names:
            v = S[grp][k]
            print(f"  {k:12s} mae {v['mae']:.4f} bias {v['bias']:+.4f} tail {v['tail20']:.3f} "
                  f"dMAE {v['d_mae_vs_Ev']:+.4f} +- {v['d_ci95']:.4f}", flush=True)
    for grp in ("moves_all", "moves_forcing"):
        print(grp, json.dumps(S[grp]), flush=True)
    print(f"done {time.time() - t0:.0f}s, mean qsearch nodes {S['qnodes_mean']:.1f}", flush=True)


if __name__ == "__main__":
    main()

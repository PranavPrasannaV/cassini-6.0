"""Diagnostics for MARS-T (MarsTreeRS, MARS over the world model). Modes:

  census     MARS-T trees at a game-like time per move: where the nodes sit (depth, world-
             model steps from their anchor, how much of the tree lies past the 16 plies the world
             model was trained on) and how wrong the world model's values are in the tree, by
             steps from the anchor, against the evaluator it imitates (2 * max Q - 1 for the side
             to move in both). Run once per (evaluator, world model) pair to compare pairs.
  chain      how much of an ancestor's world-model error reappears in its descendants (see chain()).
  positions  surprise positions from match PGNs: every move of --engine after which its own eval
             fell >= --drop by its next move (from |eval| < 3); the board keeps the game's move
             list (repetition rules).
  surprise   one engine configuration (v2_bench.py syntax, or 'puct') on those positions at
             --secs per move -> its moves.
  grade      Stockfish grades every move the configurations chose (and the game move): win
             probability lost against Stockfish's best, from the side to move.

    python wm_diag.py census --ckpt T.pt --wm W.pt --val /mnt/data/val --n 100 --secs 2.5 --out c.json
    python wm_diag.py positions --pgn a.pgn b.pgn --out pos.json
    python wm_diag.py surprise --ckpt T.pt --wm W.pt --pos pos.json --config v1 --secs 2.5 --out s_v1.json
    python wm_diag.py grade --pos pos.json --runs s_*.json --sf /mnt/bin/stockfish --sf-secs 3 --out g.json
"""
import argparse, glob, io, json, math, os, sys, time

import chess
import chess.pgn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))

BUCKETS = ((1, 1), (2, 3), (4, 7), (8, 12), (13, 16), (17, 24), (25, 999))


def _bucket(p):
    for lo, hi in BUCKETS:
        if lo <= p <= hi:
            return f"{lo}-{hi}" if hi < 999 else f"{lo}+"
    return None


def _err_stats(dv, vw, ve):
    dv, vw, ve = map(np.asarray, (dv, vw, ve))
    if not len(dv):
        return {"n": 0}
    flip = (np.abs(vw) > 0.1) & (np.abs(ve) > 0.1) & (np.sign(vw) != np.sign(ve))
    return {"n": int(len(dv)), "mae": float(np.abs(dv).mean()), "bias": float(dv.mean()),
            "big": float((np.abs(dv) > 0.2).mean()), "flip": float(flip.mean())}


def _links(tree):
    """gmcore Tree.links() -> numpy arrays (its terminal flags arrive as bytes)."""
    par, code, expd, term = tree.links()
    return (np.asarray(par, np.int64), np.asarray(code, np.int64), np.asarray(expd, bool),
            np.frombuffer(bytes(term), np.uint8))


def census(a):
    import torch
    from uci_gm import load, evaluate
    from mars_wm import load_wm
    from mars_tree import MarsTreeRS
    from search_diag import positions
    from validate_grouped import fen_of
    dev = torch.device(a.device)
    teacher = load(a.ckpt, dev)
    eng = MarsTreeRS(teacher, load_wm(a.wm, dev), dev, syzygy=None, pool=a.pool)
    eng.warmup()
    rng = np.random.default_rng(0)
    plyhist = np.zeros(1000); dephist = np.zeros(1000)
    per = {"nodes": [], "anchors": [], "evals": [], "wm_steps": [], "maxdepth": [], "maxply": [],
           "s": [], "share_ply_gt16": [], "share_ply_gt8": [], "hot_wm_share": []}
    S = {b: {"dv": [], "vw": [], "ve": []} for b in [_bucket(lo) for lo, _ in BUCKETS]}
    H = {"dv": [], "vw": [], "ve": [], "ply": []}
    for k, (b, _, _) in enumerate(positions(a.val, a.n)):
        t0 = time.time()
        mv, info = eng.search(b.copy(), sims=10 ** 7, deadline=t0 + a.secs)
        dt = time.time() - t0
        t = getattr(eng, "last_tree", None)
        if t is None or info.get("single") or info.get("mate1") or info.get("tablebase"):
            continue
        d, p, an, vis, val = (np.array(x) for x in t.node_table())
        par, code, expd, term = _links(t)
        wmn = expd & ~an & (term == 0) & (par != 0xFFFFFFFF)
        per["nodes"].append(len(d)); per["anchors"].append(int(an.sum())); per["evals"].append(info["evals"])
        per["wm_steps"].append(info["wm_steps"]); per["maxdepth"].append(int(d.max())); per["s"].append(dt)
        per["maxply"].append(int(p[wmn].max()) if wmn.any() else 0)
        per["share_ply_gt16"].append(float((p[wmn] > 16).mean()) if wmn.any() else 0.0)
        per["share_ply_gt8"].append(float((p[wmn] > 8).mean()) if wmn.any() else 0.0)
        root = float(vis[0])
        hot = expd & (term == 0) & (vis >= 0.01 * root) & (par != 0xFFFFFFFF)
        per["hot_wm_share"].append(float((hot & ~an).sum() / max(1, hot.sum())))
        np.add.at(plyhist, np.minimum(p[wmn], 999), 1)
        np.add.at(dephist, np.minimum(d[expd], 999), 1)
        # fidelity: up to a.per world-model nodes per ply bucket, uniformly, plus the 32 most visited
        ids = np.nonzero(wmn)[0]
        pick = []
        for lo, hi in BUCKETS:
            cand = ids[(p[ids] >= lo) & (p[ids] <= hi)]
            if len(cand):
                pick += list(rng.choice(cand, size=min(a.per, len(cand)), replace=False))
        heavy = ids[np.argsort(-vis[ids])[:32]]
        allp = np.unique(np.r_[np.array(pick, np.int64), heavy.astype(np.int64)])
        if not len(allp):
            continue
        keys = np.frombuffer(t.node_keys(allp.tolist()), np.uint8).reshape(-1, 35)
        boards = [chess.Board(fen_of(bytes(kk))) for kk in keys]
        out = evaluate(teacher, boards, dev)
        ve = np.array([2.0 * float(q.max()) - 1.0 for _, _, q, _ in out])
        vw = val[allp].astype(np.float64)
        pos_of = {int(i): j for j, i in enumerate(allp)}
        for i in pick:
            j = pos_of[int(i)]
            bk = _bucket(int(p[i]))
            S[bk]["dv"].append(vw[j] - ve[j]); S[bk]["vw"].append(vw[j]); S[bk]["ve"].append(ve[j])
        for i in heavy:
            j = pos_of[int(i)]
            H["dv"].append(vw[j] - ve[j]); H["vw"].append(vw[j]); H["ve"].append(ve[j]); H["ply"].append(int(p[i]))
        if k % 10 == 0:
            print(f"{k}: {len(d)} nodes, max depth {d.max()}, max ply {per['maxply'][-1]}, "
                  f"ply>16 {per['share_ply_gt16'][-1]:.3f}, {dt:.2f}s", flush=True)
    hp = np.array(H["ply"])
    R = {"ckpt": a.ckpt, "wm": a.wm, "secs": a.secs, "positions": len(per["nodes"]),
         **{k + "_mean": float(np.mean(v)) for k, v in per.items() if v},
         "maxply_p90": float(np.percentile(per["maxply"], 90)) if per["maxply"] else 0,
         "ply_hist": plyhist[:65].astype(int).tolist(), "depth_hist": dephist[:65].astype(int).tolist(),
         "fidelity_by_ply": {k: _err_stats(**v) for k, v in S.items()},
         "fidelity_heavy": _err_stats(H["dv"], H["vw"], H["ve"]),
         "fidelity_heavy_by_ply": {_bucket(lo): _err_stats(np.array(H["dv"])[(hp >= lo) & (hp <= hi)],
                                                           np.array(H["vw"])[(hp >= lo) & (hp <= hi)],
                                                           np.array(H["ve"])[(hp >= lo) & (hp <= hi)])
                                   for lo, hi in BUCKETS}}
    print(json.dumps({k: v for k, v in R.items() if not k.endswith("_hist")}, indent=1))
    json.dump(R, open(a.out, "w"), indent=1)


def _cfg(config):
    """v2_bench configuration tokens (e.g. 'leaf=v,drift') -> MarsTreeRS keyword arguments, for chain mode."""
    from v2_bench import parse
    kw = parse(config or "v1")
    kw.pop("p2_secs", None)
    return kw


def _err_stats(e):
    """Signed errors -> count, MAE, bias, |error| quantiles and tail shares."""
    ae = np.abs(e)
    return {"n": int(len(e)), "mae": float(ae.mean()), "bias": float(e.mean()),
            **{f"q{q}": float(np.quantile(ae, q / 100)) for q in (50, 80, 90, 95, 99)},
            "share_gt_0.2": float((ae > 0.2).mean()), "share_gt_0.4": float((ae > 0.4).mean())}


def _pairs_stats(P):
    """(ancestor error, descendant error) pairs -> n, correlation, slope (with intercept), slope
    through 0, and the descendant MAE before / after subtracting slope0 x ancestor error."""
    P = np.asarray(P, np.float64)
    if len(P) < 20:
        return {"n": int(len(P))}
    ex, ey = P[:, 0], P[:, 1]
    vx = ex.var()
    b = float(np.cov(ex, ey, bias=True)[0, 1] / vx) if vx > 0 else 0.0
    b0 = float((ex * ey).sum() / max((ex * ex).sum(), 1e-12))
    return {"n": int(len(P)), "corr": float(np.corrcoef(ex, ey)[0, 1]), "slope": b, "slope0": b0,
            "mean_ex": float(ex.mean()), "mean_ey": float(ey.mean()),
            "mae_y": float(np.abs(ey).mean()), "mae_y_corrected": float(np.abs(ey - b0 * ex).mean())}


def chain(a):
    """Chain census. Re-anchoring corrects only a node's own value (1 of its N backups) and leaves
    its world-model subtree as it was. Whether one evaluator call could correct the whole subtree
    depends on how much of an ancestor's world-model error (WM value - evaluator value, side to
    move) reappears in its descendants on the same chain. Measured on MARS-T's own trees: per
    distance, the regression slope of descendant error on ancestor error; at the heaviest WM
    nodes, the subtree Q's error against the node's own error; and at WM nodes, how well the world
    model ranks moves (priors, Q estimates) against the evaluator, by plies from the anchor.
    Positions: --fens (one FEN per line, e.g. in-game positions) or the val set."""
    import torch
    from uci_gm import load, evaluate
    from mars_wm import load_wm
    from mars_tree import MarsTreeRS
    from validate_grouped import fen_of
    from chessbench_map import move_code
    dev = torch.device(a.device)
    teacher = load(a.ckpt, dev)
    eng = MarsTreeRS(teacher, load_wm(a.wm, dev), dev, syzygy=None, pool=a.pool, **_cfg(a.config))
    eng.warmup()
    if a.fens:
        boards = [chess.Board(x.strip()) for x in open(a.fens) if x.strip()][:a.n]
    else:
        from search_diag import positions
        boards = [b for b, _, _ in positions(a.val, a.n)]
    rng = np.random.default_rng(0)
    NONE = 0xFFFFFFFF
    P = []                  # (distance, e_ancestor, e_descendant, ply_ancestor, visits_ancestor)
    HV = []                 # heaviest WM nodes: (own error, subtree Q - evaluator, ply, visits)
    ND = []                 # every chain node: (ply, own error, drift-head output or nan, visits)
    RK = {}                 # ply bucket -> rows (prior top-1 agree, Q top-1 agree, KL, Q regret, rank)
    per = {"nodes": [], "wm_nodes": [], "chain_nodes": [], "s": []}
    mism = 0
    for k, b in enumerate(boards):
        eng.last_tree = None
        t0 = time.time()
        mv, info = eng.search(b.copy(), sims=10 ** 7, deadline=t0 + a.secs)
        t = getattr(eng, "last_tree", None)
        if t is None or info.get("single") or info.get("mate1") or info.get("tablebase"):
            continue
        d, p, an, vis, val = (np.array(x) for x in t.node_table())
        par, code, expd, term = _links(t)
        en, ew = (np.array(x, np.float64) for x in t.node_edge_sums())
        wmn = expd & ~an & (term == 0) & (par != NONE)
        ids = np.nonzero(wmn)[0]
        if len(ids) < 8:
            continue
        deep = ids[p[ids] >= 2]
        tg = rng.choice(deep, size=min(4 * a.per, len(deep)), replace=False) if len(deep) else np.zeros(0, np.int64)
        heavy = ids[np.argsort(-vis[ids])[:32]]
        nodes = set()
        for y in np.unique(np.r_[tg.astype(np.int64), heavy.astype(np.int64)]):
            x = int(y)
            while x != NONE and wmn[x]:          # the chain up to (not including) its anchor
                nodes.add(x)
                x = int(par[x])
        nl = np.array(sorted(nodes), np.int64)
        # frame / inference-path check: the root's expanded anchor children must carry the
        # evaluator's own values (up to bf16 graph-vs-eager differences)
        ac = np.nonzero(expd & an & (term == 0) & (d == 1))[0][:16]
        both = np.r_[nl, ac.astype(np.int64)]
        keys = np.frombuffer(t.node_keys(both.tolist()), np.uint8).reshape(-1, 35)
        bs = [chess.Board(fen_of(bytes(kk))) for kk in keys]
        out = []
        for i in range(0, len(bs), 256):
            out += evaluate(teacher, bs[i:i + 256], dev)
        ve = np.array([2.0 * float(q.max()) - 1.0 for _, _, q, _ in out])
        per.setdefault("anchor_check_mae", []).append(float(np.abs(val[ac] - ve[len(nl):]).mean()) if len(ac) else 0.0)
        out, ve = out[:len(nl)], ve[:len(nl)]
        j_of = {int(i): j for j, i in enumerate(nl)}
        e = {int(i): float(val[i]) - ve[j] for j, i in enumerate(nl)}
        for i in nl:
            i = int(i)
            ND.append((int(p[i]), e[i], float(eng.node_drift.get(i, float("nan"))), float(vis[i])))
        for y in nl:
            y = int(y)
            x, dist = int(par[y]), 1
            while x != NONE and wmn[x]:
                P.append((dist, e[x], e[y], int(p[x]), float(vis[x])))
                x, dist = int(par[x]), dist + 1
        for x in heavy:
            x = int(x)
            if en[x] >= 2:
                HV.append((e[x], -ew[x] / en[x] - ve[j_of[x]], int(p[x]), float(vis[x])))
        for j, i in enumerate(nl):
            i = int(i)
            cw, pw, qw, _, _ = t.node_edges(i)
            ms, pol, q, _ = out[j]
            ce = [move_code(m.uci()) for m in ms]
            pos = {c: kx for kx, c in enumerate(ce)}
            if len(cw) != len(ce) or len(cw) < 2 or any(c not in pos for c in cw):
                mism += len(cw) != len(ce) or any(c not in pos for c in cw)
                continue
            perm = [pos[c] for c in cw]
            pe = torch.softmax(pol.float(), 0).numpy()[perm].astype(np.float64)
            qe = 2.0 * q.numpy()[perm].astype(np.float64) - 1.0
            pw, qw = np.asarray(pw, np.float64), np.asarray(qw, np.float64)
            be = int(np.argmax(qe))
            row = (float(np.argmax(pw) == np.argmax(pe)), float(np.argmax(qw) == be),
                   float((pe * np.log(np.maximum(pe, 1e-9) / np.maximum(pw, 1e-9))).sum()),
                   float(qe[be] - qe[int(np.argmax(qw))]), float((qw > qw[be]).sum()))
            RK.setdefault(_bucket(int(p[i])), []).append(row)
        per["nodes"].append(len(d)); per["wm_nodes"].append(len(ids)); per["chain_nodes"].append(len(nl))
        per["s"].append(time.time() - t0)
        if k % 20 == 0:
            print(f"{k}: {len(d)} nodes, {len(ids)} WM, {len(nl)} chain nodes evaluated, pairs {len(P)}", flush=True)
    P = np.array(P, np.float64)
    R = {"ckpt": a.ckpt, "wm": a.wm, "secs": a.secs, "fens": a.fens, "positions": len(per["nodes"]),
         "code_mismatch": int(mism), **{k + "_mean": float(np.mean(v)) for k, v in per.items() if v}}
    dist = P[:, 0].astype(int) if len(P) else np.zeros(0, int)
    R["by_distance"] = {str(dd): _pairs_stats(P[dist == dd][:, 1:3]) for dd in range(1, 13)}
    R["by_distance"]["13+"] = _pairs_stats(P[dist >= 13][:, 1:3])
    # the correction a re-anchor of a node x would make: by x's own plies from its anchor and visits
    R["by_ancestor_ply"] = {}
    for lo, hi in BUCKETS:
        for dlo, dhi in ((1, 1), (2, 3), (4, 7), (8, 99)):
            m = (P[:, 3] >= lo) & (P[:, 3] <= hi) & (dist >= dlo) & (dist <= dhi) if len(P) else np.zeros(0, bool)
            R["by_ancestor_ply"][f"x{_bucket(lo)}_d{dlo}-{dhi}"] = _pairs_stats(P[m][:, 1:3])
    for vmin in (8, 32, 128):
        for dlo, dhi in ((1, 1), (2, 3), (4, 7), (8, 99)):
            m = (P[:, 4] >= vmin) & (dist >= dlo) & (dist <= dhi) if len(P) else np.zeros(0, bool)
            R.setdefault("by_ancestor_visits", {})[f"v{vmin}+_d{dlo}-{dhi}"] = _pairs_stats(P[m][:, 1:3])
    H = np.array(HV, np.float64)
    if len(H):
        R["heavy_subtree"] = {"n": int(len(H)), "mae_own": float(np.abs(H[:, 0]).mean()),
                              "mae_subtree_q": float(np.abs(H[:, 1]).mean()),
                              "bias_subtree_q": float(H[:, 1].mean()),
                              **{"own_vs_subtree_" + k: v for k, v in _pairs_stats(H[:, :2]).items()}}
    R["ranking_by_ply"] = {}
    for bk, rows in RK.items():
        r = np.array(rows)
        R["ranking_by_ply"][bk] = {"n": int(len(r)), "prior_top1_agree": float(r[:, 0].mean()),
                                   "q_top1_agree": float(r[:, 1].mean()), "kl_eval_wm": float(r[:, 2].mean()),
                                   "q_regret": float(r[:, 3].mean()), "rank_of_eval_best": float(r[:, 4].mean())}
    # the error distribution itself (a wide tail or uniform noise?) and whether the drift head
    # ranks nodes by their error (tail capture: the share of the 10% worst nodes among the 10% /
    # 20% highest drift outputs; 0.1 / 0.2 = chance)
    R["config"] = a.config
    N = np.array(ND, np.float64).reshape(-1, 4)
    R["node_error"] = {"all": _err_stats(N[:, 1])} if len(N) else {}
    for lo, hi in BUCKETS:
        m = (N[:, 0] >= lo) & (N[:, 0] <= hi) if len(N) else np.zeros(0, bool)
        if m.sum() >= 20:
            R["node_error"][_bucket(lo)] = _err_stats(N[m, 1])
    if len(N):
        ae = np.abs(N[:, 1])
        top = max(1, len(ae) // 10)
        R["node_error"]["all"]["abs_error_share_of_worst_10pct"] = float(np.sort(ae)[-top:].sum() / max(ae.sum(), 1e-9))
        ok = np.isfinite(N[:, 2])
        if ok.sum() >= 50:
            dd, aa, pl = N[ok, 2], ae[ok], N[ok, 0]
            rk = lambda x: np.argsort(np.argsort(x))
            top = max(1, int(0.1 * len(aa)))
            worst = set(np.argsort(-aa)[:top].tolist())
            dec = np.quantile(dd, np.linspace(0, 1, 11))
            R["drift"] = {"n": int(ok.sum()), "pearson": float(np.corrcoef(dd, aa)[0, 1]),
                          "spearman": float(np.corrcoef(rk(dd), rk(aa))[0, 1]),
                          "top10_capture_at_10": float(len(worst & set(np.argsort(-dd)[:top].tolist())) / top),
                          "top10_capture_at_20": float(len(worst & set(np.argsort(-dd)[:2 * top].tolist())) / top),
                          "mae_by_drift_decile": [float(aa[(dd >= dec[k]) & (dd <= dec[k + 1])].mean()) for k in range(10)],
                          "drift_mean_by_ply": {_bucket(lo): float(dd[(pl >= lo) & (pl <= hi)].mean())
                                                for lo, hi in BUCKETS if ((pl >= lo) & (pl <= hi)).sum() >= 20}}
    print(json.dumps(R, indent=1))
    json.dump(R, open(a.out, "w"), indent=1)


_EV = None


def _comment_eval(c):
    """fastchess move comment '+0.34/12 3.52s' -> pawns for the mover (mate = +-100), or None."""
    import re
    m = re.match(r"\s*([+-]?)(M?)([\d.]+)/\d+", c or "")
    if not m:
        return None
    v = 100.0 if m.group(2) else float(m.group(3))
    return -v if m.group(1) == "-" else v


def positions_mode(a):
    files = [f for g in a.pgn for f in sorted(glob.glob(g))]
    out = []
    for f in files:
        txt = open(f, errors="replace").read()
        pg = io.StringIO(txt)
        while True:
            g = chess.pgn.read_game(pg)
            if g is None:
                break
            me = a.engine
            color = chess.WHITE if g.headers.get("White") == me else chess.BLACK if g.headers.get("Black") == me else None
            if color is None:
                continue
            b = g.board()
            mine = []                       # (board before the engine's move, the move, its eval after it)
            for node in g.mainline():
                mv = node.move
                if b.turn == color:
                    ev = _comment_eval(node.comment)
                    if ev is not None:
                        mine.append((b.copy(), mv, ev))
                b.push(mv)
            for (b0, mv, e0), (_, _, e1) in zip(mine, mine[1:]):
                if abs(e0) < 3 and e1 <= e0 - a.drop:
                    out.append({"fen": b0.fen(), "moves": [m.uci() for m in b0.move_stack],
                                "start": g.headers.get("FEN", chess.STARTING_FEN), "game_move": mv.uci(),
                                "eval_before": e0, "eval_after": e1, "file": os.path.basename(f),
                                "result": g.headers.get("Result"), "color": "w" if color else "b"})
    print(f"{len(out)} surprise positions from {len(files)} files")
    json.dump(out, open(a.out, "w"), indent=1)


def _board(p):
    b = chess.Board(p["start"])
    for u in p["moves"]:
        b.push_uci(u)
    assert b.fen() == p["fen"]
    return b


def surprise(a):
    import torch
    from uci_gm import load
    from mars_wm import load_wm
    from mars_tree import MarsTreeRS
    from puct_rs import PuctRS
    from v2_bench import parse
    dev = torch.device(a.device)
    model = load(a.ckpt, dev)
    if a.config == "puct":
        eng = PuctRS(model, dev, graphs=True, syzygy=a.syzygy or None)
    else:
        kw = parse(a.config)
        eng = MarsTreeRS(model, load_wm(a.wm, dev), dev, syzygy=a.syzygy or None, pool=a.pool, **kw)
    eng.warmup()
    pos = json.load(open(a.pos))
    res = []
    for p in pos:
        b = _board(p)
        t0 = time.time()
        mv, info = eng.search(b, sims=10 ** 7, deadline=t0 + a.secs)
        res.append({"move": mv.uci() if mv else None, "s": time.time() - t0,
                    **{k: info.get(k) for k in ("value", "nodes", "evals", "wm_steps", "deferred", "reanchored", "verified")}})
        print(f"{p['fen']}: {res[-1]['move']} (game {p['game_move']}) {res[-1]['s']:.2f}s", flush=True)
    json.dump({"config": a.config, "secs": a.secs, "ckpt": a.ckpt, "wm": a.wm, "moves": res}, open(a.out, "w"), indent=1)


def _wp(score, pov):
    s = score.pov(pov)
    if s.is_mate():
        return 1.0 if s.mate() > 0 else 0.0
    return 1.0 / (1.0 + 10 ** (-s.score() / 400.0))


def grade(a):
    import chess.engine
    pos = json.load(open(a.pos))
    runs = [json.load(open(f)) for g in a.runs for f in sorted(glob.glob(g))]
    sf = chess.engine.SimpleEngine.popen_uci(a.sf)
    sf.configure({"Threads": a.threads, "Hash": 512})
    lim = chess.engine.Limit(time=a.sf_secs)
    out = {"positions": len(pos), "configs": {}}
    cache = []
    for p in pos:
        b = _board(p)
        best = sf.analyse(b, lim)
        wp_best = _wp(best["score"], b.turn)
        cand = {p["game_move"]} | {r["moves"][i]["move"] for r in runs for i in [pos.index(p)] if r["moves"][i]["move"]}
        loss = {}
        for u in cand:
            bb = b.copy(); bb.push_uci(u)
            if bb.is_game_over():
                o = bb.outcome()
                wp = 0.5 if o.winner is None else (1.0 if o.winner == b.turn else 0.0)
            else:
                wp = _wp(sf.analyse(bb, lim)["score"], b.turn)
            loss[u] = max(0.0, wp_best - wp)
        cache.append({"fen": p["fen"], "best": best.get("pv", [None])[0].uci() if best.get("pv") else None,
                      "wp_best": wp_best, "loss": loss, "game_move": p["game_move"]})
        print(p["fen"], {k: round(v, 3) for k, v in loss.items()}, flush=True)
    sf.quit()
    out["game"] = {"mean_loss": float(np.mean([c["loss"][c["game_move"]] for c in cache])),
                   "big": int(sum(c["loss"][c["game_move"]] > 0.1 for c in cache))}
    for r in runs:
        ls = [c["loss"][m["move"]] for c, m in zip(cache, r["moves"]) if m["move"]]
        out["configs"][r["config"]] = {"mean_loss": float(np.mean(ls)), "big": int(sum(x > 0.1 for x in ls)),
                                       "same_as_game": int(sum(m["move"] == c["game_move"] for c, m in zip(cache, r["moves"]))),
                                       "s_mean": float(np.mean([m["s"] for m in r["moves"]]))}
    out["per_position"] = cache
    print(json.dumps({k: v for k, v in out.items() if k != "per_position"}, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("census", "positions", "surprise", "grade", "chain"))
    ap.add_argument("--ckpt"); ap.add_argument("--wm"); ap.add_argument("--val")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--secs", type=float, default=2.5)
    ap.add_argument("--per", type=int, default=12, help="census: nodes sampled per ply bucket per position")
    ap.add_argument("--pool", type=int, default=48000)
    ap.add_argument("--pgn", nargs="*", default=[])
    ap.add_argument("--engine", default="marst")
    ap.add_argument("--drop", type=float, default=1.0)
    ap.add_argument("--pos"); ap.add_argument("--config", default="v1")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--sf", default="/mnt/bin/stockfish")
    ap.add_argument("--sf-secs", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--fens", default="", help="chain: one FEN per line (else the val set)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"census": census, "positions": positions_mode, "surprise": surprise, "grade": grade,
     "chain": chain}[a.mode](a)


if __name__ == "__main__":
    main()

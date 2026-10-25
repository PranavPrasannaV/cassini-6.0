"""Dump the engine's search trees on game positions, with Stockfish labels (GPU).

Each position (with its game history, for repetitions) is searched from a fresh tree by the engine's evaluator path
(PuctRS: compile default, bucket 64, CUDA graphs, evaluation cache) with PUCT-RS's own select / evaluate / expand
steps (the same loop as MarsTreeRS.search at a fixed budget; test_b7.py checks it against search() bit for bit),
with snapshots at --marks visits. A mark cuts the batch it falls in, so the tree past the first mark is a search
with that extra batch boundary, not bit for bit the plain search to the later budget.
  every mark   the root: move codes, visits, value sums, weight sums, squared sums; the most visited move, the best Q
               among moves with >= 1/4 of the top visits, root Q, tree size, evaluations, seconds
  --full-at    the whole tree, one npz per position: per node (id = creation order) parent, move code, expanded,
               terminal, depth, own value (the leaf value the search used), and its parent edge's visits, value sum
               (parent mover's view), squared sum, q0, prior; the 35-byte board keys
Stockfish 19 labels, on the CPU while later positions search (a pool of --procs single-thread engines):
  root         multipv 8 at --sf-root seconds: {uci: win prob} (relabel.py's formula, label_noise.winp)
  interior     --interior expanded non-terminal nodes of the --full-at tree (half the most visited, half uniform
               among those with >= 2 visits), --sf-node seconds each: win prob for the node's mover
Output DIR: b7_pK.jsonl (one line per position) and npz/pK_IIII.npz. A rerun skips positions already in the jsonl.

    python b7_dump.py --ckpt V5.pt --pos b7_pos.json --part 0 --parts 8 --out DIR --sf /mnt/bin/stockfish
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import chess  # noqa: E402
import chess.engine  # noqa: E402
from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
import mars_tree  # noqa: E402
from mars_tree import unpack, history_fens  # noqa: E402

ENG = None


def sf_init(sf):
    global ENG
    ENG = chess.engine.SimpleEngine.popen_uci(sf)
    ENG.configure({"Threads": 1, "Hash": 64})


def winp(cp):
    import math
    return 0.5 + 0.5 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def score_w(s):
    return (1.0 if s.mate() > 0 else 0.0) if s.is_mate() else winp(s.score())


def sf_job(job):
    """("root", key, fen, secs, multipv) -> {uci: win prob for the mover}; ("node", key, fen, secs) -> win prob."""
    kind, key, fen, secs = job[:4]
    b = chess.Board(fen)
    if b.is_checkmate():
        return kind, key, ({} if kind == "root" else 0.0)
    if b.is_game_over():
        return kind, key, ({} if kind == "root" else 0.5)
    if kind == "root":
        infos = ENG.analyse(b, chess.engine.Limit(time=secs), multipv=job[4], game=object())
        return kind, key, {i["pv"][0].uci(): score_w(i["score"].pov(b.turn)) for i in infos if i.get("pv")}
    s = ENG.analyse(b, chess.engine.Limit(time=secs), game=object())["score"].pov(b.turn)
    return kind, key, score_w(s)


def board_of(p):
    b = chess.Board(p.get("start_fen", chess.STARTING_FEN))
    for u in p.get("moves", []):
        b.push_uci(u)
    if "fen" in p:
        assert b.fen() == p["fen"] or not p.get("moves"), (p.get("game"), b.fen(), p["fen"])
        if not p.get("moves"):
            b = chess.Board(p["fen"])
    return b


def fresh_tree(eng, board):
    tree = mars_tree.gmcore.Tree(board.fen(), history_fens(board))
    rc = np.asarray(tree.root_legal(), np.int64)
    rk = np.frombuffer(tree.root_key(), np.uint8).reshape(1, 35)
    pr, qv, _, sl = eng._anchor_rs(rk, rc, np.array([len(rc)]), np.array([board.is_check()], np.uint8))
    tree.expand_root(pr.tolist(), qv.tolist(), int(sl[0]))
    eng._v4_tree(tree)
    return tree


def grow(eng, tree, done, budget):
    """MarsTreeRS.search's loop for an evaluator-only tree (every leaf an anchor), fixed budget, no clock."""
    while done < budget:
        nb = min(eng._select_n(), budget - done)
        ids, anc, psl, ply, keys, pkeys, chk, codes, counts = unpack(
            tree.select(nb, eng.cpuct, eng.vloss, eng.anchor_depth, 65535))
        if len(ids):
            pr, qv, vv, sl = eng._anchor_rs(keys, codes, counts, chk)
            tree.expand(ids.tolist(), pr.tolist(), qv.tolist(), sl.tolist(), vv.tolist())
        else:
            tree.expand([], [], [], [], [])
        done += nb
    return done


def root_snap(tree, eng, t0, ev0):
    c, n, w = tree.root_stats()
    ws, w2 = tree.root_stats_w()
    n = np.asarray(n, np.float64); w = np.asarray(w, np.float64)
    top = int(np.argmax(n))
    q = np.where(n > 0, w / np.maximum(n, 1e-9), -np.inf)
    q[n < 0.25 * n[top]] = -np.inf
    bq = int(np.argmax(q))
    return {"codes": [int(x) for x in c], "n": [float(x) for x in n], "w": [round(float(x), 5) for x in w],
            "ws": [float(x) for x in ws], "w2": [round(float(x), 5) for x in w2],
            "top": top, "bestq": bq, "q_top": round(float(w[top] / max(n[top], 1e-9)), 5),
            "nodes": len(tree), "evals": eng.anchors - ev0, "secs": round(time.time() - t0, 3)}


def full_table(tree):
    par, code, exp, term = tree.links()             # term: Vec<u8>, which PyO3 returns as bytes
    dep, ply, anc, vis, val = tree.node_table()
    n, w, w2, q0, pr = tree.edge_table()
    keys = np.frombuffer(tree.node_keys(list(range(len(tree)))), np.uint8).reshape(-1, 35)
    return dict(parent=np.asarray(par, np.uint32), code=np.asarray(code, np.uint16), expanded=np.asarray(exp, bool),
                terminal=np.frombuffer(bytes(term), np.uint8).copy(), depth=np.asarray(dep, np.uint16), value=np.asarray(val, np.float32),
                n=np.asarray(n, np.float32), w=np.asarray(w, np.float32), w2=np.asarray(w2, np.float32),
                q0=np.asarray(q0, np.float32), prior=np.asarray(pr, np.float32), keys=keys)


def pick_interior(T, k, rng):
    ok = np.nonzero(T["expanded"] & (T["terminal"] == 0) & (np.arange(len(T["n"])) > 0) & (T["n"] >= 2))[0]
    if len(ok) == 0:
        return []
    half = k // 2
    top = ok[np.argsort(-T["n"][ok], kind="stable")[:half]]
    rest = np.setdiff1d(ok, top)
    uni = rng.choice(rest, min(k - len(top), len(rest)), replace=False) if len(rest) else np.zeros(0, np.int64)
    return sorted(int(x) for x in np.concatenate([top, uni]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pos", required=True, help="json list: {moves (uci from start_fen / the start), fen, game, ...}")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--marks", default="16000,32000,65000,260000")
    ap.add_argument("--full-at", type=int, default=65000)
    ap.add_argument("--interior", type=int, default=50)
    ap.add_argument("--sf", default="/mnt/bin/stockfish", help="'' = no Stockfish labels")
    ap.add_argument("--sf-root", type=float, default=3.0)
    ap.add_argument("--sf-node", type=float, default=0.5)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--nncache", type=int, default=300000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    cuda = dev.type == "cuda"
    marks = sorted(int(x) for x in a.marks.split(",") if x)
    assert a.full_at in marks, "--full-at must be one of --marks"
    P = json.load(open(a.pos))
    mine = [(i, p) for i, p in enumerate(P) if i % a.parts == a.part]
    os.makedirs(os.path.join(a.out, "npz"), exist_ok=True)
    jl = os.path.join(a.out, f"b7_p{a.part}.jsonl")
    done_ids = set()
    if os.path.exists(jl):
        for line in open(jl):
            done_ids.add(json.loads(line)["idx"])
    todo = [(i, p) for i, p in mine if i not in done_ids]
    print(f"part {a.part}/{a.parts}: {len(mine)} positions, {len(todo)} to do; marks {marks}, full tree at {a.full_at}",
          flush=True)
    model = load(a.ckpt, dev)
    syz = a.syzygy if a.syzygy and os.path.isdir(a.syzygy) else None
    eng = PuctRS(model, dev, batch=64, syzygy=syz, reuse=False, nncache=a.nncache,
                 compile="default" if cuda else "", compile_buckets=(64,) if cuda else ())
    eng.warmup()
    pool = Pool(a.procs, initializer=sf_init, initargs=(a.sf,)) if a.sf else None
    pend = {}                                       # idx -> (record, async results)
    rng = np.random.default_rng(a.part)

    def flush(block):
        for idx in sorted(pend):
            rec, rs = pend[idx]
            if not block and not all(r.ready() for r in rs):
                continue
            lab = {"interior": {}}
            for r in rs:
                kind, key, val = r.get()
                if kind == "root":
                    lab["root"] = val
                else:
                    lab["interior"][str(key)] = round(val, 5)
            rec["sf"] = lab
            with open(jl, "a") as f:
                f.write(json.dumps(rec) + "\n")
            del pend[idx]

    t_all = time.time()
    for k, (idx, p) in enumerate(todo):
        b = board_of(p)
        rec = {"idx": idx, **{x: p[x] for x in ("game", "ply", "kind", "src") if x in p}, "fen": b.fen(),
               "legal": b.legal_moves.count(), "snaps": {}}
        t0, ev0 = time.time(), eng.anchors
        tree = fresh_tree(eng, b)
        done = 0
        T = None
        for m in marks:
            done = grow(eng, tree, done, m)
            rec["snaps"][str(m)] = root_snap(tree, eng, t0, ev0)
            if m == a.full_at:
                T = full_table(tree)
        np.savez_compressed(os.path.join(a.out, "npz", f"p{a.part}_{idx:05d}.npz"), **T)
        sel = pick_interior(T, a.interior, rng)
        rec["interior_ids"] = sel
        jobs = []
        if pool is not None:
            jobs.append(pool.apply_async(sf_job, (("root", idx, b.fen(), a.sf_root, 8),)))
            for nid in sel:
                jobs.append(pool.apply_async(sf_job, (("node", nid, tree.node_fen(nid), a.sf_node),)))
        rec["interior_fens"] = [tree.node_fen(nid) for nid in sel]
        pend[idx] = (rec, jobs)
        flush(False)
        s = rec["snaps"][str(marks[-1])]
        print(f"[{k + 1}/{len(todo)}] #{idx} {s['nodes']} nodes {s['secs']:.1f} s, top {s['top']} bestq {s['bestq']}, "
              f"{len(pend)} awaiting labels, {time.time() - t_all:.0f} s total", flush=True)
        del tree
    flush(True)
    if pool is not None:
        # all labels are in. join() after close() can hang on Windows (a worker's python-chess engine thread keeps
        # it alive), so terminate; each Stockfish exits on stdin EOF
        pool.terminate(); pool.join()
    print("B7 PART DONE", a.part, flush=True)


if __name__ == "__main__":
    main()

"""V10 A7 stage 1 (2026-11-08): the refuter's data. For each root position (infra/a7_positions.py: we are to move):

1. GPU: the shipped engine's settings (gdp: contempt -0.15, R1 opponent priors at 1.5, tablebases in the tree when
   --syzygy is given) search --visits; the candidates are the --cands most visited root moves with at least --share of
   the top count, plus the move played in the game. For the root and every candidate's child (SF to move), v6's raw
   outputs: priors, per-move Q and value (the refuter's inputs).
2. CPU: Stockfish (one thread, --hash MB, --procs engines) scores EVERY legal reply at each child: one MultiPV search to
   --depth with MultiPV = the number of legal replies. These are the refuter's targets (SF's danger map); they never
   enter an evaluator label (plan design rule 2: SF is a detector and a judge).

Out: one JSON line per root, in completion order: the root's fields plus "visits" (the search's total), "rp" / "rq" /
"rv" (v6 at the root, legal-move order of "rm"), and "cands": [{"m", "n", "q" (search Q, our POV), "child": {"fen",
"r" (replies, uci), "p", "q" (v6 prior and Q per reply, SF's POV), "v" (v6 value, SF's POV), "sf" (SF centipawns per
reply, SF's POV, mate = +-(100000 - plies)), "sfq" (SF's W - L per mille per reply, SF's POV: v6's Q scale x 1000),
"d" (depth reached)} or {"fen", "term": "1-0" | "0-1" | "1/2-1/2"}}].
Resumes: roots already in --out (by g, k) are skipped.

    python a7_refdata.py --ckpt CK --in R.jsonl --out L.jsonl --sf /mnt/bin/stockfish [--visits 2000 --depth 12
        --procs 22 --hash 64 --cands 3 --share 0.1 --syzygy /mnt/syzygy]
    python a7_refdata.py --tiny ...          # CPU check with the small random test model
"""
import argparse, json, os, sys, threading, time
from multiprocessing import Pool

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))

MATE = 100000
_sf = None
_lim = None


def _init(sf, hash_mb, depth):
    import chess.engine
    global _sf, _lim
    _sf = chess.engine.SimpleEngine.popen_uci(sf)
    opts = {"Threads": 1, "Hash": hash_mb}
    if "UCI_ShowWDL" in _sf.options:
        opts["UCI_ShowWDL"] = True
    _sf.configure(opts)
    _lim = chess.engine.Limit(depth=depth)
    from multiprocessing import util            # quit SF when the worker exits: python-chess's engine thread would
    util.Finalize(None, _sf.quit, exitpriority=10)   # otherwise keep the worker (and pool.join) alive


def _score_children(task):
    """task = (root id, [child fen or None]) -> (root id, [({reply uci: (cp, W-L per mille or None)}, depth) or None])."""
    i, fens = task
    out = []
    for f in fens:
        if f is None:
            out.append(None)
            continue
        b = chess.Board(f)
        n = b.legal_moves.count()
        infos = _sf.analyse(b, _lim, multipv=n)
        cp, dep = {}, 0
        for inf in infos:
            if "pv" not in inf or not inf["pv"]:
                continue
            w = inf.get("wdl")
            w = w.pov(b.turn) if w is not None else None
            cp[inf["pv"][0].uci()] = (int(inf["score"].pov(b.turn).score(mate_score=MATE)),
                                      int(w.wins - w.losses) if w is not None else None)
            dep = max(dep, int(inf.get("depth", 0)))
        out.append(({m.uci(): cp.get(m.uci(), (None, None)) for m in b.legal_moves}, dep))
    return i, out


def keys_of(boards):
    import mars_tree
    ts = [mars_tree.gmcore.Tree(b.fen(), None) for b in boards]
    lg = [np.asarray(t.root_legal(), np.int64) for t in ts]
    keys = np.ascontiguousarray(np.stack([np.frombuffer(t.root_key(), np.uint8) for t in ts]))
    return keys, lg


def v6_outputs(ev, boards, B=64):
    """v6's raw (moves uci, priors, Q, value) for each board, in gmcore's legal order (Q and value: side to move)."""
    import mars_tree
    res = []
    for s in range(0, len(boards), B):
        bs = boards[s:s + B]
        keys, lg = keys_of(bs)
        counts = np.array([len(x) for x in lg], np.int64)
        pr, q, v = ev.run(keys, counts, np.concatenate(lg))[:3]
        off = np.r_[0, np.cumsum(counts)]
        for j in range(len(bs)):
            res.append(([mars_tree._uci(int(c)) for c in lg[j]], pr[off[j]:off[j + 1]].tolist(),
                        q[off[j]:off[j + 1]].tolist(), float(v[j])))
    return res


def r4(x):
    return [round(float(y), 4) for y in x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sf", required=True)
    ap.add_argument("--visits", type=int, default=2000)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--hash", type=int, default=64)
    ap.add_argument("--cands", type=int, default=3)
    ap.add_argument("--share", type=float, default=0.1)
    ap.add_argument("--syzygy", default="")
    ap.add_argument("--chunk", type=int, default=64, help="roots searched before their SF work is handed to the pool")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    from puct_rs import PuctRS
    import mars_tree
    roots = [json.loads(x) for x in open(a.inp, encoding="utf-8") if x.strip()]
    done = set()
    if os.path.exists(a.out):
        for x in open(a.out, encoding="utf-8"):
            try:
                r = json.loads(x)
                done.add((r["g"], r["k"]))
            except Exception:
                pass                                # a partial last line (killed mid-write) is redone
        good = [x for x in open(a.out, encoding="utf-8") if x.endswith("\n")]
        open(a.out, "w", encoding="utf-8").writelines(good)
    todo = [r for r in roots if (r["g"], r["k"]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"a7_refdata: {len(roots)} roots, {len(done)} done, {len(todo)} to do; visits {a.visits}, SF depth {a.depth}, "
          f"{a.procs} engines", flush=True)
    if not todo:
        return
    pool = Pool(a.procs, initializer=_init, initargs=(a.sf, a.hash, a.depth))   # before CUDA starts: no fork after it
    if a.tiny:
        from test_marsT_v2 import models
        dev = torch.device("cpu")
        model = models()[0]
        kw = dict(graphs=True)
    else:
        from uci_gm import load
        dev = torch.device("cuda")
        model = load(a.ckpt, dev)
        kw = dict(compile="default", compile_buckets=(64,))
    syz = a.syzygy if a.syzygy and os.path.isdir(a.syzygy) and os.listdir(a.syzygy) else None
    eng = PuctRS(model, dev, syzygy=syz, batch=64, nncache=300000, contempt=-0.15, popp=1.5,
                 tb_tree=5 if syz else 0, **kw)
    if hasattr(eng, "warmup") and not a.tiny:
        eng.warmup()
    lock = threading.Lock()
    fo = open(a.out, "a", encoding="utf-8")
    pend, st = {}, {"roots": 0, "children": 0, "terms": 0, "missing": 0, "skipped": 0, "t0": time.time()}

    def finish(res):
        try:
            _finish(res)
        except Exception as e:                      # never let the pool's result thread die silently
            errs.append(repr(e))

    def _finish(res):
        i, outs = res
        rec = pend.pop(i)
        for c, o in zip(rec["cands"], outs):
            if o is None:
                continue
            cpd, dep = o
            ch = c["child"]
            assert set(cpd) == set(ch["r"]), ("reply sets differ", rec["g"], rec["k"], c["m"])
            cp = [cpd[x][0] for x in ch["r"]]       # gmcore's legal order, as p and q
            ch["sf"], ch["sfq"], ch["d"] = cp, [cpd[x][1] for x in ch["r"]], dep
            with lock:
                st["missing"] += sum(x is None for x in cp)
        with lock:
            fo.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fo.flush()
            st["roots"] += 1
            if st["roots"] % 200 == 0:
                el = time.time() - st["t0"]
                print(f"  {st['roots']} roots, {st['children']} children in {el / 60:.1f} min "
                      f"({st['roots'] / el * 3600:.0f} roots/h), {st['missing']} replies unscored", flush=True)

    errs, nid = [], [0]
    asyncs = []
    for s in range(0, len(todo), a.chunk):
        batch = todo[s:s + a.chunk]
        work = []
        for r in batch:
            b = chess.Board(r["fen"])
            played = chess.Move.from_uci(r["played"])
            assert played in b.legal_moves, ("played move illegal", r["g"], r["k"])
            mv, info = eng.search(b.copy(), sims=a.visits)
            # a single legal move, a mate in 1 or a tablebase move returns before any tree is built, and last_tree is
            # then the PREVIOUS root's: skip those roots (none is a decision a refuter could change), and any root
            # whose tree's moves are not this position's legal moves or miss the played move
            if any(k in info for k in ("single", "mate1", "tablebase")):
                st["skipped"] += 1
                continue
            codes, nv, wv = eng.last_tree.root_stats()
            nv, wv = np.asarray(nv, np.float64), np.asarray(wv, np.float64)
            ucis = [mars_tree._uci(int(c)) for c in codes]
            if not ucis or not set(ucis) <= {m.uci() for m in b.legal_moves} or r["played"] not in ucis:
                st["skipped"] += 1
                continue
            order = [int(j) for j in np.argsort(-nv, kind="stable")[:a.cands] if nv[j] >= a.share * nv.max() and nv[j] > 0]
            if r["played"] not in [ucis[j] for j in order]:
                order.append(ucis.index(r["played"]))
            rec = dict(r, visits=int(nv.sum()), cands=[])
            for j in order:
                c = chess.Board(r["fen"])
                c.push(chess.Move.from_uci(ucis[j]))
                ch = {"fen": c.fen()}
                if c.is_game_over(claim_draw=True):
                    ch["term"] = c.result(claim_draw=True)
                rec["cands"].append({"m": ucis[j], "n": int(nv[j]), "q": round(float(wv[j] / max(nv[j], 1e-9)), 4),
                                     "child": ch})
            work.append(rec)
        # v6 at the roots and at every non-terminal child, in batches of 64
        bl = [chess.Board(r["fen"]) for r in work]
        kids = [(i, ci) for i, r in enumerate(work) for ci, c in enumerate(r["cands"]) if "term" not in c["child"]]
        outs = v6_outputs(eng.ev, bl + [chess.Board(work[i]["cands"][ci]["child"]["fen"]) for i, ci in kids])
        for i, r in enumerate(work):
            ms, p, q, v = outs[i]
            r["rm"], r["rp"], r["rq"], r["rv"] = ms, r4(p), r4(q), round(v, 4)
        for (i, ci), (ms, p, q, v) in zip(kids, outs[len(work):]):
            ch = work[i]["cands"][ci]["child"]
            ch["r"], ch["p"], ch["q"], ch["v"] = ms, r4(p), r4(q), round(v, 4)
        for r in work:
            idx = nid[0]
            nid[0] += 1
            pend[idx] = r
            fens = [None if "term" in c["child"] else c["child"]["fen"] for c in r["cands"]]
            with lock:
                st["children"] += sum(f is not None for f in fens)
                st["terms"] += sum(f is None for f in fens)
            asyncs.append(pool.apply_async(_score_children, ((idx, fens),), callback=finish,
                                           error_callback=lambda e: errs.append(repr(e))))
        if errs:
            break
        while sum(not x.ready() for x in asyncs) > 4 * a.procs:     # keep the GPU ahead of the pool, but not far
            time.sleep(0.5)
        asyncs = [x for x in asyncs if not x.ready()]
    for x in asyncs:
        x.wait()                                    # every callback has run once its result is ready
    pool.close()
    pool.join()
    fo.close()
    if hasattr(eng, "close"):
        eng.close()
    el = time.time() - st["t0"]
    print(f"a7_refdata done: {st['roots']} roots, {st['children']} children (+{st['terms']} terminal) in {el / 60:.1f} min; "
          f"{st['missing']} replies unscored; {st['skipped']} roots skipped (shortcut / tree mismatch); errors {len(errs)}", flush=True)
    if errs:
        print("first error:", errs[0], flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

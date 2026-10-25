"""Stockfish 19 labels for hard positions from Cassini's own games.

    python sf_label.py --pos POS.json --ckpt V5.pt --out OUT.jsonl [--nodes 2000000] [--procs N] [--part P --parts K]
                       [--sf /mnt/bin/stockfish] [--syzygy /mnt/syzygy] [--device cuda]

POS.json: a list of {"fen", ...} (c4_positions.py: positions from Cassini's games against Stockfish, excluding the
held-out match openings). For each position:
  1 the --ckpt evaluator's policy (no search; "v5" in the output) gives its top-8 moves (GPU, batched)
  2 Stockfish searches NODES nodes with MultiPV 3 (its own best three moves, so Stockfish's best is a candidate even
    where v5 ranks it below 8)
  3 Stockfish searches NODES nodes again over v5's top-8 moves not in (2) (searchmoves, MultiPV = their number)
Every candidate gets Stockfish's own W/D/L (UCI_ShowWDL, Stockfish's WDL model, not relabel.py's ChessBench logistic)
from the side to move's view, as expected score W + D/2, plus the centipawn / mate score. One output line per
position (JSON): fen, the input's other fields, sf_best, v5_top8 [[uci, prior]], cands {uci: {es, wdl, cp, mate,
depth, src}} (src: sf / v5 / both). Stockfish: 1 thread, 256 MB hash, the 5-men Syzygy, one process per core
(--procs, default nproc - 2). --part / --parts: this job's share (positions i % parts == part). Resumable: positions
already in OUT are skipped.
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import chess  # noqa: E402
import chess.engine  # noqa: E402

_E = None
_CFG = {}


def _init(sf, syzygy, hash_mb):
    global _E
    _E = chess.engine.SimpleEngine.popen_uci(sf)
    opts = {"Threads": 1, "Hash": hash_mb, "UCI_ShowWDL": True}
    if syzygy:
        opts["SyzygyPath"] = syzygy
    _E.configure(opts)


def _cand(info, board):
    pv = info.get("pv") or []
    if not pv:
        return None, None
    sc = info["score"].pov(board.turn)
    wdl = info.get("wdl")
    if wdl is None:                                   # Stockfish prints wdl with UCI_ShowWDL; never guess one
        return pv[0].uci(), None
    w = wdl.pov(board.turn)
    tot = max(w.wins + w.draws + w.losses, 1)
    return pv[0].uci(), {"es": round((w.wins + 0.5 * w.draws) / tot, 5), "wdl": [w.wins, w.draws, w.losses],
                         "cp": sc.score(), "mate": sc.mate(), "depth": info.get("depth"), "nodes": info.get("nodes")}


def label_one(job):
    i, fen, top8, nodes = job
    b = chess.Board(fen)
    t0 = time.time()
    cands, best = {}, None
    g = object()                                    # a new game per position: ucinewgame, no hash carry-over between
    infos = _E.analyse(b, chess.engine.Limit(nodes=nodes), multipv=min(3, b.legal_moves.count()), game=g)  # positions
    for k, info in enumerate(infos):
        u, c = _cand(info, b)
        if u is None or c is None:
            continue
        c["src"] = "sf"
        cands[u] = c
        if k == 0:
            best = u
    rest = [u for u, _ in top8 if u not in cands]
    if rest:
        infos = _E.analyse(b, chess.engine.Limit(nodes=nodes), multipv=len(rest),
                           root_moves=[chess.Move.from_uci(u) for u in rest], game=g)
        for info in infos:
            u, c = _cand(info, b)
            if u is None or c is None or u not in rest:
                continue
            c["src"] = "v5"
            cands[u] = c
    for u, _ in top8:                               # Stockfish's top-3 moves that are also in v5's top-8
        if u in cands and cands[u]["src"] == "sf":
            cands[u]["src"] = "both"
    return i, {"sf_best": best, "cands": cands, "secs": round(time.time() - t0, 2),
               "missing": [u for u, _ in top8 if u not in cands]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nodes", type=int, default=2_000_000)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--sf", default="/mnt/bin/stockfish")
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--hash", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    from uci_gm import load, evaluate
    P = json.load(open(a.pos))
    todo = [(i, p) for i, p in enumerate(P) if i % a.parts == a.part][:a.limit or None]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["i"])
            except (ValueError, KeyError):
                pass
    todo = [(i, p) for i, p in todo if i not in done]
    print(f"{len(P)} positions, part {a.part}/{a.parts}: {len(todo)} to label ({len(done)} done), {a.nodes:,} nodes, "
          f"{a.procs} Stockfish processes", flush=True)
    dev = torch.device(a.device)
    model = load(a.ckpt, dev)
    t0 = time.time()
    jobs = []
    for s in range(0, len(todo), 256):
        ch = todo[s:s + 256]
        out = evaluate(model, [chess.Board(p["fen"]) for _, p in ch], dev)
        for (i, p), (ms, pol, _, _) in zip(ch, out):
            pr = torch.softmax(pol.float(), 0)
            k = min(8, len(ms))
            top = torch.topk(pr, k)
            jobs.append((i, p["fen"], [(ms[j].uci(), round(float(v), 5)) for v, j in zip(top.values, top.indices)],
                         a.nodes))
    del model
    torch.cuda.empty_cache() if dev.type == "cuda" else None
    print(f"v5 top-8 for {len(jobs)} positions in {time.time() - t0:.0f}s", flush=True)
    meta = {i: p for i, p in todo}
    tops = {j[0]: j[2] for j in jobs}
    n = 0
    with open(a.out, "a") as fo, Pool(a.procs, initializer=_init, initargs=(a.sf, a.syzygy, a.hash)) as pool:
        for i, r in pool.imap_unordered(label_one, jobs, chunksize=4):
            fo.write(json.dumps({"i": i, **meta[i], "v5_top8": tops[i], **r}) + "\n")
            n += 1
            if n % 500 == 0:
                fo.flush()
                el = time.time() - t0
                print(f"[{el:6.0f}s] {n}/{len(jobs)} ({n / el:.2f}/s)", flush=True)
    print(f"SF LABEL OK: {n} positions in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

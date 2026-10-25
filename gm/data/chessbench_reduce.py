"""ChessBench REDUCE stage: one hash bucket of 39-byte records -> grouped positions.

Output per bucket (uploaded to cb_grouped/ in the blob container):
  bNNN.boards.npy  (P, 35) uint8   board key (layout in chessbench_map.py)
  bNNN.counts.npy  (P,)    uint8   moves stored for each position
  bNNN.moves.npy   (M,)    uint16  move codes, grouped by position in board order
  bNNN.win.npy     (M,)    uint16  Stockfish win probability * 65535 (duplicates averaged)

usage: python chessbench_reduce.py WORK_DIR LO HI [PARALLEL]   (buckets LO..HI-1, resumable)
"""
import os, subprocess, sys, time
import numpy as np

REC = np.dtype([("b", "V35"), ("m", "<u2"), ("q", "<u2")])

def azcopy(src, dst, *extra):
    # many reducers at azcopy's default concurrency (hundreds of connections each) knocked nodes
    # off the network; cap it per process
    env = dict(os.environ, AZCOPY_CONCURRENCY_VALUE="32")
    r = subprocess.run(["/mnt/bin/azcopy", "copy", src, dst, "--log-level", "ERROR", *extra],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit("azcopy failed: " + r.stdout[-2000:])

def list_map_files(work):
    """One listing of cb_map/ (about a million small files), split into a file list per
    bucket, so each bucket's download names its files exactly instead of re-enumerating."""
    url = open(os.path.expanduser("~/.gm_url")).read().strip()
    base, sas = url.split("?", 1)
    r = subprocess.run(["/mnt/bin/azcopy", "list", f"{base}/cb_map/?{sas}"],
                       capture_output=True, text=True)
    per = {}
    for l in r.stdout.splitlines():
        if "Content Length" not in l:
            continue
        name = l.split("INFO: ", 1)[-1].split(";")[0].strip()
        if not name.startswith("node") or not name.endswith(".bin"):
            continue
        per.setdefault(int(name[-7:-4]), []).append(name)
    os.makedirs(os.path.join(work, "lists"), exist_ok=True)
    for b, names in per.items():
        with open(os.path.join(work, "lists", f"b{b:03d}.txt"), "w") as f:
            f.write("\n".join(names) + "\n")
    return {b: len(v) for b, v in per.items()}


def reduce_bucket(work, b):
    url = open(os.path.expanduser("~/.gm_url")).read().strip()
    base, sas = url.split("?", 1)
    t0 = time.time()
    d = os.path.join(work, f"in{b:03d}")
    os.makedirs(d, exist_ok=True)
    azcopy(f"{base}/cb_map?{sas}", d, "--recursive",
           f"--list-of-files={os.path.join(work, 'lists', f'b{b:03d}.txt')}")
    parts = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs]
    recs = np.concatenate([np.fromfile(p, dtype=REC) for p in parts])
    subprocess.run(["rm", "-rf", d])
    raw = recs["b"].copy().view(np.uint8).reshape(-1, 35)
    c = [raw[:, 8 * i:8 * i + 8].copy().view(np.uint64).ravel() for i in range(4)]
    tail = (raw[:, 32].astype(np.uint32) | raw[:, 33].astype(np.uint32) << 8
            | raw[:, 34].astype(np.uint32) << 16)
    mv = recs["m"]
    order = np.lexsort((mv, tail, c[3], c[2], c[1], c[0]))
    raw, mv, q = raw[order], mv[order], recs["q"][order].astype(np.float64)
    c = [x[order] for x in c]; tail = tail[order]
    del recs
    same_board = np.ones(len(mv), bool)
    same_board[1:] = (c[0][1:] == c[0][:-1]) & (c[1][1:] == c[1][:-1]) & \
        (c[2][1:] == c[2][:-1]) & (c[3][1:] == c[3][:-1]) & (tail[1:] == tail[:-1])
    same_board[0] = False
    new_pair = ~(same_board & np.r_[False, mv[1:] == mv[:-1]])
    pair_id = np.cumsum(new_pair) - 1
    npairs = pair_id[-1] + 1
    qsum = np.bincount(pair_id, weights=q, minlength=npairs)
    qcnt = np.bincount(pair_id, minlength=npairs)
    first = np.flatnonzero(new_pair)
    moves = mv[first]
    win = np.round(qsum / qcnt).astype(np.uint16)
    new_board = ~same_board[first]
    boards = raw[first[new_board]]
    starts = np.flatnonzero(new_board)
    counts = np.diff(np.r_[starts, len(first)])
    if counts.max() > 255:
        raise SystemExit(f"bucket {b}: a position has {counts.max()} moves")
    out = os.path.join(work, "out")
    os.makedirs(out, exist_ok=True)
    for name, arr in (("boards", boards), ("counts", counts.astype(np.uint8)),
                      ("moves", moves), ("win", win)):
        np.save(os.path.join(out, f"b{b:03d}.{name}.npy"), arr)
    azcopy(os.path.join(out, f"b{b:03d}.*"), f"{base}/cb_grouped/?{sas}")
    for name in ("boards", "counts", "moves", "win"):
        os.remove(os.path.join(out, f"b{b:03d}.{name}.npy"))
    print(f"bucket {b}: {len(order):,} recs -> {len(boards):,} positions, "
          f"{len(moves):,} moves ({len(moves)/len(boards):.1f}/pos), dup pairs "
          f"{len(order)-len(moves):,}, {time.time()-t0:.0f}s", flush=True)

def finished():
    """Buckets whose four output arrays are all in cb_grouped/ (resume after pre-emption)."""
    url = open(os.path.expanduser("~/.gm_url")).read().strip()
    base, sas = url.split("?", 1)
    r = subprocess.run(["/mnt/bin/azcopy", "list", f"{base}/cb_grouped/?{sas}"],
                       capture_output=True, text=True)
    names = [l.split("INFO: ", 1)[-1].split(";")[0].strip() for l in r.stdout.splitlines()
             if "Content Length" in l]
    have = {}
    for n in names:
        b = n.split(".")[0]
        have[b] = have.get(b, 0) + 1
    return {int(b[1:]) for b, c in have.items() if c == 4}


if __name__ == "__main__":
    from multiprocessing import Pool
    work, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    par = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    todo = sorted(set(range(lo, hi)) - finished())
    nfiles = list_map_files(work)
    print(f"buckets {lo}..{hi - 1}: {len(todo)} to do, {par} in parallel; "
          f"map files per bucket min {min(nfiles.values())} max {max(nfiles.values())}", flush=True)
    with Pool(par) as pool:
        pool.starmap(reduce_bucket, [(work, b) for b in todo], chunksize=1)
    print("REDUCE DONE", flush=True)

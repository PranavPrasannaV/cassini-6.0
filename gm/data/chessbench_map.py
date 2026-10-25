"""ChessBench action-value -> per-position grouped dataset, MAP stage.

The 2,148 public shards hold 15.3B (fen, move, win_prob) records, globally shuffled, so the
~29 moves of one position are spread over every shard. This stage streams shards, packs each
record to 39 bytes, and appends it to one of NB hash buckets by board; the REDUCE stage
(chessbench_reduce.py) groups each bucket into positions with all their move values.

Record (39 bytes): board key (35) | move u16 | win u16
  board key: 64 nibbles (0 empty, 1-6 PNBRQK white, 7-12 black, a1=0 .. h8=63) = 32 bytes,
             byte 32 = stm | castling<<1 (K=1,Q=2,k=4,q=8), byte 33 = ep file+1 (0 none),
             byte 34 = min(halfmove clock, 255). Fullmove number is dropped.
  move: from | to<<6 | promo<<12 (0 none, 1 n, 2 b, 3 r, 4 q)
  win:  round(win_prob * 65535)

usage: python chessbench_map.py NODE_INDEX NUM_NODES OUT_DIR TMP_DIR [--procs 22] [--wave 30] [--limit N]

Shards are processed in waves; after each wave the bucket files are uploaded to the blob
container named in ~/.gm_url (cb_map/node{K}/w{W}/) followed by a marker blob
cb_map/done/node{K}.w{W}, and deleted locally, so disk stays bounded. Nodes can be pre-empted
and wiped, so on start the script skips every wave whose marker exists and redoes any wave that
was cut short (its blob prefix is removed first, so a half-uploaded wave is never duplicated).
"""
import os, struct, subprocess, sys, time, urllib.request, zlib
import numpy as np
from multiprocessing import Pool

URL = "https://storage.googleapis.com/searchless_chess/data/train/action_value-{:05d}-of-02148_data.bag"
NSHARDS, NB = 2148, 512
REC = np.dtype([("b", "V35"), ("m", "<u2"), ("q", "<u2")])
PIECE = {c: i + 1 for i, c in enumerate("PNBRQKpnbrqk")}
PROMO = {"": 0, "n": 1, "b": 2, "r": 3, "q": 4}


def castle_net_code(king, rook):
    """Chess960: the network's code for castling king `king` with rook `rook` (squares 0-63).
    The network knows castling only as the king's move to the g / c file of its back rank: that move, or, when the
    king already stands there, the rook's move to the f / d file."""
    rank, ks = king & 56, (rook & 7) > (king & 7)
    dest = rank + (6 if ks else 2)
    return king | dest << 6 if dest != king else rook | (rank + (5 if ks else 3)) << 6


def net_codes(codes):
    """castle_net_code over gmcore move codes (numpy): Chess960 castling codes (king | rook << 6 | 5 << 12) become
    the network's codes; every other code is returned as it is."""
    c = np.asarray(codes)
    m = (c >> 12) == 5
    if not m.any():
        return codes
    k, r = (c[m] & 63).astype(np.int64), ((c[m] >> 6) & 63).astype(np.int64)
    rank, ks = k & 56, (r & 7) > (k & 7)
    dest = rank + np.where(ks, 6, 2)
    out = c.copy()
    out[m] = np.where(dest != k, k | dest << 6, r | (rank + np.where(ks, 5, 3)) << 6)
    return out

def board_key(fen):
    parts = fen.split(" ")
    nib = [0] * 64
    rank = 7; f = 0
    for ch in parts[0]:
        if ch == "/": rank -= 1; f = 0
        elif ch.isdigit(): f += int(ch)
        else: nib[rank * 8 + f] = PIECE[ch]; f += 1
    out = bytearray(35)
    for i in range(32): out[i] = nib[2 * i] | (nib[2 * i + 1] << 4)
    c = parts[2]; cast = ("K" in c) | ("Q" in c) << 1 | ("k" in c) << 2 | ("q" in c) << 3
    out[32] = (parts[1] == "b") | (cast << 1)
    out[33] = 0 if parts[3] == "-" else ord(parts[3][0]) - 96
    out[34] = min(int(parts[4]), 255) if len(parts) > 4 else 0
    return bytes(out)

def move_code(uci):
    fr = (ord(uci[0]) - 97) + 8 * (int(uci[1]) - 1)
    to = (ord(uci[2]) - 97) + 8 * (int(uci[3]) - 1)
    return fr | (to << 6) | (PROMO[uci[4:5]] << 12)

def read_bag(path):
    with open(path, "rb") as f:
        data = f.read()
    idx_start = struct.unpack_from("<Q", data, len(data) - 8)[0]
    n = (len(data) - 8 - idx_start) // 8
    ends = np.frombuffer(data, dtype="<u8", count=n, offset=idx_start)
    return data, ends

def varint(b, i):
    s = r = 0
    while True:
        c = b[i]; i += 1; r |= (c & 0x7F) << s; s += 7
        if c < 128: return r, i

def do_shard(args):
    shard, out_dir, tmp_dir = args
    t0 = time.time()
    tmp = os.path.join(tmp_dir, f"{shard:05d}.bag")
    for attempt in range(6):
        try:
            urllib.request.urlretrieve(URL.format(shard), tmp); break
        except Exception:
            if attempt == 5: raise
            time.sleep(10 * (attempt + 1))
    data, ends = read_bag(tmp)
    os.remove(tmp)
    n = len(ends)
    bks = bytearray(35 * n)
    mv = np.empty(n, dtype=np.uint16)
    q = np.empty(n, dtype=np.uint16)
    keys = np.empty(n, dtype=np.uint32)
    prev = 0
    for k in range(n):
        i = prev
        L, i = varint(data, i); fen = data[i:i + L].decode(); i += L
        L, i = varint(data, i); m = data[i:i + L].decode(); i += L
        w = struct.unpack_from(">d", data, i)[0]
        prev = int(ends[k])
        bk = board_key(fen)
        bks[35 * k:35 * k + 35] = bk
        mv[k] = move_code(m)
        q[k] = int(round(w * 65535))
        keys[k] = zlib.crc32(bk) % NB
    del data
    recs = np.empty(n, dtype=REC)
    recs["b"] = np.frombuffer(bytes(bks), dtype="V35")
    recs["m"] = mv; recs["q"] = q
    order = np.argsort(keys, kind="stable")
    keys = keys[order]; recs = recs[order]
    bounds = np.searchsorted(keys, np.arange(NB + 1))
    pdir = os.path.join(out_dir, "buckets", f"pid{os.getpid()}")
    os.makedirs(pdir, exist_ok=True)
    for b in range(NB):
        lo, hi = bounds[b], bounds[b + 1]
        if hi > lo:
            with open(os.path.join(pdir, f"b{b:03d}.bin"), "ab") as f:
                f.write(recs[lo:hi].tobytes())
    return shard, n, time.time() - t0

def blob():
    url = open(os.path.expanduser("~/.gm_url")).read().strip()
    return url.split("?", 1)

def azcopy(*args):
    r = subprocess.run(["/mnt/bin/azcopy", *args, "--log-level", "ERROR"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("azcopy failed: " + r.stdout[-2000:])
    return r.stdout

def listing(prefix):
    """Blob names under cb_map/PREFIX/. azcopy list prints 'name; Content Length: ...', older
    versions with an 'INFO: ' prefix; both are accepted."""
    base, sas = blob()
    out = azcopy("list", f"{base}/cb_map/{prefix}/?{sas}")
    names = []
    for l in out.splitlines():
        if "Content Length" not in l:
            continue
        names.append(l.split("INFO: ", 1)[-1].split(";")[0].strip())
    return names

def claim(units, lease_s=1500):
    """Pick the first (share, wave) unit that is neither done nor freshly leased by another
    node, and lease it. Leases expire, so a pre-empted node's unit is picked up again; two
    nodes racing to one unit only waste time (reduce de-duplicates identical records)."""
    done = set(listing("done"))
    now = int(time.time())
    leased = {n.rsplit(".t", 1)[0] for n in listing("lease")
              if n.count(".t") and now - int(n.rsplit(".t", 1)[1]) < lease_s}
    for share, wave, shards in units:
        name = f"node{share}.w{wave:03d}"
        if name in done or name in leased:
            continue
        base, sas = blob()
        marker = f"/tmp/lease.{os.getpid()}.{name}.t{now}"
        open(marker, "w").close()
        azcopy("copy", marker, f"{base}/cb_map/lease/{name}.t{now}?{sas}")
        if os.path.exists(marker):
            os.remove(marker)
        return share, wave, shards
    return None

def upload_wave(out_dir, node, wave):
    base, sas = blob()
    src = os.path.join(out_dir, "buckets")
    if os.listdir(src):
        azcopy("copy", src + "/*", f"{base}/cb_map/node{node}/w{wave:03d}?{sas}", "--recursive")
    marker = os.path.join(out_dir, f"node{node}.w{wave:03d}")
    open(marker, "w").close()
    azcopy("copy", marker, f"{base}/cb_map/done/node{node}.w{wave:03d}?{sas}")
    subprocess.run(["rm", "-rf", src, marker]); os.makedirs(src)

if __name__ == "__main__":
    # NODE is this node's preferred share of NNODES; once that share is done (or leased by
    # others) the node takes over any other share's unfinished waves (work stealing).
    node, nnodes, out_dir, tmp_dir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    arg = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    procs, wave_size = arg("--procs", 22), arg("--wave", 30)
    subprocess.run(["rm", "-rf", out_dir, tmp_dir])     # partial local state is never trusted
    for d in (os.path.join(out_dir, "done"), os.path.join(out_dir, "buckets"), tmp_dir):
        os.makedirs(d, exist_ok=True)
    units = []
    for share in [node] + [k for k in range(nnodes) if k != node]:
        sh = [s for s in range(NSHARDS) if s % nnodes == share]
        units += [(share, w // wave_size, sh[w:w + wave_size]) for w in range(0, len(sh), wave_size)]
    total = 0; t0 = time.time()
    base, sas = blob()
    while True:
        unit = claim(units)
        if unit is None:
            break
        share, wave, shards = unit
        if f"node{share}.w{wave:03d}" in set(listing("done")):
            continue
        # a wave cut short by a pre-emption may have uploaded part of its buckets: clear it
        subprocess.run(["/mnt/bin/azcopy", "rm", f"{base}/cb_map/node{share}/w{wave:03d}?{sas}",
                        "--recursive", "--log-level", "ERROR"], capture_output=True)
        with Pool(procs) as pool:
            for k, (shard, n, dt) in enumerate(pool.imap_unordered(
                    do_shard, [(s, out_dir, tmp_dir) for s in shards])):
                total += n
                print(f"[{time.time()-t0:7.0f}s] share {share} wave {wave} shard {shard} "
                      f"{n:,} recs {dt:.0f}s | {k+1}/{len(shards)} | total {total:,}", flush=True)
        if not os.listdir(os.path.join(out_dir, "buckets")):
            raise SystemExit(f"share {share} wave {wave} produced no records; not marking done")
        upload_wave(out_dir, share, wave)
        print(f"[{time.time()-t0:7.0f}s] share {share} wave {wave} uploaded", flush=True)
    print("MAP DONE (no unclaimed waves left)", total, flush=True)

"""Positions [start, start+n) of a packed pack in blob (loader.pack layout: boards, offsets,
moves, win) -> a local pack of the same layout with offsets rebased to 0, fetched by HTTP range
reads, so a labelling node (bt4_label.py) can work on its share of the train pack without
downloading all of it.

    python slice_pack.py packed/train OUT_PREFIX START N        (blob URL + SAS from ~/.gm_url)

No torch import (bt4_label.py's process must not load torch's cuBLAS before lc0's).
"""
import io, os, sys, time, urllib.error, urllib.request

import numpy as np

CHUNK = 64 << 20          # bytes per range request


def url_of(name):
    path = os.environ.get("GM_URL_FILE", os.path.expanduser("~/.gm_url"))
    base, sas = open(path).read().strip().split("?", 1)
    return f"{base}/{name}?{sas}"


def get(url, lo, hi):
    """Bytes [lo, hi) of a blob. Errors are reported by type and status only: the URL carries
    the SAS token and must never be printed."""
    err = None
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi - 1}",
                                                       "x-ms-version": "2020-10-02"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = r.read()
            if len(d) == hi - lo:
                return d
            err = f"short read {len(d)} of {hi - lo}"
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
        except Exception as e:
            err = type(e).__name__
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"slice_pack: range read failed after 8 tries ({err})")


def header(url):
    """(shape, dtype, data offset) of a remote .npy."""
    f = io.BytesIO(get(url, 0, 4096))
    ver = np.lib.format.read_magic(f)
    rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = rd(f)
    assert not fortran, "fortran-ordered pack array"
    return shape, dtype, f.tell()


def fetch(url, out_path, first, count, shape, dtype, data0):
    """Rows [first, first+count) of the remote array (row = shape[1:]) -> a local .npy."""
    row = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
    dst = np.lib.format.open_memmap(out_path, "w+", dtype, (count, *shape[1:]))
    flat = dst.reshape(-1).view(np.uint8)
    lo, hi = data0 + first * row, data0 + (first + count) * row
    for a in range(lo, hi, CHUNK):
        b = min(a + CHUNK, hi)
        flat[a - lo:b - lo] = np.frombuffer(get(url, a, b), np.uint8)
    dst.flush()
    return dst


def main():
    src, out, start, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time()
    meta = {k: header(url_of(f"{src}.{k}.npy")) for k in ("boards", "offsets", "moves", "win")}
    P = meta["boards"][0][0]
    if not (0 <= start and start + n <= P):
        raise SystemExit(f"slice [{start},{start + n}) outside the pack's {P:,} positions")
    s, dt, d0 = meta["offsets"]
    off = np.array(fetch(url_of(f"{src}.offsets.npy"), f"{out}.offsets.npy", start, n + 1, s, dt, d0))
    m0, m1 = int(off[0]), int(off[-1])
    rebased = np.lib.format.open_memmap(f"{out}.offsets.npy", "r+")
    rebased[:] = off - m0
    rebased.flush(); del rebased
    s, dt, d0 = meta["boards"]
    fetch(url_of(f"{src}.boards.npy"), f"{out}.boards.npy", start, n, s, dt, d0)
    for k in ("moves", "win"):
        s, dt, d0 = meta[k]
        fetch(url_of(f"{src}.{k}.npy"), f"{out}.{k}.npy", m0, m1 - m0, s, dt, d0)
    print(f"slice_pack: {src} [{start:,}, {start + n:,}) -> {out}.*.npy: {n:,} positions, "
          f"{m1 - m0:,} moves, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

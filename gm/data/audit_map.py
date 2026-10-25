"""Audit the map stage: every wave marked done must hold exactly 39 bytes per source record.

Record counts come from each shard's bag index (two HTTP range reads per shard, no full
download). Blob bytes per wave come from `azcopy list`. Prints one line per done wave that is
short or over, and with --fix deletes the done marker (and the wave's data) of every wave
that does not match exactly, so the map workers redo it.

    python audit_map.py [--fix]
"""
import os, struct, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chessbench_map import URL, NSHARDS, blob, listing  # noqa: E402

NNODES, WAVE = 4, 30


def records(shard):
    url = URL.format(shard)
    req = urllib.request.Request(url, headers={"Range": "bytes=-8"})
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers["Content-Range"].split("/")[1])
        idx_start = struct.unpack("<Q", r.read())[0]
    return (size - 8 - idx_start) // 8


def wave_bytes():
    base, sas = blob()
    out = subprocess.run(["/mnt/bin/azcopy", "list", f"{base}/cb_map/?{sas}", "--machine-readable"],
                         capture_output=True, text=True).stdout
    tot = {}
    for l in out.splitlines():
        if "Content Length" not in l:
            continue
        name = l.split("INFO: ", 1)[-1].split(";")[0].strip()
        parts = name.split("/")
        if len(parts) < 3 or not parts[0].startswith("node"):
            continue
        n = int(l.rsplit("Content Length:", 1)[1].strip().split()[0])
        key = f"{parts[0]}.{parts[1]}"
        tot[key] = tot.get(key, 0) + n
    return tot


if __name__ == "__main__":
    fix = "--fix" in sys.argv
    with ThreadPoolExecutor(32) as ex:
        counts = dict(zip(range(NSHARDS), ex.map(records, range(NSHARDS))))
    expect = {}
    for share in range(NNODES):
        sh = [s for s in range(NSHARDS) if s % NNODES == share]
        for w in range(0, len(sh), WAVE):
            expect[f"node{share}.w{w // WAVE:03d}"] = 39 * sum(counts[s] for s in sh[w:w + WAVE])
    have = wave_bytes()
    done = set(listing("done"))
    print(f"source records {sum(counts.values()):,}; waves {len(expect)}; marked done {len(done)}")
    bad = []
    for name in sorted(done):
        e, h = expect.get(name, -1), have.get(name, 0)
        status = "ok" if e == h else ("EMPTY" if h == 0 else ("SHORT" if h < e else "OVER"))
        if status != "ok":
            bad.append(name)
        print(f"{name}: expected {e:,} B, have {h:,} B  {status}")
    good = len(done) - len(bad)
    print(f"verified complete: {good} waves; bad: {len(bad)} {bad}")
    if fix and bad:
        base, sas = blob()
        for name in bad:
            share, w = name.split(".")
            subprocess.run(["/mnt/bin/azcopy", "rm", f"{base}/cb_map/{share}/{w}?{sas}", "--recursive"],
                           capture_output=True)
            subprocess.run(["/mnt/bin/azcopy", "rm", f"{base}/cb_map/done/{name}?{sas}"], capture_output=True)
        print("removed markers and data for", len(bad), "waves")

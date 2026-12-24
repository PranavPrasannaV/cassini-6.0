"""Download Lc0's 2026 V7 training corpora, convert them and store the packs in blob storage.

    python lc0_v7_build.py RUN PART NPARTS [PROCS] [NEWEST] [--dry]

RUN is a corpus directory of https://storage.lczero.org/files/training_data/ (k2hybrid-bt4tf13g-v7op1: 172 tars,
44.4 GB; cleanvisits-bt4tf13g-v7op1: 224 tars, 64.3 GB). This job takes the tars i with i % NPARTS == PART and, PROCS
at a time, per tar:
  1 downloads it to local disk (curl; the server answers urllib's default agent with 403) and checks its size
  2 copies it unchanged to blob lc0raw/RUN/NAME (the raw corpus, so a later conversion never downloads again)
  3 converts it with lc0_v6.convert (the V7 path: one pack per tar, + the lc7 file) and copies the seven .npy files
    to blob lc7pack/RUN/STEM.*.npy, then a STEM.done marker holding the conversion stats
  4 deletes the local files
A tar whose .done marker is in blob is skipped, so an interrupted job resumes. The stats of this part go to
results/v6/lc7_RUN_pPART.json. --dry lists what would run. NEWEST (2026-10-28, test91): only the newest N tars of
2025-2026 (before the PART split). A run of V6 records (no V7 fields) gives six files per tar: lc7.npy is uploaded only
when the converter wrote one, and the .done marker is the completeness signal either way.
"""
import json, os, re, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lc0_v6 as L  # noqa: E402

LOCAL = "/mnt/lc7work"
KEYS = ("boards", "offsets", "moves", "win", "pol", "lc0", "lc7")
AZ = "/mnt/bin/azcopy"


def blob():
    u = open(os.path.expanduser("~/.gm_url")).read().strip()
    return u.split("?", 1)


def az(src, dst):
    r = subprocess.run([AZ, "copy", src, dst, "--log-level", "ERROR"], capture_output=True, text=True)
    return r.returncode == 0


def blob_names(prefix):
    base, sas = blob()
    r = subprocess.run([AZ, "list", f"{base}/{prefix}?{sas}"], capture_output=True, text=True)
    # lines read "name; Content Length: ..." (older azcopy: "INFO: name; ..."), as in chessbench_map.listing
    return {l.split("INFO: ", 1)[-1].split(";")[0].strip() for l in r.stdout.splitlines() if "Content Length" in l}


def local_tar(path):
    import tarfile
    with tarfile.open(path, mode="r|") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".gz"):
                yield m.name, t.extractfile(m).read()


def one(job):
    run, name, size = job
    base, sas = blob()
    stem = name[:-4]
    tar = os.path.join(LOCAL, name)
    pre = os.path.join(LOCAL, stem)
    t0 = time.time()
    url = L.LISTING.format(run=run) + name
    for attempt in range(4):
        r = subprocess.run(["curl", "-s", "-f", "-A", "curl/8.0", "--retry", "5", "-o", tar, url])
        if r.returncode == 0 and os.path.exists(tar) and os.path.getsize(tar) == size:
            break
        time.sleep(20 * (attempt + 1))
    else:
        return {"tar": name, "error": f"download failed (size {os.path.getsize(tar) if os.path.exists(tar) else None} vs {size})"}
    t1 = time.time()
    if not az(tar, f"{base}/lc0raw/{run}/{name}?{sas}"):
        return {"tar": name, "error": "raw upload failed"}
    st = L.convert(local_tar(tar), pre)
    t2 = time.time()
    for k in KEYS + ("game",):
        if k in ("lc7", "game") and not os.path.exists(f"{pre}.{k}.npy"):   # lc7: V7 tars only; game: V6 tars only
            continue
        if not az(f"{pre}.{k}.npy", f"{base}/lc7pack/{run}/{stem}.{k}.npy?{sas}"):
            return {"tar": name, "error": f"pack upload failed ({k})"}
    st.update(tar=name, bytes=size, s_download=round(t1 - t0, 1), s_convert=round(t2 - t1, 1), s_total=round(time.time() - t0, 1))
    open(pre + ".done", "w").write(json.dumps(st))
    if not az(pre + ".done", f"{base}/lc7pack/{run}/{stem}.done?{sas}"):
        return {"tar": name, "error": "marker upload failed"}
    for f in [tar, pre + ".done"] + [f"{pre}.{k}.npy" for k in KEYS + ("game",)]:
        if os.path.exists(f):
            os.remove(f)
    return st


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry" in sys.argv
    run, part, nparts = args[0], int(args[1]), int(args[2])
    procs = int(args[3]) if len(args) > 3 else max(1, os.cpu_count() - 2)
    newest = int(args[4]) if len(args) > 4 else 0
    tars = L.list_tars(run, years=("2025", "2026") if newest else ("2026",), min_bytes=1 << 20)
    if newest:
        tars = sorted(tars)[-newest:]
    mine = [t for i, t in enumerate(tars) if i % nparts == part]
    done = {os.path.basename(n)[:-5] for n in (blob_names(f"lc7pack/{run}/") if not dry else set()) if n.endswith(".done")}
    todo = [(run, n, s) for n, s in mine if n[:-4] not in done]
    print(f"{run}: {len(tars)} tars ({sum(s for _, s in tars) / 1e9:.1f} GB); part {part}/{nparts}: {len(mine)}, "
          f"{len(mine) - len(todo)} done already, {len(todo)} to do, {procs} at a time", flush=True)
    if dry:
        for j in todo[:5]:
            print("  ", j)
        return
    os.makedirs(LOCAL, exist_ok=True)
    t0 = time.time()
    res = []
    with Pool(min(procs, max(1, len(todo)))) as pool:
        for st in pool.imap_unordered(one, todo):
            res.append(st)
            print(f"[{time.time() - t0:6.0f}s] {len(res)}/{len(todo)} {json.dumps(st)[:300]}", flush=True)
    ok = [r for r in res if "error" not in r]
    summ = {"run": run, "part": part, "nparts": nparts, "tars": len(mine), "converted_now": len(ok),
            "errors": [r for r in res if "error" in r], "seconds": round(time.time() - t0),
            **{k: sum(r.get(k, 0) for r in ok) for k in ("records", "positions", "moves", "invalid", "bad_chunks", "chunks")},
            "per_tar": ok}
    base, sas = blob()
    out = os.path.join(LOCAL, f"lc7_{run}_p{part}.json")
    json.dump(summ, open(out, "w"), indent=1)
    az(out, f"{base}/results/v6/lc7_{run}_p{part}.json?{sas}")
    print({k: v for k, v in summ.items() if k != "per_tar"}, flush=True)
    if summ["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

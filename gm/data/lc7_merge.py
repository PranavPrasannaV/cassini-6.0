"""Merge the per-tar V7 packs (blob lc7pack/RUN/, lc0_v7_build.py) into one training pack.

    python lc7_merge.py NAME SPEC [--val] [--reserved infra/reserved_openings.json] [--seed 0] [--work /mnt/lc7m]
                        [--local DIR] [--no-upload]

SPEC is a comma list RUN[:K]: every converted tar of RUN (its STEM.done marker is in blob), or K of them drawn with
--seed; an item -NAME leaves out every tar of the earlier pack lc7merged/NAME (its NAME.json stems; --local: DIR/NAME.json),
applied before the K draws. The last VAL_TARS tars of each run (by name, of all its tars, converted or not) are held out: never in a train
pack; --val builds NAME_val from exactly those instead. Games that pass through the final position of a reserved
final-match opening (the 16 book plies of 8moves_v3 openings 1-100) are dropped whole. The pack goes
to blob lc7merged/NAME.{boards,offsets,moves,win,pol,lc0,lc7}.npy with NAME.json (stems, counts, drops) uploaded last;
train.py reads it with --lc0 /mnt/data/lc7m_NAME. --local DIR reads the parts from DIR/RUN/ instead of blob (tests).
"""
import argparse, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import lc0_v6 as L  # noqa: E402

KEYS = ("boards", "offsets", "moves", "win", "pol", "lc0", "lc7")
BASE = KEYS[:6]          # 2026-10-28: + "lc7" (V7 records) or + "game" (V6 records, lc0_v6.py), one kind per pack
AZ = "/mnt/bin/azcopy"
VAL_TARS = 2
TOTAL = {"k2hybrid-bt4tf13g-v7op1": 172, "cleanvisits-bt4tf13g-v7op1": 224}   # tars per run (lc0_v7_build.py)


def blob():
    return open(os.path.expanduser("~/.gm_url")).read().strip().split("?", 1)


def az(src, dst):
    return subprocess.run([AZ, "copy", src, dst, "--log-level", "ERROR"], capture_output=True, text=True).returncode == 0


def blob_names(prefix):
    base, sas = blob()
    r = subprocess.run([AZ, "list", f"{base}/{prefix}?{sas}"], capture_output=True, text=True)
    # "name; Content Length: ..." (older azcopy: "INFO: name; ..."), as in chessbench_map.listing
    return {l.split("INFO: ", 1)[-1].split(";")[0].strip() for l in r.stdout.splitlines() if "Content Length" in l}


def stems_of(names):
    """converted stems: a .done marker and all seven arrays (the base six + lc7, or + game for V6 records)"""
    have = {}
    for n in names:
        for k in KEYS + ("game",):
            if n.endswith(f".{k}.npy"):
                have.setdefault(n[:-len(k) - 5], set()).add(k)
    ok = (set(KEYS), set(BASE) | {"game"})
    return sorted(s[:-5] for s in names if s.endswith(".done") and have.get(s[:-5], set()) in ok)


def held_out(run, stems, local=False):
    """the last VAL_TARS tar stems of the run by name, of the corpus's full listing (lczero's server, as
    lc0_v7_build.py lists it); --local (tests): of the stems present"""
    if local:
        allst = sorted(stems)
    else:
        allst = sorted(n[:-4] for n, _ in L.list_tars(run, years=("2026",), min_bytes=1 << 20))
        assert run not in TOTAL or len(allst) == TOTAL[run], (run, len(allst))
    return set(allst[-VAL_TARS:])


def reserved_keys(path):
    import chess
    from chessbench_map import board_key
    out = set()
    for line in json.load(open(path))["openings"]:
        b = chess.Board()
        for u in line:
            b.push_uci(u)
        out.add(bytes(board_key(b.fen()))[:34])         # rule50 dropped: a transposition still counts
    return out


def filter_pack(pre, keep, out, extra="lc7"):
    """the pack at pre minus the positions where keep is False (all seven files; extra = lc7 or game)"""
    A = {k: np.load(f"{pre}.{k}.npy", mmap_mode="r") for k in BASE + (extra,)}
    off = np.asarray(A["offsets"])
    cnt = np.diff(off)
    mk = np.repeat(keep, cnt)
    np.save(f"{out}.boards.npy", np.asarray(A["boards"])[keep])
    np.save(f"{out}.offsets.npy", np.r_[0, np.cumsum(cnt[keep])].astype(off.dtype))
    for k in ("moves", "win", "pol"):
        np.save(f"{out}.{k}.npy", np.asarray(A[k])[mk])
    for k in ("lc0", extra):
        np.save(f"{out}.{k}.npy", np.asarray(A[k])[keep])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name"); p.add_argument("spec")
    p.add_argument("--val", action="store_true")
    p.add_argument("--reserved", default=os.path.join(HERE, "..", "infra", "reserved_openings.json"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--work", default="/mnt/lc7m")
    p.add_argument("--local", default="")
    p.add_argument("--no-upload", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    name = a.name + ("_val" if a.val else "")
    os.makedirs(os.path.join(a.work, "parts"), exist_ok=True)
    rk = reserved_keys(a.reserved)
    rng = np.random.default_rng(a.seed)
    chosen = []
    excl = set()
    kinds = set()
    for item in a.spec.split(","):
        if item.startswith("-"):
            prev = item[1:]
            if a.local:
                js = json.load(open(os.path.join(a.local, f"{prev}.json")))
            else:
                base, sas = blob()
                f = os.path.join(a.work, f"excl_{prev}.json")
                assert az(f"{base}/lc7merged/{prev}.json?{sas}", f), f"lc7merged/{prev}.json"
                js = json.load(open(f))
            excl |= set(js["stems"])
            print(f"excluding {len(js['stems'])} tars of {prev}", flush=True)
    for item in a.spec.split(","):
        if item.startswith("-"):
            continue
        run, _, k = item.partition(":")
        if a.local:
            names = set(os.listdir(os.path.join(a.local, run)))
        else:
            names = {n.split("/")[-1] for n in blob_names(f"lc7pack/{run}/")}
        stems = stems_of(names)
        kinds |= {"lc7" if f"{s}.lc7.npy" in names else "game" for s in stems}
        ho = held_out(run, stems, bool(a.local))
        pool = sorted(s for s in stems if (s in ho) == a.val and f"{run}/{s}" not in excl)
        if a.val:
            assert len(pool) == len(ho), f"{run}: held-out tars not all converted ({sorted(ho - set(pool))})"
        if k and not a.val:
            assert int(k) <= len(pool), f"{run}: {k} tars asked, {len(pool)} converted outside the held-out ones"
            pool = sorted(rng.choice(pool, int(k), replace=False).tolist())
        chosen += [(run, s) for s in pool]
        print(f"{run}: {len(stems)} converted, held out {sorted(ho)}, using {len(pool)}", flush=True)
    assert len(kinds) <= 1, f"V6 and V7 record packs in one merge: {sorted(kinds)}"
    extra = kinds.pop() if kinds else "lc7"
    keys = BASE + (extra,)
    st = {"name": name, "spec": a.spec, "val": a.val, "seed": a.seed, "stems": [f"{r}/{s}" for r, s in chosen],
          "positions": 0, "games": 0, "dropped_games": 0, "dropped_positions": 0, "reserved_hits": []}
    prefixes = []
    for run, s in chosen:
        d = os.path.join(a.work, "parts", run); os.makedirs(d, exist_ok=True)
        pre = os.path.join(d, s)
        for k in keys:
            f = f"{pre}.{k}.npy"
            if os.path.exists(f):
                continue
            if a.local:
                shutil.copy(os.path.join(a.local, run, f"{s}.{k}.npy"), f + ".tmp")
            else:
                base, sas = blob()
                assert az(f"{base}/lc7pack/{run}/{s}.{k}.npy?{sas}", f + ".tmp"), f"lc7pack/{run}/{s}.{k}.npy"
            os.replace(f + ".tmp", f)
        b = np.load(f"{pre}.boards.npy", mmap_mode="r")
        g = np.asarray(np.load(f"{pre}.lc7.npy", mmap_mode="r")["game"] if extra == "lc7"
                       else np.load(f"{pre}.game.npy", mmap_mode="r"))
        hit = np.fromiter((bytes(x[:34]) in rk for x in np.asarray(b)), bool, len(b))
        st["games"] += len(np.unique(g))
        if hit.any():
            bad = np.unique(g[hit])
            keep = ~np.isin(g, bad)
            st["dropped_games"] += len(bad); st["dropped_positions"] += int((~keep).sum())
            st["reserved_hits"].append({"stem": f"{run}/{s}", "games": len(bad), "positions": int((~keep).sum())})
            filter_pack(pre, keep, pre + "_f", extra)
            pre = pre + "_f"
        prefixes.append(pre)
        st["positions"] += len(np.load(f"{pre}.boards.npy", mmap_mode="r"))
    out = os.path.join(a.work, f"lc7m_{name}")
    st["moves"] = int(L.merge(prefixes, out))
    n = len(np.load(f"{out}.boards.npy", mmap_mode="r"))
    assert n == st["positions"], (n, st["positions"])
    st["kind"] = extra
    if extra == "lc7":
        l7 = np.load(f"{out}.lc7.npy", mmap_mode="r")
        st["q_st_finite"] = float(np.isfinite(np.asarray(l7["q_st"][:1 << 22])).mean())
        st["opp_reply"] = float((np.asarray(l7["opp_code"][:1 << 22]) != 0xFFFF).mean())
    st["seconds"] = round(time.time() - t0)
    json.dump(st, open(f"{out}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in st.items() if k != "stems"}), flush=True)
    if not a.no_upload:
        base, sas = blob()
        for k in keys:
            assert az(f"{out}.{k}.npy", f"{base}/lc7merged/{name}.{k}.npy?{sas}"), k
        assert az(f"{out}.json", f"{base}/lc7merged/{name}.json?{sas}")
        print(f"uploaded lc7merged/{name}.*", flush=True)


if __name__ == "__main__":
    main()

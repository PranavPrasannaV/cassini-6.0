"""Merge several c4_pack.py packs into one pack for train.py --lc0b PREFIX (it takes one).

    python c4_merge.py OUT_PREFIX IN_PREFIX [IN_PREFIX ...]

Concatenates the per-position arrays (boards, lc0) and the per-move arrays (moves, win, pol, qall, qmask) and rebases
the offsets. A board (data/chessbench_map.board_key, 35 bytes) already taken from an earlier input is dropped, so list
the input whose labels should win first. Writes OUT.json with each input's counts, the duplicates dropped and the
totals.
"""
import json, sys

import numpy as np

PER_POS = ("boards", "lc0")
PER_MOVE = ("moves", "win", "pol", "qall", "qmask")


def load(prefix):
    a = {k: np.load(f"{prefix}.{k}.npy") for k in PER_POS + PER_MOVE + ("offsets",)}
    n, off = len(a["boards"]), a["offsets"]
    assert off.shape == (n + 1,) and off[0] == 0 and np.all(np.diff(off) > 0), prefix
    assert len(a["lc0"]) == n and all(len(a[k]) == off[-1] for k in PER_MOVE), prefix
    return a


def merge(out, ins):
    seen, st = set(), {"inputs": [], "dup": 0}
    parts = {k: [] for k in PER_POS + PER_MOVE}
    offs, base = [np.zeros(1, np.int64)], 0
    dt = None
    for p in ins:
        a = load(p)
        dt = dt or {k: a[k].dtype for k in a}
        assert all(a[k].dtype == dt[k] for k in a), p
        keep = []
        for i, b in enumerate(a["boards"]):
            key = b.tobytes()
            if key in seen:
                continue
            seen.add(key); keep.append(i)
        keep = np.array(keep, np.int64)
        assert len(keep), f"{p}: every board already taken"
        lo, hi = a["offsets"][keep], a["offsets"][keep + 1]
        cnt = hi - lo
        flat = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
        for k in PER_POS:
            parts[k].append(a[k][keep])
        for k in PER_MOVE:
            parts[k].append(a[k][flat])
        offs.append(base + np.cumsum(cnt))
        base += int(cnt.sum())
        st["inputs"].append({"prefix": p, "positions": int(len(a["boards"])), "kept": int(len(keep)),
                             "moves_kept": int(cnt.sum())})
        st["dup"] += int(len(a["boards"]) - len(keep))
    for k in PER_POS + PER_MOVE:
        np.save(f"{out}.{k}.npy", np.concatenate(parts[k]))
    np.save(f"{out}.offsets.npy", np.concatenate(offs).astype(np.int64))
    st["positions"] = sum(x["kept"] for x in st["inputs"]); st["moves"] = base
    load(out)                                                  # the merged pack passes the same checks
    return st


if __name__ == "__main__":
    out, ins = sys.argv[1], sys.argv[2:]
    assert ins, "usage: c4_merge.py OUT_PREFIX IN_PREFIX [IN_PREFIX ...]"
    st = merge(out, ins)
    json.dump(st, open(out + ".json", "w"), indent=1)
    print("C4 MERGE", json.dumps(st), flush=True)

"""Check data/t1_pack.py -> Lc0Loader, CPU only.

Synthetic lc0label lines (random positions, both sides to move, random visits and Q) go through
data/t1_pack.py, then Lc0Loader: every visited move must carry its own Q target and nothing else
may; the policy must be the visit share; a pack without qall/qmask must give Q targets on the
best and played moves only.
"""
import json, os, random, shutil, sys, tempfile

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from loader import Lc0Loader, move_index  # noqa: E402
from t1_pack import convert  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402


def labels(n, rng):
    out = []
    while len(out) < n:
        b = chess.Board(); moves = []
        for _ in range(rng.randrange(0, 60)):
            lm = list(b.legal_moves)
            if not lm or b.is_game_over():
                break
            m = rng.choice(lm); moves.append(m.uci()); b.push(m)
        lm = [m.uci() for m in b.legal_moves]
        if len(lm) < 2 or b.is_game_over():
            continue
        vis = rng.sample(lm, rng.randrange(1, len(lm) + 1))
        nn = {u: rng.randrange(1, 500) for u in vis}
        q = {u: round(rng.uniform(-1, 1), 5) for u in vis}
        w, d = rng.uniform(0, 0.6), rng.uniform(0, 0.4)
        out.append({"g": "t", "k": len(moves), "moves": moves, "next": rng.choice(lm), "n": nn, "q": q,
                    "p": {}, "wdl": [w, d, 1 - w - d], "m": 40.0, "nodes": sum(nn.values()),
                    "_fen": b.fen(), "_lm": lm})
    return out


def batch_all(prefix, n, **kw):
    ld = Lc0Loader(prefix, n, torch.device("cpu"), prefetch=1, **kw)
    # one batch = every position, in sorted order (the producer sorts the permutation slice)
    b = next(ld); ld.close()
    return b


def main():
    rng = random.Random(7)
    recs = labels(48, rng)
    tmp = tempfile.mkdtemp()
    try:
        lab = os.path.join(tmp, "l.jsonl")
        with open(lab, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        prefix = os.path.join(tmp, "t1")
        st = convert([lab], prefix)
        assert st["positions"] == len(recs), st
        b = batch_all(prefix, len(recs))
        n_q = 0
        for i, r in enumerate(recs):
            black = not chess.Board(r["_fen"]).turn
            blk = torch.tensor([black])
            legal_idx = {u: int(move_index(torch.tensor([move_code(u)]), blk)) for u in r["_lm"]}
            assert int(b["legal"][i].sum()) == len(r["_lm"]), i
            assert set(torch.nonzero(b["legal"][i]).flatten().tolist()) == set(legal_idx.values()), i
            tot = sum(r["n"].values())
            for u, k in legal_idx.items():
                assert abs(float(b["pol"][i, k]) - r["n"].get(u, 0) / tot) < 1e-4, (i, u)
                if u in r["q"]:
                    assert bool(b["qmask"][i, k]), (i, u)
                    assert abs(float(b["win"][i, k]) - (1 + r["q"][u]) / 2) < 2e-5, (i, u)
                    n_q += 1
                else:
                    assert not bool(b["qmask"][i, k]), (i, u)
            assert int(b["qmask"][i].sum()) == len(r["q"]), i
            vt = 0.75 * (1 + r["wdl"][0] - r["wdl"][2]) / 2 + 0.25 * (1 + r["wdl"][0] - r["wdl"][2]) / 2
            assert abs(float(b["vt"][i]) - vt) < 1e-5, i
        print(f"T1 pack: {len(recs)} positions, {n_q} per-move Q targets, all match")
        # qmin: Q targets only where the move holds >= qmin of the root visits; nothing else moves
        b0 = batch_all(prefix, len(recs))
        for qmin in (0.05, 0.2):
            bq = batch_all(prefix, len(recs), qmin=qmin)
            n_kept = 0
            for i, r in enumerate(recs):
                blk = torch.tensor([not chess.Board(r["_fen"]).turn]); tot = sum(r["n"].values())
                want = {int(move_index(torch.tensor([move_code(u)]), blk)) for u in r["q"]
                        if r["n"].get(u, 0) / tot >= qmin}
                on = set(torch.nonzero(bq["qmask"][i]).flatten().tolist())
                assert on == want, (qmin, i, on, want)
                n_kept += len(on)
            for k in ("pol", "win", "vt", "legal", "mlt"):
                assert torch.equal(bq[k], b0[k]), (qmin, k)
            assert n_kept < n_q
            print(f"qmin {qmin}: {n_kept} of {n_q} Q targets kept (share >= {qmin}), other targets identical")
        # the same pack without the per-move arrays: Lc0 targets on the best and played moves only
        old = os.path.join(tmp, "old")              # a copy: Windows keeps mmapped files locked
        for k in ("boards", "offsets", "moves", "win", "pol", "lc0"):
            shutil.copy(f"{prefix}.{k}.npy", f"{old}.{k}.npy")
        b = batch_all(old, len(recs))
        for i, r in enumerate(recs):
            blk = torch.tensor([not chess.Board(r["_fen"]).turn])
            best = max(r["n"], key=r["n"].get)
            ki = {u: int(move_index(torch.tensor([move_code(u)]), blk)) for u in (best, r["next"])}
            on = set(torch.nonzero(b["qmask"][i]).flatten().tolist())
            assert on == set(ki.values()), (i, on, ki)
            assert abs(float(b["win"][i, ki[best]]) - (1 + r["q"][best]) / 2) < 1e-5, i
            if r["next"] != best:
                want = r["q"].get(r["next"], r["wdl"][0] - r["wdl"][2])
                assert abs(float(b["win"][i, ki[r["next"]]]) - (1 + want) / 2) < 1e-5, i
        print("pack without qall/qmask: old best/played targets, unchanged")
        print("ALL OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

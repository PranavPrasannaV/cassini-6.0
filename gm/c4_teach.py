"""Re-base a C4 pack's Stockfish targets on the current net's own outputs.

Stockfish corrects the net where they disagree, and the net's outputs anchor everything else.

    python c4_teach.py IN_PREFIX OUT_PREFIX --ckpt CK.pt [--lam 0.5] [--tau 0.1] [--delta 0.05] [--level]
        [--batch 512] [--device cuda]

The c4_pack.py targets on their own are (a) a policy softmax((es - max es) / 0.03) over the 8-11 labelled candidates
only, zero on every other legal move (PUCT's priors), and (b) Q targets on the candidates only, on Stockfish's
calibrated scale, while the search's leaf value is the max of the Q head over all moves. Here, per position (CK = the
net being fine-tuned; no search):
  pol    lam * p_net + (1 - lam) * softmax((es - max es) / tau) over the candidates
         (p_net = the net's policy over all legal moves)
  qall   the net's own sigmoid Q on every legal move, replaced by Stockfish's es on a candidate where
         |es - q_net| > delta
  qmask  every legal move (the anchor keeps unlabelled moves where the net had them)
--level: before both uses, shift each position's es by mean(q_net) - mean(es) over its candidates (clipped to [0, 1]),
so Stockfish corrects the order of the moves, not the position's level (the policy part is shift-invariant up to the
clip). Stockfish's es tends to sit a few hundredths below the net's Q.
boards / offsets / moves / win / lc0 are copied unchanged (the value head's root_q stays Stockfish's). OUT.json: the
counts and diagnostics (overrides, the mean es - q_net on the candidates = the level gap, agreement of the net's top
move with Stockfish's best, policy entropies before / after).
"""
import argparse, json, math, os, shutil, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from loader import decode, move_index  # noqa: E402

COPY = ("boards", "offsets", "moves", "win", "lc0")


@torch.no_grad()
def net_outputs(model, boards, offsets, moves, dev, batch=512):
    """Per-move policy probability (softmax over each position's legal moves) and sigmoid Q of the net.

    In the pack's move order: each position's legal moves in python-chess order, as uci_gm.evaluate."""
    N = len(boards)
    P = np.empty(len(moves), np.float32)
    Q = np.empty(len(moves), np.float32)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        lo, hi = int(offsets[s]), int(offsets[e])
        cnt = np.diff(offsets[s:e + 1]).astype(np.int64)
        rows_t = torch.from_numpy(np.repeat(np.arange(e - s, dtype=np.int64), cnt)).to(dev)
        codes_t = torch.from_numpy(np.asarray(moves[lo:hi], dtype=np.int32)).to(dev)
        keys_t = torch.from_numpy(np.ascontiguousarray(boards[s:e])).to(dev)
        pieces, glob, ep_sq, _, _ = decode(keys_t, rows_t, codes_t, torch.zeros_like(codes_t))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pl, ql, _ = model(pieces, glob, ep_sq)
        black = glob[:, 14].bool()
        idx = move_index(codes_t.long(), black[rows_t])
        lg = pl[rows_t, idx].float()
        m = torch.full((e - s,), -math.inf, device=dev).scatter_reduce(0, rows_t, lg, "amax")
        ex = torch.exp(lg - m[rows_t])
        z = torch.zeros(e - s, device=dev).index_add(0, rows_t, ex)
        P[lo:hi] = (ex / z[rows_t]).cpu().numpy()
        Q[lo:hi] = torch.sigmoid(ql[rows_t, idx].float()).cpu().numpy()
    return P, Q


def blend(offsets, pol, qall, qmask, lc0, P, Q, lam, tau, delta, level=False):
    """The new per-move pol / qall / qmask (float64 / float64 / uint8) and the diagnostics."""
    N, M = len(offsets) - 1, len(P)
    cnt = np.diff(offsets).astype(np.int64)
    pos = np.repeat(np.arange(N), cnt)
    starts = offsets[:-1].astype(np.int64)
    cand = qmask.astype(bool)
    es = qall.astype(np.float64) / 65535.0
    assert np.all(np.add.reduceat(cand.astype(np.int64), starts) > 0), "a position without a labelled candidate"
    shift = np.zeros(N)
    if level:
        nc = np.add.reduceat(cand.astype(np.float64), starts)
        shift = (np.add.reduceat(np.where(cand, Q.astype(np.float64), 0.0), starts) - np.add.reduceat(np.where(cand, es, 0.0), starts)) / nc
        es = np.clip(es + shift[pos], 0.0, 1.0)
    top = np.maximum.reduceat(np.where(cand, es, -np.inf), starts)
    ex = np.where(cand, np.exp((es - top[pos]) / tau), 0.0)
    psf = ex / np.add.reduceat(ex, starts)[pos]
    Pn = P.astype(np.float64)
    Pn = Pn / np.add.reduceat(Pn, starts)[pos]
    pol_new = lam * Pn + (1.0 - lam) * psf
    q_net = Q.astype(np.float64)
    over = cand & (np.abs(es - q_net) > delta)
    q_new = np.where(over, es, q_net)
    # diagnostics
    gap = (es - q_net)[cand]
    old = pol.astype(np.float64) / 65535.0
    old = old / np.maximum(np.add.reduceat(old, starts)[pos], 1e-12)

    def ent(p):
        return float(np.mean(-np.add.reduceat(np.where(p > 0, p * np.log(np.maximum(p, 1e-30)), 0.0), starts)))
    first = np.maximum.reduceat(Pn, starts)
    net_best = np.zeros(N, np.int64)
    is_max = Pn >= first[pos]
    net_best[pos[is_max][::-1]] = np.flatnonzero(is_max)[::-1]          # the first maximum of each position
    # Stockfish's best = lc0 best_code; compare via the move code at the net's best index
    st = {"positions": int(N), "moves": int(M), "cands": int(cand.sum()), "lam": lam, "tau": tau, "delta": delta, "level": bool(level),
          "mean_level_shift": round(float(shift.mean()), 4),
          "overrides": int(over.sum()), "override_share_of_cands": round(float(over.sum() / max(cand.sum(), 1)), 4),
          "mean_es_minus_qnet_cands": round(float(gap.mean()), 4), "mean_abs_gap_cands": round(float(np.abs(gap).mean()), 4),
          "entropy_old_pol": round(ent(old), 4), "entropy_new_pol": round(ent(pol_new), 4), "entropy_net_pol": round(ent(Pn), 4)}
    return pol_new, q_new, np.ones(M, np.uint8), net_best, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--level", action="store_true")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    assert 0.0 <= a.lam <= 1.0 and a.tau > 0 and a.delta >= 0
    from uci_gm import load
    A = {k: np.load(f"{a.inp}.{k}.npy") for k in COPY + ("pol", "qall", "qmask")}
    off = A["offsets"]
    assert off[0] == 0 and off[-1] == len(A["moves"]) == len(A["pol"]) == len(A["qall"]) == len(A["qmask"])
    dev = torch.device(a.device)
    t0 = time.time()
    model = load(a.ckpt, dev)
    P, Q = net_outputs(model, A["boards"], off, A["moves"], dev, a.batch)
    t1 = time.time()
    pol_new, q_new, qm_new, net_best, st = blend(off, A["pol"], A["qall"], A["qmask"], A["lc0"], P, Q, a.lam, a.tau, a.delta, a.level)
    st["net_top1_eq_sf_best"] = round(float(np.mean(A["moves"][net_best] == A["lc0"]["best_code"])), 4)
    st.update(ckpt=os.path.basename(a.ckpt), src=os.path.basename(a.inp), net_secs=round(t1 - t0, 1))
    for k in COPY:
        shutil.copy(f"{a.inp}.{k}.npy", f"{a.out}.{k}.npy")
    np.save(f"{a.out}.pol.npy", np.round(np.clip(pol_new, 0, 1) * 65535).astype(np.uint16))
    np.save(f"{a.out}.qall.npy", np.round(np.clip(q_new, 0, 1) * 65535).astype(np.uint16))
    np.save(f"{a.out}.qmask.npy", qm_new)
    json.dump(st, open(a.out + ".json", "w"), indent=1)
    print("C4 TEACH", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()

"""A data/t1_pack.py pack (positions from Cassini's games, each labelled by a BT4 800-node search) ->
world-model line shards (wm_gen.py layout) whose targets come from the search, not the evaluator, so a
world model trained on them can carry search-level values at O(1) step cost.

A line = an anchor position and the next <= PLIES game moves, cut from consecutive pack positions of
one game (consecutive = the earlier board plus its played move gives the later board). Targets:
  vbins  HL-Gauss (0.75 bin) of BT4's root expected score (1 + root_q) / 2, * 255
  lp     log of BT4's visit share per legal move (+1e-6): softmax(lp) = the visit distribution
  lq     logit of BT4's search Q (expected score) per visited move; lqm = 1 there, 0 elsewhere
         (wm_train.py trains Q only where lqm is set when a line set carries it)
Games are split train / val by a hash of their first board key (--val-every N: 1 game in N).

    python t1_lines.py PREFIX OUT_DIR [--plies 16] [--stride 2] [--lines 2048] [--val-every 20]
-> OUT_DIR/train/t000_sNNNNN.npz and OUT_DIR/val/t999_sNNNNN.npz
"""
import argparse, hashlib, os, sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from chessbench_map import board_key  # noqa: E402
from validate_grouped import fen_of  # noqa: E402

F_CHECK = 1
VALUE_BINS = 64


def uci_of(code):
    f, t, p = code & 63, (code >> 6) & 63, code >> 12
    return chess.square_name(f) + chess.square_name(t) + ("", "n", "b", "r", "q")[p]


def hl_bins(v, sigma=0.75, bins=VALUE_BINS):
    """(N,) expected scores in [0, 1] -> (N, bins) uint8 HL-Gauss histograms * 255 (model.hl_gauss_target)."""
    import torch
    edges = torch.linspace(0, 1, bins + 1, dtype=torch.float64)
    s = sigma / bins
    x = torch.as_tensor(np.asarray(v, np.float64)).unsqueeze(1)
    cdf = 0.5 * (1 + torch.erf((edges.unsqueeze(0) - x) / (s * 2 ** 0.5)))
    p = cdf[:, 1:] - cdf[:, :-1]
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
    return torch.round(p * 255).clamp(0, 255).to(torch.uint8).numpy()


def games(prefix):
    """-> list of (start, end) position ranges, each one game's consecutive positions."""
    boards = np.load(prefix + ".boards.npy", mmap_mode="r")
    lc = np.load(prefix + ".lc0.npy", mmap_mode="r")
    played = np.asarray(lc["played_code"]).astype(np.int64)
    out, s = [], 0
    for i in range(len(boards) - 1):
        b = chess.Board(fen_of(bytes(boards[i])))
        ok = False
        try:
            b.push_uci(uci_of(int(played[i])))
            ok = board_key(b.fen()) == bytes(boards[i + 1])
        except ValueError:
            pass
        if not ok:
            out.append((s, i + 1)); s = i + 1
    out.append((s, len(boards)))
    return out


def convert(prefix, out_dir, plies=16, stride=2, n_lines=2048, val_every=20, min_len=2):
    A = {k: np.load(f"{prefix}.{k}.npy", mmap_mode="r") for k in ("boards", "offsets", "moves", "pol", "qall", "qmask")}
    lc = np.load(prefix + ".lc0.npy", mmap_mode="r")
    played = np.asarray(lc["played_code"]).astype(np.uint16)
    boards = np.asarray(A["boards"])
    off = np.asarray(A["offsets"]).astype(np.int64)
    nleg_all = np.diff(off)
    assert nleg_all.max() < 256
    # per position / per legal entry, once: a line's entries are one contiguous slice, since its
    # positions are consecutive in the pack
    chk = np.array([chess.Board(fen_of(bytes(b))).is_check() for b in boards], np.uint8) * F_CHECK
    lp_all = np.log(np.asarray(A["pol"], np.float64) / 65535.0 + 1e-6).astype(np.float16)
    q = (np.asarray(A["qall"], np.float64) / 65535.0).clip(1e-4, 1 - 1e-4)
    lq_all = np.log(q / (1 - q)).astype(np.float16)
    lqm_all = np.asarray(A["qmask"], np.uint8)
    code_all = np.asarray(A["moves"], np.uint16)
    vb_all = hl_bins((1.0 + np.asarray(lc["root_q"], np.float64)) / 2.0)
    G = games(prefix)
    T = plies + 1
    windows = {"train": [], "val": []}
    for s, e in G:
        split = "val" if int(hashlib.md5(bytes(boards[s])).hexdigest(), 16) % val_every == 0 else "train"
        for a in range(s, e - min_len + 1, stride):
            windows[split].append((a, min(e, a + T)))
    stats = {"positions": len(boards), "games": len(G), "train_lines": len(windows["train"]),
             "val_lines": len(windows["val"]), "qmask_share": float(lqm_all.mean())}
    for split, W in windows.items():
        d = os.path.join(out_dir, split); os.makedirs(d, exist_ok=True)
        proc = 999 if split == "val" else 0
        for sh, w0 in enumerate(range(0, len(W), n_lines)):
            part = W[w0:w0 + n_lines]
            n = len(part)
            keys = np.zeros((n, T, 35), np.uint8); moves = np.zeros((n, plies), np.uint16)
            length = np.zeros(n, np.uint8); flags = np.zeros((n, T), np.uint8)
            vbins = np.zeros((n, T, VALUE_BINS), np.uint8); nleg = np.zeros((n, T), np.uint8)
            sl = []
            for i, (a, b) in enumerate(part):
                L = b - a
                length[i] = L
                keys[i, :L] = boards[a:b]
                moves[i, :L - 1] = played[a:b - 1]
                vbins[i, :L] = vb_all[a:b]
                nleg[i, :L] = nleg_all[a:b]
                flags[i, :L] = chk[a:b]
                sl.append(slice(off[a], off[b]))
            cat = lambda x: np.concatenate([x[z] for z in sl])
            np.savez(os.path.join(d, f"t{proc:03d}_s{sh:05d}.npz"), keys=keys, moves=moves, length=length,
                     flags=flags, vbins=vbins, nleg=nleg, lcode=cat(code_all), lq=cat(lq_all),
                     lp=cat(lp_all), lqm=cat(lqm_all),
                     teacher=np.array(["bt4-t1"]), root_idx=np.array([a for a, _ in part]))
        stats[f"{split}_shards"] = (len(W) + n_lines - 1) // n_lines
    print(stats)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix"); ap.add_argument("out")
    ap.add_argument("--plies", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--lines", type=int, default=2048)
    ap.add_argument("--val-every", type=int, default=20)
    a = ap.parse_args()
    convert(a.prefix, a.out, a.plies, a.stride, a.lines, a.val_every)


if __name__ == "__main__":
    main()

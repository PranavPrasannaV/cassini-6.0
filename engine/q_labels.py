"""
Quiescence value labels for self-play dynamics lines.

The frozen evaluator's static value registers a tactic only once it is
played, so its label is soft at the moment of the mistake. Here each node's
label is the 1-ply forcing resolution instead: the better of stand-pat and
the best capture or check reply, the same rule as mars_search._quiescence.

Only self-play directories are labelled; the base corpus's PV nodes are
quiet already. Bare-regime positions should have been dropped by the merge;
any that remain get qmask=0.

Output: qvalue.npy (N, T) float32 and qmask.npy (N, T) uint8, aligned to the
dataset's step semantics (step i = position after window move i). The trainer
uses qvalue in place of the teacher's static label where qmask=1.

Usage (GPU): python3 -u q_labels.py --dir ~/selfplay_dyn2 [--limit 100]
Resumable: works in chunks and keeps a cursor file, so a rerun continues.
The final arrays are written at the end.
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoding import encoder
from self_play import load_model
from mars_search import _bare_regime

Q_MAX = 8          # same as MARS(q_max=8) in mars_search
MAX_PV = 8


@torch.no_grad()
def batch_values(model, boards, device, sub=512):
    """Side-to-move values from the frozen evaluator, batched. Terminal boards
    get exact values, since the net never saw finished games."""
    vals = np.zeros(len(boards), dtype=np.float32)
    need, idxs = [], []
    for i, b in enumerate(boards):
        o = b.outcome(claim_draw=True)
        if o is not None:
            vals[i] = 0.0 if o.winner is None else \
                (1.0 if o.winner == b.turn else -1.0)
        else:
            need.append(b); idxs.append(i)
    for s in range(0, len(need), sub):
        chunk = need[s:s + sub]
        encs = [encoder.encode_board(b.copy(stack=False)) for b in chunk]
        L = max(len(e) for e in encs)
        x = np.zeros((len(encs), L), dtype=np.int64)
        for j, e in enumerate(encs):
            x[j, :len(e)] = e
        wdl = model(torch.from_numpy(x).to(device),
                    return_dict=True)["wdl"].float().cpu().numpy()
        for j, i in enumerate(idxs[s:s + sub]):
            vals[i] = float(wdl[j, 0] - wdl[j, 2])
    return vals


def forcing_moves(board):
    return [m for m in board.legal_moves
            if board.is_capture(m) or board.gives_check(m)][:Q_MAX]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--eval", default="chess_mamba.pt")
    ap.add_argument("--eval-config", default="chess_mamba_config.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk", type=int, default=2000, help="lines per chunk")
    ap.add_argument("--limit", type=int, default=0, help="debug: only N lines")
    args = ap.parse_args()
    args.dir = os.path.expanduser(args.dir)

    torch.set_grad_enabled(False)
    model, _ = load_model(args.eval, config_path=args.eval_config,
                          device=args.device)
    model.eval()

    fens = json.load(open(os.path.join(args.dir, "start_fens.json")))
    pvs = json.load(open(os.path.join(args.dir, "pv_lines.json")))
    N = len(fens) if not args.limit else min(args.limit, len(fens))

    qv_path = os.path.join(args.dir, "qvalue.npy.part.npy")
    qm_path = os.path.join(args.dir, "qmask.npy.part.npy")
    cur_path = os.path.join(args.dir, "qlabels.cursor")
    if os.path.exists(cur_path):
        start = int(open(cur_path).read().strip())
        qval = np.load(qv_path); qmask = np.load(qm_path)
        print(f"[qlabels] resuming at line {start}/{N}", flush=True)
    else:
        start = 0
        qval = np.zeros((N, MAX_PV), dtype=np.float32)
        qmask = np.zeros((N, MAX_PV), dtype=np.uint8)

    t0 = time.time()
    for c0 in range(start, N, args.chunk):
        c1 = min(c0 + args.chunk, N)
        # replay the lines of this chunk to collect node boards
        nodes = []                     # (line, step, board)
        for li in range(c0, c1):
            b = chess.Board(fens[li])
            for si, u in enumerate(pvs[li][:MAX_PV]):
                mv = chess.Move.from_uci(u)
                if not b.is_legal(mv):
                    break
                b.push(mv)
                if _bare_regime(b):    # the merge should already have dropped these
                    break
                nodes.append((li, si, b.copy(stack=False)))
        # stand-pat values
        stands = batch_values(model, [n[2] for n in nodes], args.device)
        # forcing children of non-terminal nodes
        kids, owner = [], []
        for ni, (li, si, b) in enumerate(nodes):
            if b.outcome(claim_draw=True) is not None:
                continue               # terminal: stand already exact
            for m in forcing_moves(b):
                b.push(m)
                kids.append(b.copy(stack=False))
                owner.append(ni)
                b.pop()
        kvals = batch_values(model, kids, args.device) if kids else np.zeros(0)
        best_gain = np.full(len(nodes), -2.0, dtype=np.float32)
        for kv, ni in zip(kvals, owner):
            g = -float(kv)             # child value is opponent-frame
            if g > best_gain[ni]:
                best_gain[ni] = g
        for ni, (li, si, b) in enumerate(nodes):
            if b.outcome(claim_draw=True) is not None:
                q = stands[ni]         # exact terminal
            else:
                q = max(stands[ni], best_gain[ni]) if best_gain[ni] > -2.0 \
                    else stands[ni]    # no forcing replies -> stand-pat
            qval[li, si] = q
            qmask[li, si] = 1
        np.save(qv_path.replace(".npy.part.npy", ".npy.part"), qval)
        np.save(qm_path.replace(".npy.part.npy", ".npy.part"), qmask)
        open(cur_path, "w").write(str(c1))
        done = c1 - start
        rate = done / max(1e-9, time.time() - t0)
        print(f"[qlabels] {c1}/{N} lines | {len(nodes)} nodes "
              f"+ {len(kids)} children this chunk | "
              f"ETA {(N - c1) / max(rate, 1e-9) / 3600:.1f}h", flush=True)

    np.save(os.path.join(args.dir, "qvalue.npy"), qval[:N])
    np.save(os.path.join(args.dir, "qmask.npy"), qmask[:N])
    for p in (qv_path.replace(".npy.part.npy", ".npy.part") + ".npy",
              qm_path.replace(".npy.part.npy", ".npy.part") + ".npy", cur_path):
        if os.path.exists(p):
            os.remove(p)
    print(f"[qlabels] done: {N} lines labeled "
          f"({qmask[:N].sum():,} nodes)", flush=True)


if __name__ == "__main__":
    main()

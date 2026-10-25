"""Teacher-labelled lines for the world model (gm/world_model.py).

From random ChessBench positions (roots), play K-ply lines in lockstep batches and label
every position on them with the frozen MambaGM teacher: its policy and Q logits over the
legal moves and its value-bin distribution. Terminal positions (mate, stalemate, insufficient
material, 50 moves, repetition, exactly as MARS scores them) end a line with an exact value.

Moves along a line come from a mixture chosen per ply, so the world model sees the lines
MARS rollouts actually follow and the mistakes it must price:
  60% teacher policy at temperature 0.6 (the MARS rollout policy)
  15% teacher policy at temperature 1.0
  12% the teacher's best Q move
  13% constructed deviations: half a uniformly random legal move, half a random capture
      (correction data has to be constructed, not harvested)

Output: shards of LINES lines, one .npz each, in --out and (with --blob) in blob
wmlines/TAG/. Shard s of process p always uses roots and seeds derived from (p, s), so a
restarted process regenerates nothing that is already in blob and duplicates no roots.

    python wm_gen.py --ckpt CK --data /mnt/data/train --out /mnt/wm/TAG --proc 0 --shards 50
"""
import argparse, io, os, subprocess, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from model import MambaGM, GMConfig  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402
from validate_grouped import fen_of  # noqa: E402

F_CHECK, F_TERM, F_MATE = 1, 2, 4


def load_teacher(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GMConfig(**{**ck["cfg"], "use_triton_scan": device.type == "cuda", "grad_checkpoint": False})
    m = MambaGM(cfg); m.load_state_dict(ck["model"])
    return m.to(device).eval(), {"run": ck.get("args", {}).get("run", "?"), "step": ck.get("step", -1)}


@torch.no_grad()
def teacher_eval(model, keys, codes, device):
    """keys (N,35) uint8; codes: list of int arrays (legal move codes per board).
    -> per board (pol logits fp16, q logits fp16) over its legal moves, value bins (N,64) uint8."""
    N = len(keys)
    kt = torch.from_numpy(np.ascontiguousarray(keys)).to(device)
    pieces, glob, ep = decode_board(kt)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pl, ql, vl = model(pieces, glob, ep)
    cnt = np.array([len(c) for c in codes])
    rows = torch.from_numpy(np.repeat(np.arange(N), cnt)).to(device)
    flat = torch.from_numpy(np.concatenate(codes).astype(np.int64)).to(device)
    idx = move_index(flat, glob[:, 14].bool()[rows])
    pol = pl[rows, idx].float().cpu().numpy().astype(np.float16)
    q = ql[rows, idx].float().cpu().numpy().astype(np.float16)
    vb = vl.float().softmax(-1)
    vb = torch.round(vb * 255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    splits = np.cumsum(cnt)[:-1]
    return np.split(pol, splits), np.split(q, splits), vb


def pick(rng, pol, q, legal, board):
    r = rng.random()
    if r < 0.75:
        t = 0.6 if r < 0.60 else 1.0
        z = pol.astype(np.float64) / t
        p = np.exp(z - z.max()); p /= p.sum()
        return legal[rng.choice(len(p), p=p)]
    if r < 0.87:
        return legal[int(np.argmax(q))]
    if rng.random() < 0.5:
        caps = [m for m in legal if board.is_capture(m)]
        if caps:
            return caps[rng.integers(len(caps))]
    return legal[rng.integers(len(legal))]


def gen_shard(model, device, boards_arr, n_lines, plies, batch, rng):
    T = plies + 1
    keys = np.zeros((n_lines, T, 35), np.uint8)
    moves = np.zeros((n_lines, plies), np.uint16)
    length = np.zeros(n_lines, np.uint8)
    flags = np.zeros((n_lines, T), np.uint8)
    vbins = np.zeros((n_lines, T, 64), np.uint8)
    nleg = np.zeros((n_lines, T), np.uint8)
    lists = {"code": [[None] * T for _ in range(n_lines)], "q": [[None] * T for _ in range(n_lines)],
             "p": [[None] * T for _ in range(n_lines)]}
    root_idx = rng.integers(0, len(boards_arr), n_lines)
    for s in range(0, n_lines, batch):
        ids = list(range(s, min(s + batch, n_lines)))
        bd = {i: chess.Board(fen_of(bytes(boards_arr[root_idx[i]]))) for i in ids}
        live = list(ids)
        for t in range(T):
            todo, tk, tc, tl = [], [], [], []
            for i in live:
                b = bd[i]
                keys[i, t] = np.frombuffer(board_key(b.fen()), np.uint8)
                length[i] = t + 1
                legal = list(b.legal_moves)
                f = F_CHECK if b.is_check() else 0
                if not legal:
                    f |= F_TERM | (F_MATE if f & F_CHECK else 0)
                elif (b.is_insufficient_material() or b.halfmove_clock >= 100
                      or b.is_repetition(2)):
                    f |= F_TERM
                flags[i, t] = f
                if f & F_TERM:
                    continue
                c = np.array([move_code(m.uci()) for m in legal], np.uint16)
                todo.append(i); tk.append(keys[i, t]); tc.append(c); tl.append(legal)
            if not todo:
                break
            pol, q, vb = teacher_eval(model, np.stack(tk), tc, device)
            nxt = []
            for j, i in enumerate(todo):
                vbins[i, t] = vb[j]
                nleg[i, t] = len(tc[j])
                lists["code"][i][t], lists["q"][i][t], lists["p"][i][t] = tc[j], q[j], pol[j]
                if t < plies:
                    m = pick(rng, pol[j], q[j], tl[j], bd[i])
                    moves[i, t] = move_code(m.uci())
                    bd[i].push(m)
                    nxt.append(i)
            live = nxt
    # flatten the legal-move arrays in (line, ply) order
    order = [(i, t) for i in range(n_lines) for t in range(T) if lists["code"][i][t] is not None]
    cat = lambda k, dt: (np.concatenate([lists[k][i][t] for i, t in order]).astype(dt)
                         if order else np.zeros(0, dt))
    return {"keys": keys, "moves": moves, "length": length, "flags": flags, "vbins": vbins,
            "nleg": nleg, "lcode": cat("code", np.uint16), "lq": cat("q", np.float16),
            "lp": cat("p", np.float16), "root_idx": root_idx}


def blob():
    p = os.path.expanduser("~/.gm_url")
    return open(p).read().strip().split("?", 1) if os.path.exists(p) else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="packed prefix whose positions are the roots")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--proc", type=int, default=0)
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--lines", type=int, default=2048, help="lines per shard")
    ap.add_argument("--plies", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blob", action="store_true", help="upload shards to blob wmlines/TAG/")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, tinfo = load_teacher(a.ckpt, dev)
    boards_arr = np.load(a.data + ".boards.npy", mmap_mode="r")   # roots: board keys only
    os.makedirs(a.out, exist_ok=True)
    base, sas = blob() if a.blob else (None, None)
    have = set()
    if base:
        r = subprocess.run(["/mnt/bin/azcopy", "list", f"{base}/wmlines/{a.tag}/?{sas}"],
                           capture_output=True, text=True)
        have = {w.strip(";").split("/")[-1] for line in r.stdout.splitlines()
                for w in line.split() if w.endswith(".npz;")}
    for s in range(a.shards):
        name = f"p{a.proc:03d}_s{s:05d}.npz"
        if name in have or os.path.exists(os.path.join(a.out, name)):
            continue
        t0 = time.time()
        rng = np.random.default_rng([a.seed, a.proc, s])
        d = gen_shard(model, dev, boards_arr, a.lines, a.plies, a.batch, rng)
        d["teacher"] = np.array([f"{tinfo['run']}@{tinfo['step']}"])
        path = os.path.join(a.out, name)
        buf = io.BytesIO(); np.savez(buf, **d)
        with open(path + ".tmp", "wb") as f:
            f.write(buf.getvalue())
        os.replace(path + ".tmp", path)
        pos = int(d["length"].sum())
        msg = f"{name}: {a.lines} lines, {pos} positions, {time.time()-t0:.1f}s ({pos/(time.time()-t0):.0f} pos/s)"
        if base:
            ok = subprocess.run(["/mnt/bin/azcopy", "copy", path, f"{base}/wmlines/{a.tag}/{name}?{sas}",
                                 "--log-level", "ERROR"], capture_output=True).returncode == 0
            msg += " uploaded" if ok else " UPLOAD FAILED"
        print(msg, flush=True)


if __name__ == "__main__":
    main()

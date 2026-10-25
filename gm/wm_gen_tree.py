"""On-policy world-model lines: the lines MARS-T's own search expands, labelled by the frozen
teacher, in wm_gen.py's shard format (wm_train.py reads both).

wm_gen.py rolls 16-ply lines from ChessBench positions with the teacher's policy. In a search
the world model sees something else: the positions PUCT selection walks into (replies the
policy rates low, the second and third best tries, deep forcing lines), chains up to the tree's
depth (past 16 steps in a long search), from anchors at search positions. In the tree its value
error is several times its error on its own validation lines (gm/wm_diag.py). So here:

  1. a root: half from game positions (match and ladder PGNs, after the opening book), half
     from ChessBench positions (wm_gen's roots);
  2. MARS-T searches it (a v1 search, or a v3 one with hot anchors, alternating; no re-anchoring,
     so every world-model node's chain leads back to the anchor that primed it);
  3. lines are cut from the tree: world-model nodes drawn with probability ~ (visits + 1)^power,
     each giving the chain anchor -> ... -> node (the anchor primes the line, as in search);
  4. each line is continued past its tree node by wm_gen's move mixture to --plies, so the
     world model also learns steps 17-32 (wm_gen's lines stop at 16, and long searches go
     further);
  5. every position is labelled by the teacher (policy and Q over the legal moves, value bins),
     terminal positions flagged exactly as wm_gen does.

    python wm_gen_tree.py --ckpt T.pt --wm W.pt --data /mnt/data/train --pgn '/mnt/pgn/*.pgn' \\
        --out /mnt/wm/TAG --tag TAG --proc 0 --shards 20 [--blob]
"""
import argparse, glob, io, os, subprocess, sys, time

import chess
import chess.pgn
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from chessbench_map import board_key, move_code  # noqa: E402
from validate_grouped import fen_of  # noqa: E402
from wm_gen import F_CHECK, F_MATE, F_TERM, load_teacher, pick, teacher_eval, blob  # noqa: E402


def pgn_roots(pattern, min_ply=16, limit=400000):
    """Game positions after the book from the PGNs matching pattern -> list of FENs (deduped)."""
    out, seen = [], set()
    for f in sorted(glob.glob(pattern)):
        pg = io.StringIO(open(f, errors="replace").read())
        while len(out) < limit:
            g = chess.pgn.read_game(pg)
            if g is None:
                break
            b = g.board()
            for k, mv in enumerate(g.mainline_moves()):
                if k >= min_ply and not b.is_game_over():
                    fen = b.fen()
                    key = " ".join(fen.split()[:4])
                    if key not in seen:
                        seen.add(key); out.append(fen)
                b.push(mv)
    return out


def _links(tree):
    """gmcore Tree.links() -> numpy arrays (its terminal flags arrive as bytes)."""
    par, code, expd, term = tree.links()
    return (np.asarray(par, np.int64), np.asarray(code, np.int64), np.asarray(expd, bool),
            np.frombuffer(bytes(term), np.uint8))


def tree_lines(tree, rng, k, power, max_plies):
    """k chains anchor -> world-model node from the search tree -> [(anchor FEN, [move codes])]."""
    d, p, an, vis, _ = (np.array(x) for x in tree.node_table())
    par, code, expd, term = _links(tree)
    wm = expd & ~an & (term == 0) & (par != 0xFFFFFFFF) & (p <= max_plies)
    ids = np.nonzero(wm)[0]
    if not len(ids):
        return []
    w = (vis[ids].astype(np.float64) + 1.0) ** power
    pick_ids = rng.choice(ids, size=min(k, len(ids)), replace=False, p=w / w.sum())
    out = []
    for x in pick_ids:
        codes, cur = [], int(x)
        while not an[cur]:
            codes.append(int(code[cur]))
            cur = int(par[cur])
        assert len(codes) == p[x], (len(codes), p[x])      # chain length = steps from its anchor
        out.append((tree.node_fen(cur), codes[::-1]))
    return out


def _uci(c):
    fr, to, pr = c & 63, (c >> 6) & 63, c >> 12
    return chess.square_name(fr) + chess.square_name(to) + ("", "n", "b", "r", "q")[pr]


def label_lines(model, device, lines, plies, rng, batch=1024):
    """[(anchor FEN, tree move codes)] -> a shard dict in wm_gen's format (T = plies + 1): the tree
    moves first, then wm_gen's move mixture to `plies` moves or a terminal position."""
    n, T = len(lines), plies + 1
    keys = np.zeros((n, T, 35), np.uint8); moves = np.zeros((n, plies), np.uint16)
    length = np.zeros(n, np.uint8); flags = np.zeros((n, T), np.uint8)
    vbins = np.zeros((n, T, 64), np.uint8); nleg = np.zeros((n, T), np.uint8)
    lists = {"code": [[None] * T for _ in range(n)], "q": [[None] * T for _ in range(n)],
             "p": [[None] * T for _ in range(n)]}
    tree_len = np.array([len(c) for _, c in lines])
    bd = [chess.Board(f) for f, _ in lines]
    live = list(range(n))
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
            elif b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(2):
                f |= F_TERM
            flags[i, t] = f
            if f & F_TERM:
                continue
            todo.append(i); tk.append(keys[i, t]); tl.append(legal)
            tc.append(np.array([move_code(m.uci()) for m in legal], np.uint16))
        if not todo:
            break
        pol, q, vb = [], [], []
        for s in range(0, len(todo), batch):
            a, b_, c = teacher_eval(model, np.stack(tk[s:s + batch]), tc[s:s + batch], device)
            pol += a; q += b_; vb.append(c)
        vb = np.concatenate(vb)
        nxt = []
        for j, i in enumerate(todo):
            vbins[i, t] = vb[j]; nleg[i, t] = len(tc[j])
            lists["code"][i][t], lists["q"][i][t], lists["p"][i][t] = tc[j], q[j], pol[j]
            if t < plies:
                if t < tree_len[i]:
                    m = chess.Move.from_uci(_uci(lines[i][1][t]))
                    assert m in bd[i].legal_moves
                else:
                    m = pick(rng, pol[j], q[j], tl[j], bd[i])
                moves[i, t] = move_code(m.uci())
                bd[i].push(m)
                nxt.append(i)
        live = nxt
    order = [(i, t) for i in range(n) for t in range(T) if lists["code"][i][t] is not None]
    cat = lambda k, dt: (np.concatenate([lists[k][i][t] for i, t in order]).astype(dt)
                         if order else np.zeros(0, dt))
    return {"keys": keys, "moves": moves, "length": length, "flags": flags, "vbins": vbins,
            "nleg": nleg, "lcode": cat("code", np.uint16), "lq": cat("q", np.float16),
            "lp": cat("p", np.float16), "tree_len": tree_len.astype(np.uint8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--data", required=True, help="packed prefix whose positions are half the roots")
    ap.add_argument("--pgn", default="", help="glob of game PGNs for the other half of the roots")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--proc", type=int, default=0)
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--lines", type=int, default=2048, help="lines per shard")
    ap.add_argument("--per-tree", type=int, default=96, help="lines cut from each search")
    ap.add_argument("--plies", type=int, default=32)
    ap.add_argument("--secs", type=float, default=1.0, help="search time per root")
    ap.add_argument("--power", type=float, default=0.5, help="node draw weight (visits + 1)^power")
    ap.add_argument("--hot", type=float, default=0.01,
                    help="hot_frac (mars_tree.MarsTreeRS) of the hot-anchor searches run on every other "
                         "root: a new node whose parent has >= hot_frac x root visits is an evaluator anchor")
    ap.add_argument("--pool", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--blob", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from uci_gm import load
    from mars_wm import load_wm
    from mars_tree import MarsTreeRS
    dev = torch.device(a.device)
    teacher, tinfo = load_teacher(a.ckpt, dev)
    model = load(a.ckpt, dev)                 # the search's evaluator (same weights, uci_gm loader)
    wm = load_wm(a.wm, dev)
    engines = [MarsTreeRS(model, wm, dev, syzygy=None, pool=a.pool),
               MarsTreeRS(model, wm, dev, syzygy=None, pool=a.pool, hot_frac=a.hot, defer=True)]
    engines[1].pool = engines[0].pool          # one state pool (searches never overlap)
    for e in engines:
        e.warmup() if dev.type == "cuda" else None
    boards_arr = np.load(a.data + ".boards.npy", mmap_mode="r")
    games = pgn_roots(a.pgn) if a.pgn else []
    print(f"proc {a.proc}: {len(games)} game roots, {len(boards_arr)} ChessBench roots, teacher "
          f"{tinfo['run']}@{tinfo['step']}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    base, sas = blob() if a.blob else (None, None)
    have = set()
    if base:
        r = subprocess.run(["/mnt/bin/azcopy", "list", f"{base}/wmlines/{a.tag}/?{sas}"], capture_output=True, text=True)
        have = {w.strip(";").split("/")[-1] for line in r.stdout.splitlines() for w in line.split() if w.endswith(".npz;")}
    for s in range(a.shards):
        name = f"t{a.proc:03d}_s{s:05d}.npz"
        if name in have or os.path.exists(os.path.join(a.out, name)):
            continue
        t0 = time.time()
        rng = np.random.default_rng([a.seed, a.proc, s])
        lines, searches = [], 0
        while len(lines) < a.lines:
            if games and rng.random() < 0.5:
                b = chess.Board(games[rng.integers(len(games))])
            else:
                b = chess.Board(fen_of(bytes(boards_arr[rng.integers(len(boards_arr))])))
            if b.is_game_over():
                continue
            eng = engines[searches % 2]
            _, info = eng.search(b, sims=10 ** 7, deadline=time.time() + a.secs)
            searches += 1
            t = getattr(eng, "last_tree", None)
            if t is None or info.get("single") or info.get("mate1") or info.get("tablebase"):
                continue
            eng.last_tree = None
            lines += tree_lines(t, rng, a.per_tree, a.power, a.plies)
        lines = lines[:a.lines]
        d = label_lines(teacher, dev, lines, a.plies, rng)
        d["teacher"] = np.array([f"{tinfo['run']}@{tinfo['step']}"])
        path = os.path.join(a.out, name)
        buf = io.BytesIO(); np.savez(buf, **d)
        with open(path + ".tmp", "wb") as f:
            f.write(buf.getvalue())
        os.replace(path + ".tmp", path)
        pos = int(d["length"].sum())
        msg = (f"{name}: {len(lines)} lines from {searches} searches, {pos} positions, tree part "
               f"{d['tree_len'].mean():.1f} plies (max {d['tree_len'].max()}), {time.time() - t0:.0f}s")
        if base:
            ok = subprocess.run(["/mnt/bin/azcopy", "copy", path, f"{base}/wmlines/{a.tag}/{name}?{sas}",
                                 "--log-level", "ERROR"], capture_output=True).returncode == 0
            msg += " uploaded" if ok else " UPLOAD FAILED"
        print(msg, flush=True)


if __name__ == "__main__":
    main()

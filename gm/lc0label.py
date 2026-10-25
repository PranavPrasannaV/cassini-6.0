"""Lc0 + BT4 search labels for positions from Cassini's own games.

DAgger / expert iteration: the student (Cassini's PUCT-RS search) plays, the expert (Lc0 + BT4 searching
NODES nodes) labels the positions the student actually reaches. Each game is replayed move by move
into one lc0 process with its full move history (BT4 reads history planes), and every chosen ply
is searched with `go nodes NODES`; lc0's verbose move stats give, per root move, visits N, prior
P, Q (= WL), draw D and moves-left M, and the root's own line. Consecutive plies of a game reuse
lc0's tree, as in a real game.

In:  selfplay_gm.py JSON lines (one game per line; plies tagged "s"/"x" are labelled, book plies,
     forced moves and positions with <= 5 men are not) or, with --pgn, PGN files (every position
     after the book plies).
Out: one JSON line per labelled position:
  {"g": game, "k": ply index in the game (from the start position), "moves": [uci...] (start
   position -> this position), "next": the move played from here in the game, "n": {uci: N},
   "q": {uci: Q}, "p": {uci: P}, "wdl": [W, D, L] of the root (side to move), "m": root
   moves-left, "nodes": root N}
Q / WL are from the side to move's point of view, in [-1, 1].

    python lc0label.py --lc0 /mnt/lc0build/build/lc0 --weights BT4.pb.gz --in g.jsonl --out l.jsonl
"""
import argparse, glob, json, os, re, subprocess, sys, time

import chess
import chess.pgn

NUM = r"(-?\d+(?:\.\d+)?)"
RE_LINE = re.compile(r"^info string (\S+)\s+\(\s*\d+\s*\)\s+N:\s*(\d+)")
RE_FIELD = {k: re.compile(rf"\({k}:\s*{NUM}%?\)") for k in ("P", "WL", "D", "M", "Q")}


def parse_verbose(lines):
    """lc0 verbose move stats lines -> (moves {uci: (N, P, Q, D, M)}, root (N, Q, D, M) or None)."""
    moves, root = {}, None
    for ln in lines:
        m = RE_LINE.match(ln.strip())
        if not m:
            continue
        mv, n = m.group(1), int(m.group(2))
        f = {k: (float(r.group(1)) if (r := rx.search(ln)) else None) for k, rx in RE_FIELD.items()}
        q = f["Q"] if f["Q"] is not None else f["WL"]
        if mv == "node":
            root = (n, q, f["D"], f["M"])
        else:
            moves[mv] = (n, (f["P"] or 0.0) / 100.0, q, f["D"], f["M"])
    return moves, root


def norm(board, u):
    """lc0's move name -> ours: verbose stats write castling as king takes rook (e1h1, e1a1);
    python-chess parses that form and prints the standard one (e1g1, e1c1)."""
    try:
        return board.parse_uci(u).uci()
    except ValueError:
        return u


class Lc0:
    def __init__(self, exe, weights, syzygy, extra):
        cmd = [exe, f"--weights={weights}", "--backend=cuda-fp16", "--verbose-move-stats",
               "--smart-pruning-factor=0", *extra]
        if syzygy and os.path.isdir(syzygy):
            cmd.append(f"--syzygy-paths={syzygy}")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1)
        self.send("uci"); self.wait("uciok")
        self.send("isready"); self.wait("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def wait(self, token):
        out = []
        for ln in self.p.stdout:
            out.append(ln)
            if ln.startswith(token):
                return out
        raise RuntimeError(f"lc0 exited waiting for {token}")

    def search(self, moves, nodes):
        self.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self.send(f"go nodes {nodes}")
        return parse_verbose(self.wait("bestmove"))

    def new_game(self):
        self.send("ucinewgame"); self.send("isready"); self.wait("readyok")

    def close(self):
        try:
            self.send("quit"); self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def games_from_jsonl(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                try:
                    g = json.loads(line)
                except ValueError:
                    continue
                gid = f"{os.path.basename(path)}:{g.get('g', i)}"
                book = g["book"]; mv = g["moves"]
                keep = [len(book) + k for k, p in enumerate(g["plies"]) if p.get("t") in ("s", "x")]
                yield gid, book + mv, keep


def games_from_pgn(paths, skip):
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            i = 0
            while (g := chess.pgn.read_game(f)) is not None:
                mv = [m.uci() for m in g.mainline_moves()]
                yield f"{os.path.basename(path)}:{i}", mv, list(range(skip, len(mv)))
                i += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lc0", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--nodes", type=int, default=800)
    ap.add_argument("--in", dest="inp", required=True, help="glob of selfplay JSON-lines files")
    ap.add_argument("--pgn", action="store_true", help="--in is a glob of PGN files")
    ap.add_argument("--pgn-skip", type=int, default=16, help="book plies not labelled (PGN input)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lc0-opt", action="append", default=[], help="extra lc0 flag, e.g. --minibatch-size=256")
    a = ap.parse_args()
    paths = sorted(glob.glob(a.inp))
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line); done.add((r["g"], r["k"]))
                except (ValueError, KeyError):
                    pass
    src = games_from_pgn(paths, a.pgn_skip) if a.pgn else games_from_jsonl(paths)
    eng = Lc0(a.lc0, a.weights, a.syzygy, a.lc0_opt)
    t0 = time.time(); n = 0; checked = False
    with open(a.out, "a", encoding="utf-8") as out:
        for gid, moves, keep in src:
            todo = [k for k in keep if (gid, k) not in done]
            if not todo:
                continue
            eng.new_game()
            board = chess.Board()
            for u in moves[:todo[0]]:
                board.push_uci(u)
            last = todo[0]
            for k in todo:
                for u in moves[last:k]:
                    board.push_uci(u)
                last = k
                if chess.popcount(board.occupied) <= 5 or board.is_game_over(claim_draw=True):
                    continue
                stats, root = eng.search(moves[:k], a.nodes)
                if not stats or root is None:
                    continue
                stats = {norm(board, u): s for u, s in stats.items()}
                legal = {m.uci() for m in board.legal_moves}
                if not set(stats) <= legal:          # lc0 move names must be ours after norm()
                    raise RuntimeError(f"lc0 move not legal here: {sorted(set(stats) - legal)[:3]} {board.fen()}")
                rn, rq, rd, rm = root
                rd = rd or 0.0
                w, l = (1 + rq - rd) / 2, (1 - rq - rd) / 2
                rec = {"g": gid, "k": k, "moves": moves[:k], "next": moves[k] if k < len(moves) else None,
                       "n": {u: s[0] for u, s in stats.items() if s[0] > 0},
                       "q": {u: round(s[2], 5) for u, s in stats.items() if s[0] > 0 and s[2] is not None},
                       "p": {u: round(s[1], 5) for u, s in stats.items()},
                       "wdl": [round(w, 5), round(rd, 5), round(l, 5)], "m": rm, "nodes": rn}
                if not checked:                      # the sign convention, printed once per run
                    best = max(rec["n"], key=rec["n"].get)
                    print(f"check: root Q {rq:+.4f}, best {best} Q {rec['q'].get(best, float('nan')):+.4f} "
                          f"(side to move {'white' if board.turn else 'black'}, {board.fen()})", flush=True)
                    checked = True
                out.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
            out.flush()
            el = time.time() - t0
            print(f"{gid}: {n} positions in {el / 60:.1f} min ({n / max(el, 1e-9):.2f}/s)", flush=True)
    eng.close()


if __name__ == "__main__":
    main()

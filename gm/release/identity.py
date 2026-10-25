"""Check the shipped UCI entry (cassini.py, compile off) against the match engine (puct_rs.py).

Positions: our side to move in the engine's own games against Stockfish (plies 16+, more than one legal move). Each
engine runs as a UCI process, gets `ucinewgame`, `position fen F`, `go` (no limits = 4,000 visits through Clock v1, as
puct_rs.py with --timed) for every position in the same order (the evaluation cache then holds the same entries for
both):
  A  gm/puct_rs.py with the puctrsrctnzw flags minus --compile (eager forward in CUDA graphs: the shipped evaluator)
  B  gm/release/cassini.py with the release weights (bf16 Linears, tensors-only file)
  C  gm/puct_rs.py with the puctrsrctnzw flags exactly (torch.compile on: the engine used in matches)
Expected: A == B on every move and score (same code path, bitwise-equal evaluator outputs, export_weights.py); C vs A =
the agreement rate between compiled and eager evaluation (bf16 rounding), and each engine's evaluation rate.

    python identity.py --pgn games.pgn --n 60 --ckpt v6_ema.pt --weights release.pt --syzygy /mnt/syzygy --out id.json
"""
import argparse, json, os, queue, subprocess, sys, threading, time

import chess, chess.pgn

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.dirname(HERE)
OURS = "puctrsrctnzw"


def positions(pgn, n):
    out, games = [], []
    with open(pgn) as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            games.append(g)
    cand = []
    for gi, g in enumerate(games):
        white_ours = OURS in g.headers.get("White", "")
        b = g.board()
        for ply, mv in enumerate(g.mainline_moves()):
            ours = (b.turn == chess.WHITE) == white_ours
            if ply >= 16 and ours and b.legal_moves.count() > 1 and not b.is_game_over():
                cand.append((gi, ply, b.fen()))
            b.push(mv)
    step = max(1, len(cand) // n)
    out = [c[2] for c in cand[::step]][:n]
    return out, len(games), len(cand)


class Uci:
    def __init__(self, cmd, env, opts=()):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, bufsize=1, env=env)
        self.q = queue.Queue()
        threading.Thread(target=lambda: [self.q.put(l.rstrip()) for l in self.p.stdout], daemon=True).start()
        t0 = time.time()
        self.send("uci"); self.until("uciok", 600)
        for k, v in opts:
            self.send(f"setoption name {k} value {v}")
        self.send("isready"); self.until("readyok", 1800)
        self.startup = round(time.time() - t0, 1)

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def until(self, tok, secs):
        lines, t0 = [], time.time()
        while time.time() - t0 < secs:
            try:
                line = self.q.get(timeout=1)
            except queue.Empty:
                if self.p.poll() is not None:
                    break
                continue
            lines.append(line)
            if line.startswith(tok):
                return lines
        raise RuntimeError(f"no {tok}: {lines[-3:]}")

    def search(self, fen):
        self.send("ucinewgame"); self.send(f"position fen {fen}")
        t0 = time.time()
        self.send("go")
        lines = self.until("bestmove", 600)
        info = [l for l in lines if l.startswith("info") and " score " in l]
        w = info[-1].split() if info else []
        get = lambda k: int(w[w.index(k) + 1]) if k in w else None
        return {"move": lines[-1].split()[1], "cp": get("cp"), "evals": get("nodes"), "secs": round(time.time() - t0, 3)}

    def close(self):
        try:
            self.send("quit"); self.p.wait(30)
        except Exception:
            self.p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fens, ng, nc = positions(a.pgn, a.n)
    env = dict(os.environ, CM_SCAN_INFER="norot", CM_SCAN_BD="16", CM_SCAN_WARPS="1", CM_SCAN_STAGES="1", CM_BF16W="1")
    base = [sys.executable, "-u", os.path.join(GM, "puct_rs.py"), "--ckpt", a.ckpt, "--timed", "--syzygy", a.syzygy,
            "--reuse", "--togo", "20", "--nncache", "300000"]
    engines = {
        "A_match_eager": (base, ()),
        "B_release": ([sys.executable, "-u", os.path.join(HERE, "cassini.py")],
                      (("WeightsFile", a.weights), ("SyzygyPath", a.syzygy))),
        "C_match_compiled": (base + ["--compile", "default", "--compile-buckets", "64"], ()),
    }
    res = {"games": ng, "candidates": nc, "positions": len(fens), "runs": {}}
    for name, (cmd, opts) in engines.items():
        e = Uci(cmd, env, opts)
        rows = [e.search(f) for f in fens]
        e.close()
        ev = sum(r["evals"] or 0 for r in rows); sec = sum(r["secs"] for r in rows)
        res["runs"][name] = {"startup_s": e.startup, "evals_per_s": round(ev / max(sec, 1e-9)), "rows": rows}
        print(name, "startup", e.startup, "s, evals/s", res["runs"][name]["evals_per_s"], flush=True)
    A, B, C = (res["runs"][k]["rows"] for k in ("A_match_eager", "B_release", "C_match_compiled"))
    res["A_vs_B"] = {"same_move": sum(x["move"] == y["move"] for x, y in zip(A, B)),
                     "same_move_and_cp": sum(x["move"] == y["move"] and x["cp"] == y["cp"] for x, y in zip(A, B)),
                     "of": len(A)}
    res["C_vs_A"] = {"same_move": sum(x["move"] == y["move"] for x, y in zip(C, A)), "of": len(A)}
    res["identical"] = res["A_vs_B"]["same_move_and_cp"] == len(A)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()

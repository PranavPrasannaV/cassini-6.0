"""Play the engines in the browser on a local machine.

    python gm/play/play.py [--ckpt PATH] [--port 8765]
    then open http://localhost:8765

The default network is the gm768a step-500,000 checkpoint, expected in ~/gm_play/frozen_puctrs3190/
(sha256 beside it).

Strength levels (on CPU the search sees far fewer positions than on a GPU):
  instinct   the network alone: the move with the best Q-head value, instant
  puct       PUCT-RS, 5 s a move
  puct+      PUCT-RS, 15 s a move
  mars       MARS-GM with a small budget (96 rollouts, depth 4)
  mars+      MARS-GM at its match setting (192 rollouts, depth 6), slow on CPU
"""
import argparse, json, math, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from uci_gm import load, evaluate  # noqa: E402
from mars_gm import MarsGM  # noqa: E402
from puct_rs import PuctRS  # noqa: E402

# instinct: no search; ("puct", seconds a move); ("mars", rollouts, depth), mars+ = its match setting
LEVELS = {"instinct": None, "puct": ("puct", 5.0), "puct+": ("puct", 15.0),
          "mars": ("mars", 96, 4), "mars+": ("mars", 192, 6)}
FROZEN = os.path.expanduser("~/gm_play/frozen_puctrs3190/gm768a_s500000_full.pt")


class Game:
    def __init__(self, model, device, net_label):
        self.model, self.device, self.net = model, device, net_label
        self.lock = threading.Lock()
        self.puct = None                    # one PUCT-RS engine, built on first use
        self.new("white", "puct")

    def new(self, color, level):
        self.board = chess.Board()
        self.human = chess.WHITE if color == "white" else chess.BLACK
        self.level = level if level in LEVELS else "puct"
        self.thinking = False
        self.last = {"value": None, "time": None, "evals": None, "note": ""}
        if self.board.turn != self.human:
            self.engine_move_async()

    def state(self):
        b = self.board
        sans, tmp = [], chess.Board()
        for m in b.move_stack:
            sans.append(tmp.san(m)); tmp.push(m)
        return {
            "fen": b.fen(), "turn": "white" if b.turn else "black",
            "human": "white" if self.human else "black", "level": self.level,
            "legal": [m.uci() for m in b.legal_moves] if b.turn == self.human and not self.thinking else [],
            "moves": sans, "lastmove": b.move_stack[-1].uci() if b.move_stack else None,
            "check": b.is_check(), "over": b.is_game_over(claim_draw=True),
            "result": b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else None,
            "thinking": self.thinking, "engine": self.last, "net": self.net,
        }

    def engine_move_async(self):
        self.thinking = True
        threading.Thread(target=self._engine_move, daemon=True).start()

    def _engine_move(self):
        t0 = time.time()
        b = self.board.copy()
        cfg = LEVELS[self.level]
        if cfg is None:
            ms, _, q, v = evaluate(self.model, [b], self.device)[0]
            mv = ms[int(q.argmax())]
            value, evals, note = 2 * v - 1, 1, "network only"
        elif cfg[0] == "puct":
            if self.puct is None:
                # on CPU a 64-leaf batch would be the whole search: batches of 8 let the
                # positions form a tree and keep the move near its time budget
                cuda = self.device.type == "cuda"
                self.puct = PuctRS(self.model, self.device, sims=10 ** 7, syzygy=None,
                                   graphs=cuda, batch=64 if cuda else 8)
            mv, info = self.puct.search(b, sims=10 ** 7, deadline=t0 + cfg[1])
            value = info.get("value", None)
            evals = info.get("evals", 0)
            note = ("mate in one" if info.get("mate1") else "forced" if info.get("single")
                    else f"PUCT-RS, {cfg[1]:.0f} s, {info.get('nodes', '?')} positions")
        else:
            eng = MarsGM(self.model, self.device, sims=cfg[1], depth=cfg[2], syzygy=None)
            mv, info = eng.search(b)
            value = info.get("value", None)
            evals = info.get("evals", 0)
            note = ("mate in one" if info.get("mate1") else "forced" if info.get("single")
                    else f"{info.get('cand', '?')} candidates, {cfg[1]} rollouts")
        with self.lock:
            if self.board.fen() == b.fen() and not self.board.is_game_over():
                self.board.push(mv)
            # value is from the engine's side (the side to move when it searched), in [-1, 1];
            # the page shows it from the human's side
            hv = None if value is None else -float(value)
            self.last = {"value": hv, "time": round(time.time() - t0, 2), "evals": evals,
                         "note": note, "move": mv.uci()}
            self.thinking = False

    def human_move(self, uci):
        with self.lock:
            if self.thinking or self.board.turn != self.human:
                return False
            try:
                mv = chess.Move.from_uci(uci)
            except ValueError:
                return False
            if mv not in self.board.legal_moves:
                return False
            self.board.push(mv)
            if not self.board.is_game_over(claim_draw=True):
                self.engine_move_async()
            return True

    def undo(self):
        with self.lock:
            if self.thinking:
                return
            for _ in range(2):
                if self.board.move_stack:
                    self.board.pop()
            if self.board.turn != self.human and not self.board.is_game_over():
                self.engine_move_async()


def make_handler(game):
    page = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index"):
                body = page.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
            elif self.path == "/api/state":
                self._json(game.state())
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/move":
                ok = game.human_move(data.get("uci", ""))
                self._json({"ok": ok, **game.state()})
            elif self.path == "/api/new":
                game.new(data.get("color", "white"), data.get("level", "mars"))
                self._json(game.state())
            elif self.path == "/api/undo":
                game.undo(); self._json(game.state())
            elif self.path == "/api/level":
                if data.get("level") in LEVELS:
                    game.level = data["level"]
                self._json(game.state())
            else:
                self.send_error(404)
    return H


def main():
    ap = argparse.ArgumentParser()
    # default path is outside any synced folder on purpose: the checkpoint is 1.5 GB
    ap.add_argument("--ckpt", default=FROZEN)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    print(f"loading {a.ckpt} ...", flush=True)
    model = load(a.ckpt, device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    run = ck.get("args", {}).get("run", os.path.basename(a.ckpt))
    label = f"{run} step {ck.get('step', '?'):,} · {params:.0f}M params · {a.device.upper()}"
    del ck
    print("network:", label, flush=True)
    game = Game(model, device, label)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(game))
    print(f"ready: open http://localhost:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

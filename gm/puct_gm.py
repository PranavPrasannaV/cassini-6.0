"""PUCT (AlphaZero/Leela-style MCTS) on the MambaGM evaluator: the baseline MARS-GM is compared against.

Matched to MARS-GM so only the search differs:
  * same evaluator wrapper and per-search cache (mars_gm.Evaluator), same rules and draw handling
    (mars_gm.terminal_value), same Syzygy root move;
  * priors = policy head softmax over legal moves; an unvisited child's value is initialised from
    the Q head (the same per-move estimate MARS-GM uses as its virtual visit), so first-play
    urgency costs no extra evaluations;
  * leaves are scored like MARS-GM's rollout leaves: 2 * max_m Q(leaf, m) - 1, a 1-ply lookahead;
  * leaves are evaluated in batches with virtual loss, so the GPU sees batches as in MARS-GM.

The budget is in evaluated positions (--sims). Equal-time comparisons calibrate --sims against
MARS-GM's time per move.

    python puct_gm.py --ckpt CKPT [--sims 800 --batch 32 --cpuct 1.8]   # UCI engine
"""
import argparse, math, os, sys, time

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uci_gm import load  # noqa: E402
from mars_gm import Clock, Evaluator, MarsGM, terminal_value  # noqa: E402


class Node:
    __slots__ = ("moves", "prior", "qinit", "children", "N", "W", "terminal", "expanded")

    def __init__(self):
        self.moves = self.prior = self.qinit = None
        self.children = {}
        self.N = None
        self.W = None
        self.terminal = None
        self.expanded = False


class PuctGM:
    def __init__(self, model, device, sims=800, batch=32, cpuct=1.8, vloss=1.0, syzygy=None):
        self.ev = Evaluator(model, device)
        self.sims, self.batch, self.cpuct, self.vloss = sims, batch, cpuct, vloss
        self._tb = MarsGM(model, device, syzygy=syzygy)       # reuse its tablebase root logic

    def _expand(self, node, e):
        n = len(e["moves"])
        node.moves, node.prior = e["moves"], e["prior"]
        node.qinit = 2.0 * e["q"] - 1.0           # Q-head value of each move, mover's view
        node.N = np.zeros(n)
        node.W = np.zeros(n)
        node.expanded = True

    def _select(self, node):
        sq = math.sqrt(max(1.0, node.N.sum()))
        q = np.where(node.N > 0, node.W / np.maximum(node.N, 1e-9), node.qinit)
        return int(np.argmax(q + self.cpuct * node.prior * sq / (1.0 + node.N)))

    def search(self, board, sims=None, deadline=None):
        budget = sims or self.sims
        self.ev.clear()
        legal = list(board.legal_moves)
        if not legal:
            return None, {}
        if len(legal) == 1:
            return legal[0], {"single": True}
        tbm = self._tb._tb_move(board)
        if tbm is not None:
            return tbm, {"tablebase": True}
        root = Node()
        self._expand(root, self.ev([board])[0])
        done = 0
        while done < budget:
            if deadline and time.time() > deadline and done > 0:
                break
            leaves = []                      # (path [(node, idx)], board, node)
            for _ in range(min(self.batch, budget - done)):
                node, b, path = root, board.copy(), []
                while True:
                    i = self._select(node)
                    path.append((node, i))
                    node.N[i] += self.vloss; node.W[i] -= self.vloss      # virtual loss
                    b.push(node.moves[i])
                    child = node.children.get(i)
                    if child is None:
                        child = node.children[i] = Node()
                        child.terminal = terminal_value(b)
                    if child.terminal is not None or not child.expanded:
                        leaves.append((path, b, child))
                        break
                    node = child
            todo = [k for k, (_, _, c) in enumerate(leaves) if c.terminal is None and not c.expanded]
            evs = self.ev([leaves[k][1] for k in todo]) if todo else []
            vals = {}
            for k, e in zip(todo, evs):
                c = leaves[k][2]
                if not c.expanded:
                    self._expand(c, e)
                vals[k] = 2.0 * e["q"].max() - 1.0          # leaf value, side to move at leaf
            for k, (path, _, c) in enumerate(leaves):
                v = c.terminal if c.terminal is not None else vals.get(k, 0.0)
                # v is for the side to move AT the leaf; each edge stores the value for the
                # mover at its parent, so flip once per ply walking back up
                for node, i in reversed(path):
                    v = -v
                    node.N[i] += 1 - self.vloss
                    node.W[i] += v + self.vloss
            done += len(leaves)
        best = int(np.argmax(root.N))
        q = root.W[best] / max(root.N[best], 1e-9)
        return root.moves[best], {"value": float(q), "visits": int(root.N[best]),
                                  "evals": self.ev.calls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cpuct", type=float, default=1.8)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--timed", action="store_true",
                    help="size each search from the UCI clock (equal-time matches); default: fixed --sims")
    a = ap.parse_args()
    device = torch.device(a.device)
    eng = PuctGM(load(a.ckpt, device), device, sims=a.sims, batch=a.batch, cpuct=a.cpuct,
                 syzygy=a.syzygy)
    clock = Clock(a.sims)
    board = chess.Board()
    for line in sys.stdin:
        cmd = line.strip().split()
        if not cmd:
            continue
        if cmd[0] == "uci":
            print("id name PUCT-GM"); print("id author anonymous"); print("uciok", flush=True)
        elif cmd[0] == "isready":
            print("readyok", flush=True)
        elif cmd[0] == "ucinewgame":
            board = chess.Board()
        elif cmd[0] == "position":
            if cmd[1] == "startpos":
                board = chess.Board(); rest = cmd[2:]
            else:
                end = cmd.index("moves") if "moves" in cmd else len(cmd)
                board = chess.Board(" ".join(cmd[2:end])); rest = cmd[end:]
            if rest and rest[0] == "moves":
                for mv in rest[1:]:
                    board.push_uci(mv)
        elif cmd[0] == "go":
            t0 = time.time()
            budget, tmove = clock.budget(cmd, board) if a.timed else (a.sims, None)
            best, info = eng.search(board, sims=budget,
                                    deadline=(t0 + 0.9 * tmove) if (a.timed and tmove) else None)
            if a.timed:
                clock.update(budget, time.time() - t0)
            v = info.get("value", 0.0)
            cp = int(round(400 * math.log10(max(1e-4, 1 + v) / max(1e-4, 1 - v))))
            print(f"info score cp {cp} nodes {info.get('evals', 0)} time {int(1000*(time.time()-t0))}",
                  flush=True)
            print(f"bestmove {best.uci()}", flush=True)
        elif cmd[0] == "quit":
            break


if __name__ == "__main__":
    main()

"""MARS-GM whose rollouts run on the world model.

Root work is the same as in MARS-GM (mars_gm.py): MambaGM evaluates the root and the
candidate children (Gumbel top-m, 2-ply grounding through the Q head, veto, sequential
halving, LCB + completed-Q blend). What changes is every ply below a candidate:

  mars_gm.py: each rollout ply is a full MambaGM forward (64 tokens x 16 bidirectional layers);
  here:       each candidate child is an anchor. MambaGM's square states there prime the world
              model once; every later ply is one recurrent world-model step (one token), whose
              policy picks the rollout move and whose Q head scores the leaf (leaf = 2 * max Q - 1,
              a 1-ply lookahead, as in mars_gm.py).

Rules (legal moves, terminal and repetition checks) come from the Rust core gmcore, or from
python-chess with --no-rust, and the world model is told the exact board after every move.

    python mars_wm.py --ckpt TEACHER.pt --wm WM.pt [--sims 256 --depth 8 --timed]   # UCI
"""
import argparse, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from mars_gm import MarsGM, Evaluator, terminal_value, uci_loop  # noqa: E402
from uci_gm import load  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from chessbench_map import board_key, move_code  # noqa: E402
from world_model import WorldModel, WMConfig, StepRunner, select_state  # noqa: E402
try:
    import gmcore   # the Rust rules core (gm/core_rs); python-chess is the fallback
except ImportError:
    gmcore = None


def history_fens(board):
    """FENs since the last irreversible move, oldest first, current excluded (repetitions)."""
    b = board.copy()
    out = []
    while b.move_stack:
        m = b.pop()
        if b.is_irreversible(m):
            break
        out.append(b.fen())
    return out[::-1]


def load_wm(ckpt, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = WMConfig(**{**ck["cfg"], "use_triton_scan": device.type == "cuda", "grad_checkpoint": False})
    m = WorldModel(cfg)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


class MarsWM(MarsGM):
    def __init__(self, model, wm, device, rust=True, graphs=True, **kw):
        super().__init__(model, device, **kw)
        self.wm, self.device = wm, device
        self.rust = rust and gmcore is not None
        self.runner = StepRunner(wm, device, graphs=graphs)
        self.anchor_cache = {}
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(np.random.SeedSequence().entropy % (2 ** 63)))
        self.teacher = model
        self.wm_steps = 0
        self.amp = device.type == "cuda"

    def _encode(self, boards):
        """-> pieces (N,64), glob (N,15), ep (N,), extra (N,2) on device, legal move lists."""
        keys = np.stack([np.frombuffer(board_key(b.fen()), np.uint8) for b in boards])
        legal = [list(b.legal_moves) for b in boards]
        pieces, glob, ep = decode_board(torch.from_numpy(keys).to(self.device))
        extra = torch.tensor([[float(b.is_check()), len(l) / 64.0] for b, l in zip(boards, legal)],
                             device=self.device)
        return pieces, glob, ep, extra, legal

    def _read(self, heads, glob, legal):
        """World-model heads -> per line (softmax prior over its legal moves, Q win probs)."""
        pol, q = heads[0], heads[1]
        cnt = [len(l) for l in legal]
        rows = torch.from_numpy(np.repeat(np.arange(len(legal)), cnt)).to(self.device)
        codes = torch.tensor([move_code(m.uci()) for l in legal for m in l], dtype=torch.long,
                             device=self.device)
        idx = move_index(codes, glob[:, 14].bool()[rows])
        p = pol[rows, idx].float().cpu().numpy()
        qq = torch.sigmoid(q[rows, idx].float()).cpu().numpy()
        out, off = [], 0
        for n in cnt:
            lp = p[off:off + n].astype(np.float64)
            pr = np.exp(lp - lp.max()); pr /= pr.sum()
            out.append((pr, qq[off:off + n].astype(np.float64)))
            off += n
        return out

    @torch.no_grad()
    def _prime(self, boards):
        pieces, glob, ep, extra, legal = self._encode(boards)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            _, _, _, h, _ = self.teacher(pieces, glob, ep, return_hidden=True)
            heads, state = self.wm.prime(h, pieces, glob, extra)
        return heads, state, pieces, glob, legal

    def _rollouts(self, starts):
        f = self._rollouts_rs if self.rust else self._rollouts_py
        cap = StepRunner.MAX_LINES
        if len(starts) <= cap:
            return f(starts)
        return np.concatenate([f(starts[i:i + cap]) for i in range(0, len(starts), cap)])

    def _read_codes(self, heads, glob, codes, counts):
        """Like _read, from gmcore's flat legal codes: per line (prior, Q win probs)."""
        pol, q = heads[0], heads[1]
        rows = torch.from_numpy(np.repeat(np.arange(len(counts)), counts)).to(self.device)
        c = torch.from_numpy(codes.astype(np.int64)).to(self.device)
        idx = move_index(c, glob[:, 14].bool()[rows])
        p = pol[rows, idx].float().cpu().numpy().astype(np.float64)
        qq = torch.sigmoid(q[rows, idx].float()).cpu().numpy().astype(np.float64)
        out, off = [], 0
        for n in counts:
            lp = p[off:off + n]
            pr = np.exp(lp - lp.max()); pr /= pr.sum()
            out.append((pr, qq[off:off + n]))
            off += n
        return out

    def _anchors(self, items):
        """Primed world-model rows for [(key, board)], cached for the whole search: every
        sequential-halving round rolls out the same candidates, so each is primed once."""
        miss = [(k, b) for k, b in items if k not in self.anchor_cache]
        if miss:
            heads, state, pieces, glob, _ = self._prime([b for _, b in miss])
            for r, (k, b) in enumerate(miss):
                self.anchor_cache[k] = (tuple(h[r:r + 1] for h in heads),
                                        [tuple(t[r:r + 1] for t in st) for st in state],
                                        pieces[r:r + 1], glob[r:r + 1], b.fen(), history_fens(b))
        rows = [self.anchor_cache[k] for k, _ in items]
        heads = tuple(torch.cat([r[0][j] for r in rows]) for j in range(len(rows[0][0])))
        state = [tuple(torch.cat([r[1][l][j] for r in rows]) for j in range(len(rows[0][1][l])))
                 for l in range(len(rows[0][1]))]
        return (heads, state, torch.cat([r[2] for r in rows]), torch.cat([r[3] for r in rows]),
                [r[4] for r in rows], [r[5] for r in rows])

    def _legal_pad(self, codes, counts):
        """Flat legal codes -> (n, maxL) padded codes and mask, on the device (vectorized)."""
        n = len(counts)
        L = max(1, int(counts.max()) if n else 1)
        off = np.r_[0, np.cumsum(counts)]
        row = np.repeat(np.arange(n), counts)
        col = np.arange(len(codes)) - np.repeat(off[:-1], counts)
        pad = np.zeros((n, L), np.int64); pad[row, col] = codes
        mask = np.zeros((n, L), bool); mask[row, col] = True
        return torch.from_numpy(pad).to(self.device), torch.from_numpy(mask).to(self.device)

    @torch.no_grad()
    def _rollouts_rs(self, starts):
        """_rollouts_py with the rules in Rust (one gmcore call per ply for all lines) and the
        world model stepped by a StepRunner (CUDA graphs on GPU). Every line keeps its row in
        the step batch for the whole rollout; finished lines are dropped from the rules core
        and no longer read, so the step's shapes never change."""
        n = len(starts)
        value = np.zeros(n)
        groups = {}
        for i, b in enumerate(starts):
            groups.setdefault(Evaluator.key(b), []).append(i)
        firsts = [ix[0] for ix in groups.values()]
        heads, state, pieces, glob, fens, hists = self._anchors([(k, starts[ix[0]]) for k, ix in groups.items()])
        rowmap = np.empty(n, dtype=np.int64)
        for r, ix in enumerate(groups.values()):
            rowmap[ix] = r
        rm = torch.from_numpy(rowmap).to(self.device)
        heads = tuple(h[rm] for h in heads)
        pieces, glob = pieces[rm], glob[rm]
        extra = torch.zeros(n, 2, device=self.device)
        self.runner.load(select_state(state, rm), n)
        lines = gmcore.Lines(fens, hists).select(rowmap.tolist())
        rows = np.arange(n)                     # step-batch row of each line still in `lines`
        for ply in range(1, self.depth + 1):
            out_of_time = (getattr(self, "deadline", None) and time.time() > self.deadline
                           and ply > 1)
            sign = 1.0 if ply % 2 == 0 else -1.0
            keys, codes, counts, flags = lines.observe()
            flags = np.frombuffer(flags, np.uint8)
            counts = np.frombuffer(counts, "<u2").astype(np.int64)
            codes = np.frombuffer(codes, "<u2")
            keys = np.frombuffer(keys, np.uint8).reshape(-1, 35)
            term = (flags & 2) > 0
            if term.any():
                value[rows[term]] = sign * np.where(flags[term] & 4, -1.0, 0.0)
                keep = np.nonzero(~term)[0]
                if len(keep) == 0:
                    break
                codes = codes[np.repeat(~term, counts)]
                counts, flags, keys = counts[keep], flags[keep], keys[keep]
                lines = lines.select(keep.tolist())
                rows = rows[keep]
            rt = torch.from_numpy(rows).to(self.device)
            if ply > 1:      # the position after the world model's own move: one step
                p_new, g_new, _ = decode_board(torch.from_numpy(keys.copy()).to(self.device))
                prev = pieces
                pieces, glob = pieces.clone(), glob.clone()
                pieces[rt], glob[rt] = p_new, g_new
                extra[rt] = torch.from_numpy(np.stack([(flags & 1).astype(np.float32),
                                                       counts.astype(np.float32) / 64.0], 1)).to(self.device)
                plyt = torch.full((n,), ply - 1, dtype=torch.long, device=self.device)
                heads = self.runner.step(pieces, glob, extra, prev, plyt)
                self.wm_steps += len(rows)
            # policy sampling and leaf scoring on the device: one transfer back per ply
            pad, mask = self._legal_pad(codes, counts)
            idx = move_index(pad, glob[rt, 14].bool().unsqueeze(1).expand_as(pad))
            if ply == self.depth or out_of_time:
                q = torch.sigmoid(heads[1][rt].float().gather(1, idx)).masked_fill(~mask, -1.0)
                value[rows] = sign * (2.0 * q.max(1).values.cpu().numpy().astype(np.float64) - 1.0)
                break
            logits = heads[0][rt].float().gather(1, idx).masked_fill(~mask, float("-inf"))
            choice = torch.multinomial(torch.softmax(logits / self.temp, 1), 1, generator=self.gen)
            pick = pad.gather(1, choice).squeeze(1).cpu().tolist()
            lines.push(pick)
        return value

    @torch.no_grad()
    def _rollouts_py(self, starts):
        """Lockstep world-model rollouts from each start board (opponent to move after a
        root move). Returns each rollout's value from the root mover's perspective."""
        n = len(starts)
        boards = [b.copy() for b in starts]
        value = np.zeros(n)
        # one anchor per distinct start position (each candidate is rolled out many times)
        groups = {}
        for i, b in enumerate(boards):
            groups.setdefault(Evaluator.key(b), []).append(i)
        firsts = [ix[0] for ix in groups.values()]
        heads, state, pieces, glob, legal_u = self._prime([boards[i] for i in firsts])
        rowmap = np.empty(n, dtype=np.int64)
        for r, ix in enumerate(groups.values()):
            rowmap[ix] = r
        rm = torch.from_numpy(rowmap).to(self.device)
        heads = tuple(h[rm] for h in heads)
        state = select_state(state, rm)
        pieces, glob = pieces[rm], glob[rm]
        legal = [legal_u[r] for r in rowmap]
        alive = np.arange(n)                          # line ids, aligned with tensor rows
        for ply in range(1, self.depth + 1):          # boards[i] is `ply` plies below the root
            out_of_time = (getattr(self, "deadline", None) and time.time() > self.deadline
                           and ply > 1)
            sign = 1.0 if ply % 2 == 0 else -1.0
            keep = []
            for j, i in enumerate(alive):
                t = terminal_value(boards[i])
                if t is not None:
                    value[i] = sign * t
                else:
                    keep.append(j)
            if not keep:
                break
            if len(keep) < len(alive):
                k = torch.tensor(keep, device=self.device)
                heads = tuple(h[k] for h in heads)
                state = select_state(state, k)
                pieces, glob = pieces[k], glob[k]
                legal = [legal[j] for j in keep]
                alive = alive[keep]
            reads = self._read(heads, glob, legal)
            if ply == self.depth or out_of_time:
                for i, (_, q) in zip(alive, reads):
                    value[i] = sign * (2.0 * q.max() - 1.0)       # 1-ply lookahead leaf
                break
            for i, l, (pr, _) in zip(alive, legal, reads):
                p = pr ** (1.0 / self.temp)
                p /= p.sum()
                boards[i].push(l[self.rng.choice(len(p), p=p)])
            prev = pieces
            pieces, glob, _, extra, legal = self._encode([boards[i] for i in alive])
            plyt = torch.full((len(alive),), ply, dtype=torch.long, device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                heads, state = self.wm.step(state, pieces, glob, extra, prev, plyt)
            self.wm_steps += len(alive)
        return value

    def search(self, board, sims=None, deadline=None):
        self.wm_steps = 0
        self.anchor_cache = {}
        move, info = super().search(board, sims, deadline)
        if info is not None and "evals" in info:
            info["wm_steps"] = self.wm_steps
        return move, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="MambaGM teacher / evaluator checkpoint")
    ap.add_argument("--wm", required=True, help="world model checkpoint")
    ap.add_argument("--sims", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--det-gumbel", action="store_true")
    ap.add_argument("--timed", action="store_true")
    ap.add_argument("--no-rust", action="store_true", help="python-chess rules instead of gmcore")
    ap.add_argument("--no-graphs", action="store_true", help="eager world-model steps")
    a = ap.parse_args()
    device = torch.device(a.device)
    eng = MarsWM(load(a.ckpt, device), load_wm(a.wm, device), device, rust=not a.no_rust,
                 graphs=not a.no_graphs,
                 sims=a.sims, depth=a.depth,
                 det_gumbel=a.det_gumbel, syzygy=a.syzygy)
    uci_loop(eng, a, "MARS-3b")


if __name__ == "__main__":
    main()

"""MARS-T: PUCT tree search whose nodes are expanded by the world model.

Same tree as PUCT-GM (puct_gm.py): priors from a policy head, first-play urgency from a Q head,
virtual-loss batches, leaf value 2 * max Q - 1, negamax backup. What changes is the cost of a
node:
  * anchors (the root, and every node at depth <= --anchor-depth) are evaluated by MambaGM,
    whose square states also prime the world model there;
  * every other node is expanded by one world-model step from its parent's recurrent state
    (held in a GPU state pool, one slot per node), with the exact board told to the model.
So each new node costs a fraction of an evaluator call, and the tree keeps PUCT's ability to
refine the opponent's best replies, which sampled root rollouts lack.

MarsTree walks the tree in Python (rules from python-chess); MarsTreeRS runs it in the Rust
core (gmcore).

    python mars_tree.py --ckpt TEACHER.pt --wm WM.pt [--sims 4000 --batch 64 --timed]   # UCI
"""
import argparse, math, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from uci_gm import load  # noqa: E402
from mars_gm import MarsGM, terminal_value, uci_loop  # noqa: E402
from model import value_from_bins, amp_dtype  # noqa: E402
from mars_wm import load_wm, history_fens  # noqa: E402
try:
    import gmcore   # Rust tree (gm/core_rs/src/tree.rs); the Python tree below is the fallback
except ImportError:
    gmcore = None
from loader import decode_board, move_index  # noqa: E402
from chessbench_map import board_key, move_code, net_codes  # noqa: E402

# Chess960 (opt-in; False = standard chess): set together with gmcore.set_chess960
# by the release entry's UCI_Chess960. The Rust tree then codes castling as king | rook << 6 | 5 << 12, boards are
# python-chess chess960 boards (castling = the king's move to its rook's square), and the evaluator reads castling
# through net_codes (the network's castling codes)
CHESS960 = False


class Node:
    __slots__ = ("moves", "prior", "qinit", "children", "N", "W", "terminal", "expanded",
                 "slot", "key", "ply")

    def __init__(self):
        self.moves = self.prior = self.qinit = None
        self.children = {}
        self.N = self.W = None
        self.terminal = None
        self.expanded = False
        self.slot = -1          # world-model state slot
        self.key = None         # 35-byte board key (for the next step's board delta)
        self.ply = 0            # plies since the anchor this node's state descends from


class StatePool:
    """World-model recurrent states for tree nodes: per layer (h, du, Bc), one row per slot."""

    def __init__(self, wm, cap, device):
        c = wm.cfg
        d = c.expand * c.d_model
        self.cap, self.n = cap, 0
        self.scratch = cap          # one spare row: padding rows of a graphed step write here
        self.layers = [(torch.zeros(cap + 1, d, c.d_state, device=device), torch.zeros(cap + 1, d, device=device),
                        torch.zeros(cap + 1, c.d_state, device=device)) for _ in range(c.n_layer)]

    def reset(self):
        self.n = 0

    def alloc_range(self, k):
        """-> first of k consecutive new slots, or None if the pool is full."""
        if self.n + k > self.cap:
            return None
        self.n += k
        return self.n - k

    def alloc(self, k):
        start = self.alloc_range(k)
        if start is None:
            return None
        return torch.arange(start, start + k, device=self.layers[0][0].device)

    def gather(self, idx):
        return [tuple(t[idx] for t in st) for st in self.layers]

    def put(self, idx, state):
        for st, new in zip(self.layers, state):
            for t, v in zip(st, new):
                t[idx] = v.to(t.dtype)


class MarsTree:
    def __init__(self, model, wm, device, sims=4000, batch=64, cpuct=1.8, vloss=1.0,
                 anchor_depth=1, pool=None, syzygy=None):
        self.model, self.wm, self.device = model, wm, device
        self.sims, self.batch, self.cpuct, self.vloss = sims, batch, cpuct, vloss
        self.anchor_depth = anchor_depth
        # ~1.25 MB per slot for the n16 world model (fp32): 16k slots ~ 20 GB
        self.pool = StatePool(wm, pool or max(16000, sims + 512), device)
        self.helper = MarsGM(model, device, syzygy=syzygy)      # tablebase + quick() + evaluator
        self.amp = device.type == "cuda"
        self.anchors = self.wm_steps = 0

    def _legal_heads(self, pol, q, glob, legal):
        cnt = [len(l) for l in legal]
        rows = torch.from_numpy(np.repeat(np.arange(len(legal)), cnt)).to(self.device)
        codes = torch.tensor([move_code(m.uci()) for l in legal for m in l], dtype=torch.long, device=self.device)
        idx = move_index(codes, glob[:, 14].bool()[rows])
        p = pol[rows, idx].float().cpu().numpy().astype(np.float64)
        qq = torch.sigmoid(q[rows, idx].float()).cpu().numpy().astype(np.float64)
        out, off = [], 0
        for n in cnt:
            lp = p[off:off + n]
            pr = np.exp(lp - lp.max()); pr /= pr.sum()
            out.append((pr, qq[off:off + n]))
            off += n
        return out

    def _fill(self, node, legal, prior, q, slot, key, ply):
        node.moves, node.prior = legal, prior
        node.qinit = 2.0 * q - 1.0
        node.N = np.zeros(len(legal)); node.W = np.zeros(len(legal))
        node.expanded, node.slot, node.key, node.ply = True, slot, key, ply

    # anchors: MambaGM evaluates, its square states prime the world model
    @torch.no_grad()
    def _anchor(self, items):
        """items: [(node, board)] -> fills each node; returns leaf values (side to move)."""
        boards = [b for _, b in items]
        keys = [board_key(b.fen()) for b in boards]
        legal = [list(b.legal_moves) for b in boards]
        kt = torch.from_numpy(np.frombuffer(b"".join(keys), np.uint8).reshape(-1, 35).copy()).to(self.device)
        pieces, glob, ep = decode_board(kt)
        extra = torch.tensor([[float(b.is_check()), len(l) / 64.0] for b, l in zip(boards, legal)], device=self.device)
        slots = self.pool.alloc(len(items))
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            pol, q, _, h, _ = self.model(pieces, glob, ep, return_hidden=True)
            if slots is not None:
                _, state = self.wm.prime(h, pieces, glob, extra)
                self.pool.put(slots, state)
        heads = self._legal_heads(pol, q, glob, legal)
        vals = []
        for k, ((node, _), (pr, qq)) in enumerate(zip(items, heads)):
            self._fill(node, legal[k], pr, qq, int(slots[k]) if slots is not None else -1, keys[k], 0)
            vals.append(2.0 * qq.max() - 1.0)
        self.anchors += len(items)
        return vals

    # world-model expansions: one recurrent step from the parent's state
    @torch.no_grad()
    def _wm_expand(self, items):
        """items: [(parent, node, board)] with parent.slot >= 0 -> fills nodes; leaf values."""
        slots = self.pool.alloc(len(items))
        if slots is None:
            return None
        boards = [b for _, _, b in items]
        keys = [board_key(b.fen()) for b in boards]
        legal = [list(b.legal_moves) for b in boards]
        kt = torch.from_numpy(np.frombuffer(b"".join(keys + [p.key for p, _, _ in items]), np.uint8)
                              .reshape(-1, 35).copy()).to(self.device)
        pieces_all, glob_all, _ = decode_board(kt)
        n = len(items)
        pieces, glob, prev = pieces_all[:n], glob_all[:n], pieces_all[n:]
        extra = torch.tensor([[float(b.is_check()), len(l) / 64.0] for b, l in zip(boards, legal)], device=self.device)
        ply = torch.tensor([p.ply + 1 for p, _, _ in items], dtype=torch.long, device=self.device)
        pslots = torch.tensor([p.slot for p, _, _ in items], dtype=torch.long, device=self.device)
        state = self.pool.gather(pslots)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            (pol, q, _, _, _), state = self.wm.step(state, pieces, glob, extra, prev, ply)
        self.pool.put(slots, state)
        heads = self._legal_heads(pol, q, glob, legal)
        vals = []
        for k, ((p, node, _), (pr, qq)) in enumerate(zip(items, heads)):
            self._fill(node, legal[k], pr, qq, int(slots[k]), keys[k], p.ply + 1)
            vals.append(2.0 * qq.max() - 1.0)
        self.wm_steps += n
        return vals

    def _select(self, node):
        sq = math.sqrt(max(1.0, node.N.sum()))
        q = np.where(node.N > 0, node.W / np.maximum(node.N, 1e-9), node.qinit)
        return int(np.argmax(q + self.cpuct * node.prior * sq / (1.0 + node.N)))

    def quick(self, board):
        return self.helper.quick(board)

    def search(self, board, sims=None, deadline=None):
        budget = sims or self.sims
        self.pool.reset()
        self.anchors = self.wm_steps = 0
        legal = list(board.legal_moves)
        if not legal:
            return None, {}
        if len(legal) == 1:
            return legal[0], {"single": True}
        for m in legal:                                   # mate in one over all legal moves
            if board.gives_check(m):
                b = board.copy(stack=False); b.push(m)
                if b.is_checkmate():
                    return m, {"mate1": True, "value": 1.0}
        tbm = self.helper._tb_move(board)
        if tbm is not None:
            return tbm, {"tablebase": True}
        root = Node()
        self.last_root = root                 # kept for inspection and tests
        self._anchor([(root, board)])
        done = 0
        while done < budget:
            if deadline and time.time() > deadline and done > 0:
                break
            leaves = []                          # (path, board, child, parent, depth)
            for _ in range(min(self.batch, budget - done)):
                node, b, path, depth = root, board.copy(), [], 0
                while True:
                    i = self._select(node)
                    path.append((node, i))
                    node.N[i] += self.vloss; node.W[i] -= self.vloss
                    b.push(node.moves[i])
                    depth += 1
                    child = node.children.get(i)
                    if child is None:
                        child = node.children[i] = Node()
                        child.terminal = terminal_value(b)
                    if child.terminal is not None or not child.expanded:
                        leaves.append((path, b, child, node, depth))
                        break
                    node = child
            # expand: shallow nodes become anchors, the rest take one world-model step; a
            # leaf selected twice in one batch (virtual loss) is expanded once
            anchor, step, seen = [], [], set()
            for k, (_, b, c, parent, depth) in enumerate(leaves):
                if c.terminal is not None or c.expanded or id(c) in seen:
                    continue
                seen.add(id(c))
                if depth <= self.anchor_depth or parent.slot < 0:
                    anchor.append(k)
                else:
                    step.append(k)
            vals = {}
            if anchor:
                for k, v in zip(anchor, self._anchor([(leaves[k][2], leaves[k][1]) for k in anchor])):
                    vals[k] = v
            if step:
                vs = self._wm_expand([(leaves[k][3], leaves[k][2], leaves[k][1]) for k in step])
                if vs is None:                    # state pool full: anchor instead
                    vs = self._anchor([(leaves[k][2], leaves[k][1]) for k in step])
                for k, v in zip(step, vs):
                    vals[k] = v
            for k, (path, _, c, _, _) in enumerate(leaves):
                if c.terminal is not None:
                    v = c.terminal
                elif k in vals:
                    v = vals[k]
                else:                            # duplicate in this batch, or expanded meanwhile
                    v = float(c.qinit.max()) if c.expanded else 0.0      # = 2 * max Q - 1
                for node, i in reversed(path):
                    v = -v
                    node.N[i] += 1 - self.vloss
                    node.W[i] += v + self.vloss
            done += len(leaves)
        best = int(np.argmax(root.N))
        q = root.W[best] / max(root.N[best], 1e-9)
        return root.moves[best], {"value": float(q), "visits": int(root.N[best]),
                                  "evals": self.anchors, "wm_steps": self.wm_steps}


def decode_board_graph(boards):
    """loader.decode_board, safe inside CUDA graph capture. loader sets the en-passant one-hot
    with `glob[rows, 4 + ep_file] = 1.0`; the Python scalar becomes a CPU tensor copied to the
    GPU, which capture forbids. Same numbers, compared
    exactly against loader.decode_board in tree_bench.selftest; loader itself is left as is
    because training uses it."""
    B = boards.shape[0]
    dev = boards.device
    b = boards.long()
    nib = torch.stack([b[:, :32] & 15, b[:, :32] >> 4], dim=2).reshape(B, 64)
    black = (b[:, 32] & 1).bool()
    cast = (b[:, 32] >> 1) & 15
    ep_file = b[:, 33]
    half = b[:, 34].float()
    sq = torch.arange(64, device=dev)
    src = torch.where(black.unsqueeze(1), sq ^ 56, sq)
    pieces = torch.gather(nib, 1, src)
    swapped = torch.where(pieces == 0, pieces, torch.where(pieces <= 6, pieces + 6, pieces - 6))
    pieces = torch.where(black.unsqueeze(1), swapped, pieces)
    wk, wq, bk, bq = (cast & 1), (cast >> 1) & 1, (cast >> 2) & 1, (cast >> 3) & 1
    us_k = torch.where(black, bk, wk); us_q = torch.where(black, bq, wq)
    th_k = torch.where(black, wk, bk); th_q = torch.where(black, wq, bq)
    ep_hot = (ep_file.unsqueeze(1) == torch.arange(9, device=dev)).float()     # columns 4..12
    glob = torch.cat([torch.stack([us_k, us_q, th_k, th_q], 1).float(), ep_hot,
                      (half / 100.0).unsqueeze(1), black.float().unsqueeze(1)], 1)
    ep_sq = torch.where(ep_file > 0, 40 + ep_file - 1, torch.full_like(ep_file, 64))
    return pieces, glob, ep_sq


def leaf_value(mode, qmax, vlogits):
    """A new node's value for the side to move, in [-1, 1]: 'q' 2*max Q - 1 (from the Q head,
    already mapped to [-1, 1] in qmax), 'v' the value head's expected win prob mapped to [-1, 1],
    'mix' their mean. The max over ~30 noisy Q estimates is biased upward."""
    if mode == "q":
        return qmax
    v = 2 * value_from_bins(vlogits) - 1
    return v if mode == "v" else 0.5 * (qmax + v)


class TreeStep:
    """World-model expansion of up to B tree leaves as one GPU program: parent states gathered
    from the pool, WorldModel.step, new states written to the pool, then each leaf's legal-move
    priors, Q and value. The same operations as MarsTreeRS._step_rs (so the same numbers), but
    on CUDA captured once as a graph per batch bucket and replayed: one host->device copy of a
    packed input row per leaf, one replay, one device->host copy of the outputs, instead of
    hundreds of kernel launches and several synchronisations per batch.

    Rows past the batch repeat the first leaf's inputs and write their state to the pool's
    scratch slot, so padding never touches a real node and never feeds the model a fake board.
    """
    L = 256                     # >= the most legal moves of any chess position (218)
    K = 75                      # key 35, parent key 35, check, n legal, ply, parent slot, new slot

    def __init__(self, eng, B, graph):
        self.eng, self.B, dev = eng, B, eng.device
        pin = dev.type == "cuda"
        self.h_in = torch.zeros(B, self.K + self.L, dtype=torch.long, pin_memory=pin)
        self.h_out = torch.zeros(B, 2 * self.L + 1 + int(bool(getattr(eng, "drift_diag", False))), pin_memory=pin)
        self.last_drift = None
        self.d_in = self.h_in.to(dev) if pin else self.h_in
        self.arange = torch.arange(self.L, device=dev)
        self.graph = None
        if graph:
            sc = eng.pool.scratch                   # warm-up and capture touch only the scratch row
            self.d_in.zero_(); self.d_in[:, 72] = 1; self.d_in[:, 73] = sc; self.d_in[:, 74] = sc
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(3):
                    self._body()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad():
                self.d_out = self._body()

    def _body(self):
        eng, x, B, L = self.eng, self.d_in, self.B, self.L
        pa, ga, _ = decode_board_graph(torch.cat([x[:, :35], x[:, 35:70]]))
        chk, cnt, ply, ps, ns = x[:, 70], x[:, 71], x[:, 72], x[:, 73], x[:, 74]
        extra = torch.stack([chk.float(), cnt.float() / 64.0], 1)
        state = [tuple(t.index_select(0, ps) for t in st) for st in eng.pool.layers]
        with torch.autocast(eng.device.type, dtype=torch.bfloat16, enabled=eng.amp):
            (pol, q, vl, _, dr), new = eng.wm.step(state, pa[:B], ga[:B], extra, pa[B:], ply)
        for st, nw in zip(eng.pool.layers, new):
            for t, v in zip(st, nw):
                t.index_copy_(0, ns, v.to(t.dtype))
        # MarsTreeRS._heads on a fixed-width padded legal-move table
        mask = self.arange.unsqueeze(0) < cnt.unsqueeze(1)
        codes = x[:, self.K:]
        idx = move_index(codes, ga[:B, 14].bool().unsqueeze(1).expand_as(codes))
        lg = pol.float().gather(1, idx).masked_fill(~mask, float("-inf"))
        pr = torch.softmax(lg, 1)
        qv = (2 * torch.sigmoid(q.float().gather(1, idx)) - 1).masked_fill(~mask, -2.0)
        out = [pr, qv, leaf_value(eng.leaf, qv.max(1).values, vl).unsqueeze(1)]
        if getattr(eng, "drift_diag", False):           # diagnostics: the drift head's |error| estimate
            out.append(dr.float().reshape(B, 1))
        return torch.cat(out, 1)

    @torch.no_grad()
    def run(self, keys, pkeys, chk, counts, ply, pslot, start, codes):
        """n leaves (numpy, as from gmcore.Tree.select) whose new states go to slots start..
        start+n-1 -> (priors, Q flat in leaf/legal order, values), numpy float32."""
        n, L, K = len(counts), self.L, self.K
        h = self.h_in.numpy()
        h[:n, :35] = keys; h[:n, 35:70] = pkeys
        h[:n, 70] = chk; h[:n, 71] = counts; h[:n, 72] = ply; h[:n, 73] = pslot
        h[:n, 74] = np.arange(start, start + n)
        off = np.r_[0, np.cumsum(counts)]
        row = np.repeat(np.arange(n), counts)
        col = np.arange(len(codes)) - np.repeat(off[:-1], counts)
        h[:n, K:] = 0
        h[row, K + col] = codes
        if n < self.B:
            h[n:] = h[0]
            h[n:, 74] = self.eng.pool.scratch
        if self.graph is not None:
            self.d_in.copy_(self.h_in, non_blocking=True)
            self.graph.replay()
            self.h_out.copy_(self.d_out, non_blocking=True)
            torch.cuda.current_stream().synchronize()
        else:
            self.h_out.copy_(self._body())
        o = self.h_out.numpy()
        mask = np.zeros((n, L), bool); mask[row, col] = True
        if o.shape[1] > 2 * L + 1:
            self.last_drift = o[:n, 2 * L + 1].copy()
        return o[:n, :L][mask], o[:n, L:2 * L][mask], o[:n, 2 * L].copy()


class AnchorStep:
    """MarsTreeRS._anchor_rs as one GPU program: MambaGM on up to B positions, the world
    model primed from its square states, the new states written to the pool, each position's
    legal-move priors, Q and value. Same operations as the eager _anchor_rs (selftest compares
    them); on CUDA captured once per batch bucket and replayed, like TreeStep. Padding rows
    repeat the first position and write their state to the pool's scratch slot."""
    L = 256
    K = 38                      # key 35, n legal, check, new slot

    def __init__(self, eng, B, graph):
        self.eng, self.B, dev = eng, B, eng.device
        pin = dev.type == "cuda"
        self.h_in = torch.zeros(B, self.K + self.L, dtype=torch.long, pin_memory=pin)
        self.h_out = torch.zeros(B, 2 * self.L + 1, pin_memory=pin)
        self.d_in = self.h_in.to(dev) if pin else self.h_in
        self.arange = torch.arange(self.L, device=dev)
        self.graph = None
        if graph:
            sc = eng.pool.scratch
            self.d_in.zero_(); self.d_in[:, 35] = 1; self.d_in[:, 37] = sc
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(3):
                    self._body()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad():
                self.d_out = self._body()

    def _body(self):
        eng, x = self.eng, self.d_in
        pieces, glob, ep = decode_board_graph(x[:, :35])
        cnt, chk, ns = x[:, 35], x[:, 36], x[:, 37]
        extra = torch.stack([chk.float(), cnt.float() / 64.0], 1)
        with torch.autocast(eng.device.type, dtype=torch.bfloat16, enabled=eng.amp):
            pol, q, vl, h, _ = eng.model(pieces, glob, ep, return_hidden=True)
            _, new = eng.wm.prime(h, pieces, glob, extra)
        for st, nw in zip(eng.pool.layers, new):
            for t, v in zip(st, nw):
                t.index_copy_(0, ns, v.to(t.dtype))
        mask = self.arange.unsqueeze(0) < cnt.unsqueeze(1)
        codes = x[:, self.K:]
        idx = move_index(codes, glob[:, 14].bool().unsqueeze(1).expand_as(codes))
        lg = pol.float().gather(1, idx).masked_fill(~mask, float("-inf"))
        pr = torch.softmax(lg, 1)
        qv = (2 * torch.sigmoid(q.float().gather(1, idx)) - 1).masked_fill(~mask, -2.0)
        return torch.cat([pr, qv, leaf_value(eng.leaf, qv.max(1).values, vl).unsqueeze(1)], 1)

    def _pack(self, keys, codes, counts, chk, start):
        n, L, K = len(counts), self.L, self.K
        h = self.h_in.numpy()
        h[:n, :35] = keys; h[:n, 35] = counts; h[:n, 36] = chk
        h[:n, 37] = np.arange(start, start + n)
        off = np.r_[0, np.cumsum(counts)]
        row = np.repeat(np.arange(n), counts)
        col = np.arange(len(codes)) - np.repeat(off[:-1], counts)
        h[:n, K:] = 0
        h[row, K + col] = codes
        if n < self.B:
            h[n:] = h[0]
            h[n:, 37] = self.eng.pool.scratch
        mask = np.zeros((n, L), bool); mask[row, col] = True
        return mask

    def _unpack(self, mask):
        n, L = mask.shape
        o = self.h_out.numpy()
        return o[:n, :L][mask], o[:n, L:2 * L][mask], o[:n, 2 * L].copy()

    @torch.no_grad()
    def launch(self, keys, codes, counts, chk, start, stream):
        """run() without waiting, for deferred anchors: the copies and the replay go on `stream`,
        alongside the world-model steps of the main stream; collect() waits for the outputs.
        Only on CUDA with a captured graph; one call in flight per AnchorStep."""
        self._mask = self._pack(keys, codes, counts, chk, start)
        with torch.cuda.stream(stream):
            self.d_in.copy_(self.h_in, non_blocking=True)
            self.graph.replay()
            self.h_out.copy_(self.d_out, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record(stream)

    def ready(self):
        return self.event.query()

    def collect(self):
        self.event.synchronize()
        return self._unpack(self._mask)

    @torch.no_grad()
    def run(self, keys, codes, counts, chk, start):
        mask = self._pack(keys, codes, counts, chk, start)
        if self.graph is not None:
            self.d_in.copy_(self.h_in, non_blocking=True)
            self.graph.replay()
            self.h_out.copy_(self.d_out, non_blocking=True)
            torch.cuda.current_stream().synchronize()
        else:
            if self.d_in is not self.h_in:
                self.d_in.copy_(self.h_in)
            self.h_out.copy_(self._body())
        return self._unpack(mask)


class MarsTreeRS(MarsTree):
    """MARS-T with the tree in Rust (gmcore.Tree): selection with virtual loss, rules, terminal
    and repetition detection and backup all run natively; Python only moves arrays between the
    tree and the GPU (a few calls per batch, independent of tree depth or batch size).

    graphs=True (the default) runs world-model expansions through TreeStep (one CUDA-graph
    replay per batch), which gives bit-identical steps and searches to the eager _step_rs path
    (graphs=False). The search with every option below off is called v1 here."""

    BUCKETS = (8, 16, 32, 64, 128, 256, 512)

    # v2 options, for long searches. World-model values get worse the more steps they are from
    # their anchor (and are biased low), and a long search grows a deep tree whose values come
    # more and more from such nodes. These start only after p2_after simulations of the current
    # search (and after p2_secs seconds of it, a threshold that does not depend on the node
    # rate), so a search shorter than that is the v1 search, unchanged:
    #   max_ply   a new node more than max_ply world-model steps from its anchor is evaluated
    #             by the evaluator instead (and starts a fresh chain);
    #   rescore   each batch, the `rescore` most visited world-model nodes (>= rescore_min
    #             visits) are re-evaluated by the evaluator and become anchors; the tree's sums
    #             are rebuilt exactly with their new values (gmcore Tree.recompute);
    #   bias      the re-evaluated nodes measure this search's world-model error by step count
    #             (KataGo-style subtree bias correction, here keyed by steps from the anchor);
    #             every other world-model value is corrected by it in the rebuilt sums.
    # reuse keeps the subtree of the moves played since the previous search (every budget;
    # the new root and its shallow world-model nodes are re-evaluated by the evaluator).
    BIAS_BUCKETS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 63))
    # class-level defaults (all off, = v1): subclasses that set their fields without calling __init__
    # (puct_rs.PuctRS) must still find every attribute search() reads
    reuse, p2_after, max_ply, rescore, rescore_min, bias, bias_prior = False, 0, 0, 0, 8.0, False, 32.0
    p2_secs = 0.0
    # smart (v1 loop only): stop once the move is decided (_decided); 0 = off,
    # else the factor the remaining visits are divided by (Lc0's smart pruning factor, 1.33)
    smart = 0.0
    # opt-in smart-stop guards (all off by default = bit-identical):
    #   smart_min_frac > 0: require elapsed >= smart_min_frac * (deadline - t_start) and no #2 Q disagreement
    #   smart_q_lo / smart_q_hi: disallow smart-stop when root Q < smart_q_lo (defending) or > smart_q_hi (converting)
    smart_min_frac, smart_q_lo, smart_q_hi = 0.0, -2.0, 2.0
    # ext (v1 loop only; 0 = off): time extension on an unstable root. The root Q (most-visited move) is noted
    # after a quarter of this search's budget; at the budget (or the deadline), if it has moved by more than ext,
    # the search goes on for ext_mult x the budget more, the deadline stretched by the same factor and capped by
    # ext_cap (an absolute time the UCI loop sets from the clock).
    ext, ext_mult, ext_cap = 0.0, 2.0, None
    # ext_b3 (False = off): a subclass's own extension rule, asked once at the budget or the deadline with no
    # snapshot (PuctRS --ext-dis / --ext-drop); ext keeps its snapshot rule
    ext_b3 = False
    graph_anchors, _last = False, None
    # v3 options: evaluator-grounded MARS-T. Without them the evaluator values only the root's
    # children and the world model everything below, and the world model's error in the tree
    # grows with steps from its anchor (past the 16 plies it was trained on it is
    # extrapolating). v3 keeps the world model for breadth and lets the evaluator value the
    # part of the tree the move choice rests on:
    #   hot_min / hot_frac  a new node whose parent has >= max(hot_min, hot_frac x root visits)
    #             visits is an anchor (evaluator), so the evaluated core grows with the search;
    #   ply_cap   a new node more than ply_cap world-model steps from its anchor is an anchor
    #             (always on, unlike v2's max_ply which starts after p2_secs);
    #   defer     anchors below the root's children are queued and evaluated in batches of up
    #             to defer_max between world-model batches; their selections keep virtual loss
    #             and are backed up exactly when the evaluation lands (gmcore Tree.resolve).
    #             async_anchors runs those batches on a second CUDA stream instead. It is off
    #             by default: the evaluator takes the GPU and slows the world-model batches a
    #             lot, and side-stream searches can return NaN root values (likely cause: every
    #             graph is captured on torch's one default capture stream, so all of them bake
    #             in the same cuBLAS workspace, and two replaying at once on two streams
    #             overwrite it; replayed one after the other, async == sync exactly);
    #   reanchor_every / reanchor_k  every N batches the k most visited world-model nodes in the
    #             hot region are re-evaluated (priors, Q, value) and their value change is put
    #             into the sums above them exactly (Tree.reanchor apply=True);
    #   verify_at / verify_k / verify_replies / verify_len  once, at that fraction of the
    #             move's time, the world-model nodes on the lines of the verify_k most visited
    #             root moves (and of verify_replies replies to each) are re-evaluated the same
    #             way, so the rest of the search moves visits off any line that does not hold up.
    # All off (the defaults) = the v1/v2 search above, unchanged (the v3 loop never runs).
    # sbias (v1 and v3 loops; 0 = off): a world-model node's value and Q are corrected by sbias x
    # the mean (world model - evaluator) leaf value at its step count from the anchor, as measured
    # in MARS-T trees: (first step, last step, bias).
    SBIAS = ((1, 1, -0.009), (2, 3, -0.018), (4, 7, -0.017), (8, 12, -0.029), (13, 16, -0.045),
             (17, 63, -0.045))
    sbias, _sb = 0.0, None
    v3_after = 0.0
    _ground, ground_min = [], 0.0
    hot_min = hot_frac = float("inf")
    ply_cap, defer, defer_max, defer_cap, defer_lag = 0, False, 128, 1024, 0
    async_anchors = False
    # a batch of queued evaluations waits for defer_min items (or for the search to need it):
    # each batch costs a GPU sync, so one per world-model batch slows the search badly
    defer_min = 64
    reanchor_every, reanchor_k = 0, 64
    verify_at, verify_k, verify_replies, verify_len = 0.0, 3, 3, 12

    def __init__(self, *args, graphs=True, leaf="q", reuse=False, p2_after=0, max_ply=0,
                 rescore=0, rescore_min=8.0, bias=False, bias_prior=32.0, graph_anchors=False,
                 p2_secs=0.0, hot_min=float("inf"), hot_frac=float("inf"), ply_cap=0, defer=False,
                 defer_max=128, defer_cap=1024, defer_lag=0, reanchor_every=0, reanchor_k=64,
                 verify_at=0.0, verify_k=3, verify_replies=3, verify_len=12, async_anchors=False, defer_min=64,
                 sbias=0.0, v3_after=0.0, ground="", ground_min=0.0, lcb=0.0, uw="", vmean=False,
                 drift=False, **kw):
        super().__init__(*args, **kw)
        self.sbias = float(sbias)
        self.v3_after = float(v3_after)
        # grounding: a re-anchored world-model node's measured error corrects every world-model
        # node below it on its chain by beta[k] x that error (k plies down; ':' or ','-separated
        # beta[1], beta[2], ...; the last entry holds beyond), exactly, in Rust (Tree.reanchor)
        g = [float(x) for x in str(ground).replace(":", ",").split(",") if x.strip()] if ground else []
        self._ground = [0.0] + g if g else []
        self.ground_min = float(ground_min)
        if self.sbias:
            self._sb = np.zeros(64, np.float32)
            for lo, hi, b in self.SBIAS:
                self._sb[lo:hi + 1] = self.sbias * b
        self.hot_min, self.hot_frac, self.ply_cap = float(hot_min), float(hot_frac), int(ply_cap)
        self.defer, self.defer_max, self.defer_cap, self.defer_lag = bool(defer), int(defer_max), int(defer_cap), int(defer_lag)
        self.reanchor_every, self.reanchor_k = int(reanchor_every), int(reanchor_k)
        self.async_anchors = bool(async_anchors)
        self.defer_min = int(defer_min)
        self.verify_at, self.verify_k, self.verify_replies, self.verify_len = float(verify_at), int(verify_k), int(verify_replies), int(verify_len)
        if self.v3 and (rescore or bias or max_ply or reuse):
            raise ValueError("v3 options replace v2's rescore / bias / max_ply and do not reuse trees")
        self.graphs = graphs
        self.leaf = leaf
        self.steps = {}
        # v4 options, all off by default:
        #   lcb    the move to play by lower confidence bound, z = lcb (_best_root; 0 off)
        #   uw     backup weights by plies from the anchor, 'w0:w1:w2:...' (w0 anchors and terminal
        #          nodes, the last entry holds beyond; '' off): gmcore Tree.set_weights
        #   vmean  virtual mean instead of virtual loss on in-flight selections: Tree.set_vmean
        #   drift  keep every world-model node's drift-head output (node_drift; diagnostics)
        self.lcb = float(lcb)
        self._wtab = [float(x) for x in str(uw).replace(",", ":").split(":") if x.strip()] if uw else []
        self.vmean = bool(vmean)
        self.drift_diag = bool(drift)
        self.node_drift, self._last_drift = {}, None
        if self.v3 and (self._wtab or self.vmean):
            raise ValueError("uw / vmean are levers of the v1 search loop; v3 options do not take them")
        self.prof = dict.fromkeys(("select", "gpu", "expand", "batches", "leaves"), 0.0)
        self.reuse, self.p2_after, self.max_ply = reuse, p2_after, max_ply
        self.rescore, self.rescore_min, self.bias, self.bias_prior = rescore, rescore_min, bias, bias_prior
        self._last = None                   # (tree, root FEN, plies in the game at the root)
        # evaluator + priming as one CUDA graph (AnchorStep); v3's deferred anchors run on them
        self.graph_anchors = graph_anchors or bool(defer) or bool(self._ground)
        self.p2_secs = p2_secs              # ... and after this many seconds of the search

    @property
    def v3(self):
        return (self.hot_min < float("inf") or self.hot_frac < float("inf") or self.ply_cap > 0
                or self.defer or self.reanchor_every > 0 or self.verify_at > 0)

    def warmup(self):
        """Capture every batch bucket's graph and run one search, before the first timed move."""
        if self.graphs and self.device.type == "cuda":
            for B in self.BUCKETS:
                if (B, self.leaf) not in self.steps:
                    self.steps[(B, self.leaf)] = TreeStep(self, B, graph=True)
            if getattr(self, "graph_anchors", False) or self.defer:
                for B in self.ABUCKETS:
                    self._anchor_step(B)
        self.search(chess.Board(), sims=2048)
        self._last = None

    def _unbias(self, res, ply, counts):
        """World-model expansion results with the static bias (sbias) taken out of each leaf's
        value and Q (clipped to [-1, 1]); unchanged when sbias is off."""
        if self._sb is None or res is None:
            return res
        pr, qv, vv, sl = res
        d = self._sb[np.minimum(ply.astype(np.int64), 63)]
        return (pr, np.clip(qv - np.repeat(d, counts), -1.0, 1.0).astype(np.float32),
                np.clip(vv - d, -1.0, 1.0).astype(np.float32), sl)

    def _step_graph(self, keys, pkeys, pslot, ply, codes, counts, chk):
        n = len(counts)
        start = self.pool.alloc_range(n)
        if start is None:
            return None
        B = next((b for b in self.BUCKETS if b >= n), None)
        if B is None:                               # more leaves than the largest bucket
            self.pool.n -= n
            return self._step_rs(keys, pkeys, pslot, ply, codes, counts, chk)
        key = (B, self.leaf)                          # the leaf rule is baked into the graph
        if key not in self.steps:
            self.steps[key] = TreeStep(self, B, graph=self.device.type == "cuda")
        pr, qv, val = self.steps[key].run(keys, pkeys, chk, counts, ply, pslot, start, codes)
        if self.drift_diag:
            self._last_drift = self.steps[key].last_drift
        self.wm_steps += n
        return pr, qv, val, np.arange(start, start + n, dtype=np.int32)

    def _heads(self, pol, q, glob, codes, counts, vl=None):
        """-> priors (softmax over each leaf's legal moves), Q in [-1, 1], leaf values, all
        flat in leaf/legal order (numpy float32), computed on the device."""
        n = len(counts)
        L = max(1, int(counts.max()))
        off = np.r_[0, np.cumsum(counts)]
        row = np.repeat(np.arange(n), counts)
        col = np.arange(len(codes)) - np.repeat(off[:-1], counts)
        pad = np.zeros((n, L), np.int64); pad[row, col] = codes
        mask = np.zeros((n, L), bool); mask[row, col] = True
        pad_t, mask_t = torch.from_numpy(pad).to(self.device), torch.from_numpy(mask).to(self.device)
        idx = move_index(pad_t, glob[:, 14].bool().unsqueeze(1).expand_as(pad_t))
        lg = pol.float().gather(1, idx).masked_fill(~mask_t, float("-inf"))
        pr = torch.softmax(lg, 1)
        qv = (2 * torch.sigmoid(q.float().gather(1, idx)) - 1).masked_fill(~mask_t, -2.0)
        val = leaf_value(self.leaf, qv.max(1).values, vl)
        return (pr[mask_t].cpu().numpy().astype(np.float32), qv[mask_t].cpu().numpy().astype(np.float32),
                val.cpu().numpy().astype(np.float32))

    ABUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)

    def _anchor_step(self, B):
        key = ("anchor", B, self.leaf)
        if key not in self.steps:
            graph = self.device.type == "cuda"
            try:
                self.steps[key] = AnchorStep(self, B, graph=graph)
            except Exception as e:                  # capture failed: same code, eagerly
                print(f"info string anchor graph B={B} not captured ({type(e).__name__}: {e}); eager", flush=True)
                self.steps[key] = AnchorStep(self, B, graph=False)
        return self.steps[key]

    @torch.no_grad()
    def _anchor_rs(self, keys, codes, counts, chk):
        n = len(counts)
        if getattr(self, "graph_anchors", False) and n <= self.ABUCKETS[-1]:
            start = self.pool.alloc_range(n)
            if start is not None:
                B = next(b for b in self.ABUCKETS if b >= n)
                pr, qv, val = self._anchor_step(B).run(keys, codes, counts, chk, start)
                self.anchors += n
                return pr, qv, val, np.arange(start, start + n, dtype=np.int32)
        kt = torch.from_numpy(np.ascontiguousarray(keys)).to(self.device)
        pieces, glob, ep = decode_board(kt)
        extra = torch.from_numpy(np.stack([chk.astype(np.float32), counts.astype(np.float32) / 64.0], 1)).to(self.device)
        slots = self.pool.alloc(len(counts))
        with torch.autocast(self.device.type, dtype=amp_dtype(), enabled=self.amp):
            pol, q, vl, h, _ = self.model(pieces, glob, ep, return_hidden=True)
            if slots is not None:
                _, state = self.wm.prime(h, pieces, glob, extra)
                self.pool.put(slots, state)
        pr, qv, val = self._heads(pol, q, glob, codes, counts, vl)
        self.anchors += len(counts)
        sl = slots.cpu().numpy().astype(np.int32) if slots is not None else np.full(len(counts), -1, np.int32)
        return pr, qv, val, sl

    @torch.no_grad()
    def _step_rs(self, keys, pkeys, pslot, ply, codes, counts, chk):
        slots = self.pool.alloc(len(counts))
        if slots is None:
            return None
        n = len(counts)
        kt = torch.from_numpy(np.ascontiguousarray(np.concatenate([keys, pkeys]))).to(self.device)
        pa, ga, _ = decode_board(kt)
        extra = torch.from_numpy(np.stack([chk.astype(np.float32), counts.astype(np.float32) / 64.0], 1)).to(self.device)
        state = self.pool.gather(torch.from_numpy(pslot.astype(np.int64)).to(self.device))
        plyt = torch.from_numpy(ply.astype(np.int64)).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            (pol, q, vl, _, _), state = self.wm.step(state, pa[:n], ga[:n], extra, pa[n:], plyt)
        self.pool.put(slots, state)
        pr, qv, val = self._heads(pol, q, ga[:n], codes, counts, vl)
        self.wm_steps += n
        return pr, qv, val, slots.cpu().numpy().astype(np.int32)

    def _reanchor(self, tree, sel):
        """Re-evaluate the world-model nodes of a wm_nodes() result with the evaluator; they
        become anchors. -> (plies, old values, new values) for the bias estimate."""
        ids, keys, chk, codes, counts, ply = sel
        ids = np.frombuffer(ids, np.uint32)
        if not len(ids):
            return None
        keys = np.frombuffer(keys, np.uint8).reshape(len(ids), 35)
        codes = np.frombuffer(codes, "<u2").astype(np.int64)
        counts = np.frombuffer(counts, "<u2").astype(np.int64)
        pr, qv, val, sl = self._anchor_rs(keys, codes, counts, np.frombuffer(chk, np.uint8))
        old = tree.reanchor(ids.tolist(), pr.tolist(), qv.tolist(), sl.tolist(), val.tolist())
        return np.frombuffer(ply, "<u2").astype(np.int64), np.asarray(old, np.float64), val.astype(np.float64)

    def _bias_vec(self):
        """Per world-model step count, the measured mean (world model - evaluator) value, shrunk
        towards 0 by bias_prior pseudo-samples; [] until any sample exists."""
        s, c = self._bsum, self._bcnt
        if not c.any():
            return []
        out = np.zeros(64, np.float32)
        for k, (lo, hi) in enumerate(self.BIAS_BUCKETS):
            out[lo:hi + 1] = s[k] / (c[k] + self.bias_prior)
        return out.tolist()

    def _add_bias(self, res):
        if res is None:
            return
        ply, old, new = res
        for k, (lo, hi) in enumerate(self.BIAS_BUCKETS):
            m = (ply >= lo) & (ply <= hi)
            self._bsum[k] += float((old[m] - new[m]).sum()); self._bcnt[k] += int(m.sum())

    def _keep(self, tree, board):
        """With keep_special (off by default, which drops the tree), a move played without a search
        (single reply, Syzygy) keeps the tree it was re-rooted to for the next search."""
        if getattr(self, "keep_special", False) and tree is not None:
            self._last = (tree, board.fen(), list(board.move_stack))

    def _reused_tree(self, board):
        """The previous search's tree re-rooted at `board`, if `board` follows from that root
        by the moves played since (and the pool compacted to the kept nodes), else None."""
        last, self._last = self._last, None
        if last is None:
            return None
        tree, fen, stack = last
        k = len(board.move_stack) - len(stack)
        # the same game: the new move list extends the one searched last (same FEN alone could
        # be a transposition with another history, whose repetition flags would not hold)
        if not 1 <= k <= 4 or board.move_stack[:len(stack)] != stack:
            return None
        b = board.copy()
        moves = [b.pop() for _ in range(k)][::-1]
        if b.fen() != fen:
            return None
        try:
            if CHESS960:                           # castling: gmcore's Chess960 code (b is the old root here)
                codes = []
                for m in moves:
                    codes.append(m.from_square | m.to_square << 6 | 5 << 12 if b.is_castling(m) else move_code(m.uci()))
                    b.push(m)
            else:
                codes = [move_code(m.uci()) for m in moves]
            old = tree.reroot(codes, history_fens(board))
            if old is None:
                return None
            n = len(old)
            self._last_kept_slots = old            # for tests
            # chunked, in place: old is ascending (gmcore), so old[i] >= i and every row is read
            # before anything overwrites it; the gather's temporary stays small
            assert all(x < y for x, y in zip(old, old[1:]))
            for s in range(0, n, 4096):
                idx = torch.tensor(old[s:s + 4096], dtype=torch.long, device=self.device)
                for st in self.pool.layers:
                    for t in st:
                        t[s:s + len(idx)] = t.index_select(0, idx)
            self.pool.n = n
            return tree
        except Exception as e:                     # never lose a game to reuse: search fresh
            print(f"info string tree reuse failed ({type(e).__name__}: {e}); fresh search", flush=True)
            return None

    def search(self, board, sims=None, deadline=None):
        budget = sims or self.sims
        self.anchors = self.wm_steps = 0
        self.node_drift = {}
        legal = list(board.legal_moves)
        tree = self._reused_tree(board) if self.reuse else None
        if not legal:
            return None, {}
        if len(legal) == 1:
            self._keep(tree, board)
            return legal[0], {"single": True}
        for m in legal:
            if board.gives_check(m):
                b = board.copy(stack=False); b.push(m)
                if b.is_checkmate():
                    return m, {"mate1": True, "value": 1.0}
        tbm = self.helper._tb_move(board)
        if tbm is not None:
            self._keep(tree, board)
            return tbm, {"tablebase": True}
        if self.v3:
            return self._search_v3(board, budget, deadline)
        self._bsum, self._bcnt = np.zeros(len(self.BIAS_BUCKETS)), np.zeros(len(self.BIAS_BUCKETS))
        reused = rescored = 0
        if tree is not None:
            # the new root and every world-model node down to the anchor depth: evaluator values,
            # as a fresh search would have them (their subtrees' statistics are kept)
            try:
                self._reanchor(tree, tree.wm_nodes(0, 0.0, self.anchor_depth))
                tree.recompute()
                reused = len(tree)
            except Exception as e:
                print(f"info string tree reuse failed ({type(e).__name__}: {e}); fresh search", flush=True)
                tree = None
        if tree is None:
            self.pool.reset()
            tree = gmcore.Tree(board.fen(), history_fens(board))
            rc = np.asarray(tree.root_legal(), np.int64)
            rk = np.frombuffer(tree.root_key(), np.uint8).reshape(1, 35)
            self._cur_tree, self._cur_ids = tree, [0]
            pr, qv, _, sl = self._anchor_rs(rk, rc, np.array([len(rc)]), np.array([board.is_check()], np.uint8))
            tree.expand_root(pr.tolist(), qv.tolist(), int(sl[0]))
        self._v4_tree(tree)
        budget = self._reuse_budget(tree, budget)
        self.last_tree = tree
        self._cur_tree = tree
        done = 0
        stopped = False
        t_start = time.time()
        budget0, snap, ext_info = budget, None, None
        while True:
            if done >= budget or (deadline and time.time() > deadline and done > 0):
                if ext_info is None and (self.ext and snap is not None or self.ext_b3):
                    ext_info = self._extend(tree, snap, done, budget0, deadline, t_start)
                    if ext_info.get("on"):
                        budget, deadline = ext_info.pop("budget"), ext_info.pop("deadline")
                        continue
                break
            if self.ext and snap is None and done >= budget0 // 4:
                snap = self._root_q(tree)
            nb = min(self._select_n(), budget - done)
            p2 = (bool(self.max_ply or self.rescore) and done >= self.p2_after
                  and (self.p2_secs <= 0 or time.time() - t_start >= self.p2_secs))
            mp = self.max_ply if (p2 and self.max_ply) else 65535
            t0 = time.perf_counter()
            ids, anc, psl, ply, keys, pkeys, chk, codes, counts = unpack(
                tree.select(nb, self.cpuct, self.vloss, self.anchor_depth, mp))
            n = len(ids)
            t1 = time.perf_counter()
            if n:
                lane = np.repeat(np.arange(n), counts)
                prior = np.zeros(len(codes), np.float32); q0 = np.zeros(len(codes), np.float32)
                vals = np.zeros(n, np.float32); slots = np.full(n, -1, np.int32)
                for sel, is_anchor in ((anc, True), (~anc, False)):
                    if not sel.any():
                        continue
                    li = np.nonzero(sel)[0]
                    ent = np.isin(lane, li)
                    res = None
                    if not is_anchor:
                        step = self._step_graph if self.graphs else self._step_rs
                        self._last_drift = None
                        res = self._unbias(step(keys[li], pkeys[li], psl[li], ply[li], codes[ent], counts[li], chk[li]),
                                           ply[li], counts[li])
                        if self.drift_diag and res is not None and self._last_drift is not None:
                            self.node_drift.update(zip(ids[li].tolist(), self._last_drift.tolist()))
                    if res is None:                 # an anchor, or the state pool is full
                        self._cur_ids = ids[li].tolist()
                        res = self._anchor_rs(keys[li], codes[ent], counts[li], chk[li])
                        uw = getattr(self, "_uw_cur", None)     # V10 U1 (PuctRS --uw): these leaves' backup weights
                        if uw is not None:
                            self._uw_cur = None
                            assert len(uw) == len(li), (len(uw), len(li))
                            tree.set_leaf_uw(ids[li].tolist(), uw.tolist())
                    pr, qv, vv, sl = res
                    prior[ent], q0[ent], vals[li], slots[li] = pr, qv, vv, sl
                t2 = time.perf_counter()
                tree.expand(ids.tolist(), prior.tolist(), q0.tolist(), slots.tolist(), vals.tolist())
            else:
                t2 = time.perf_counter()
                tree.expand([], [], [], [], [])
            if p2 and self.rescore:
                res = self._reanchor(tree, tree.wm_nodes(self.rescore, self.rescore_min))
                if res is not None:
                    rescored += len(res[0])
                    self._add_bias(res)
                tree.recompute(self._bias_vec() if self.bias else [])
            P = self.prof
            P["select"] += t1 - t0; P["gpu"] += t2 - t1; P["expand"] += time.perf_counter() - t2
            P["batches"] += 1; P["leaves"] += n
            done += nb
            if self.smart and deadline and done >= 2 * self.batch and self._decided(tree, done, t_start, deadline, budget):
                stopped = True
                break
        codes_r, nv, wv = tree.root_stats()
        best, qbest = self._best_root(tree, nv, wv)
        mv = chess.Move.from_uci(_uci(codes_r[best]))
        if self.reuse:
            self._last = (tree, board.fen(), list(board.move_stack))
        info = {"value": qbest, "visits": int(nv[best]),
                "evals": self.anchors, "wm_steps": self.wm_steps, "nodes": len(tree)}
        if reused or rescored:
            info.update(reused=reused, rescored=rescored)
        if stopped:
            info["smart_stop"] = round(time.time() - t_start, 3)
        if ext_info is not None and ext_info.get("on"):
            info["ext_sims"] = done - ext_info["at"]          # visits added by the extension
            info["ext_dq"] = ext_info["dq"]
            if "why" in ext_info:
                info["ext_why"] = ext_info["why"]
        if self.bias and self._bcnt.any():
            info["bias"] = [round(float(x), 4) for x in self._bsum / (self._bcnt + self.bias_prior)]
        return mv, info

    def _select_n(self):
        """Leaves per select: the batch (PuctRS's evaluation cache takes more)."""
        return self.batch

    def _reuse_budget(self, tree, budget):
        """Visits this search adds: the budget (PuctRS --nodes-total counts a reused tree's visits)."""
        return budget

    def _root_q(self, tree):
        """Q of the most-visited root move, w / n (the value search() reports without lcb)."""
        _, nv, wv = tree.root_stats()
        nv = np.asarray(nv, np.float64)
        b = int(np.argmax(nv))
        return float(np.asarray(wv, np.float64)[b] / max(nv[b], 1e-9))

    def _extend(self, tree, snap, done, budget0, deadline, t_start):
        """Time extension (ext): whether to search on. -> {"on": False} or {"on": True, budget, deadline, at, dq}."""
        dq = abs(self._root_q(tree) - snap)
        if dq <= self.ext:
            return {"on": False}
        budget = done + int(self.ext_mult * budget0)
        if deadline:
            deadline = t_start + (1.0 + self.ext_mult) * (deadline - t_start)
            if self.ext_cap:
                deadline = min(deadline, self.ext_cap)
            if deadline <= time.time():
                return {"on": False}
        return {"on": True, "budget": budget, "deadline": deadline, "at": done, "dq": round(dq, 4)}

    def _v4_tree(self, tree):
        """The v4 options on a tree about to be searched, fresh or reused: backup weights,
        virtual mean (both off: nothing is called)."""
        if self._wtab:
            tree.set_weights(self._wtab)
        if self.vmean:
            tree.set_vmean(True)

    def _best_root(self, tree, nv, wv):
        """The move to play and its Q. Most visits by default; with lcb > 0 (v4: KataGo's
        LCB move choice / Ceres' best-Q rule) the best lower confidence bound
        q - lcb x sd / sqrt(n) among root moves with at least a quarter of the top visit count,
        sd from the values backed up through that move. Q is the weighted mean when backup
        weights are set (Tree.set_weights), else w / n."""
        nv = np.asarray(nv, np.float64)
        wv = np.asarray(wv, np.float64)
        best = int(np.argmax(nv))
        if not self.lcb and not self._wtab:
            return best, float(wv[best] / max(nv[best], 1e-9))
        ws, w2 = (np.asarray(x, np.float64) for x in tree.root_stats_w())
        den = np.where(ws > 0, ws, 1e-9)
        q = wv / den
        if self.lcb and len(nv) > 1:
            var = np.maximum(w2 / den - q * q, 0.0)
            lcb = q - self.lcb * np.sqrt(var / np.maximum(nv, 1.0))
            lcb[nv < 0.25 * nv[best]] = -np.inf
            best = int(np.argmax(lcb))
        return best, float(q[best])

    def _decided(self, tree, done, t_start, deadline, budget):
        """Early stop (smart): the most visited root move leads the
        second by more visits than the rest of this search could add (at this search's own node
        rate, to the deadline or the budget, divided by smart), so more search cannot change the
        move; the clock banks the time for later moves.
        Opt-in guards (smart_min_frac / smart_q_lo / smart_q_hi; all off by default = bit-identical)."""
        now = time.time()
        guarded = self.smart_min_frac > 0.0 or self.smart_q_lo > -1.5 or self.smart_q_hi < 1.5
        if guarded and getattr(self, "proven", False):
            bs = tree.root_bounds()[0]
            bs = np.frombuffer(bs, np.uint8) if isinstance(bs, (bytes, bytearray)) else np.asarray(bs, np.uint8)
            if (bs == 2).any():
                return True
        if self.smart_min_frac > 0.0 and (now - t_start) < self.smart_min_frac * max(deadline - t_start, 0.0):
            return False
        _, nv_raw, wv_raw = tree.root_stats()
        nv = np.asarray(nv_raw, np.float64)
        if len(nv) < 2:
            return True
        if guarded:
            idx2 = np.argpartition(nv, -2)[-2:]
            top_i, sec_i = (int(idx2[1]), int(idx2[0])) if nv[idx2[1]] >= nv[idx2[0]] else (int(idx2[0]), int(idx2[1]))
            wv = np.asarray(wv_raw, np.float64)
            q_top = float(wv[top_i] / max(nv[top_i], 1e-9))
            if q_top < self.smart_q_lo or q_top > self.smart_q_hi:
                return False
            if self.smart_min_frac > 0.0 and nv[sec_i] >= 16.0:
                q_sec = float(wv[sec_i] / max(nv[sec_i], 1e-9))
                if q_sec > q_top + 0.03:
                    return False
        rate = done / max(now - t_start, 1e-6)
        left = min(rate * max(deadline - now, 0.0), budget - done) / self.smart
        a, b = np.partition(nv, -2)[-2:]
        return bool(b - a > left)


    # v3 loop. Evaluations of queued nodes (deferred leaves 'leaf', hot re-anchors 're', verification
    # 'ver') run in batches of up to defer_max through the per-bucket anchor path (_anchor_rs,
    # graphed on CUDA) on the main stream, between world-model batches; a batch lands defer_lag
    # polls later (0: at the next one). With async_anchors (off: see above) a batch instead goes
    # through one AnchorStep of its own (self._astep), launched on a side CUDA stream while
    # world-model batches run on the main one. One batch is in flight at a time.

    def _search_v3(self, board, budget, deadline):
        self.pool.reset()
        tree = gmcore.Tree(board.fen(), history_fens(board))
        rc = np.asarray(tree.root_legal(), np.int64)
        rk = np.frombuffer(tree.root_key(), np.uint8).reshape(1, 35)
        pr, qv, _, sl = self._anchor_rs(rk, rc, np.array([len(rc)]), np.array([board.is_check()], np.uint8))
        tree.expand_root(pr.tolist(), qv.tolist(), int(sl[0]))
        self.last_tree = tree
        if self._ground:
            tree.set_ground(self._ground)
        self._q = []                     # queued: (kind, id, key (35,) uint8, legal codes, in_check)
        self._busy = set()               # ids queued or in flight as 're' / 'ver'
        self._fly = None                 # the launch in flight
        self._st = dict.fromkeys(("launches", "deferred", "reanchored", "verified", "waits", "sync",
                                  "cancelled", "batches", "lanes", "t_sel", "t_wm", "t_anc"), 0)
        if self.async_anchors and self.device.type == "cuda" and getattr(self, "_side", None) is None:
            self._side = torch.cuda.Stream()
        hot_on = self._hot_pair()
        cap_on = self.ply_cap if self.ply_cap > 0 else 65535
        # v3_after: the hot rule, ply cap and re-anchoring start only after that many seconds of
        # the search; before, it is the v1 search (world model below the root's children)
        gated = self.v3_after <= 0
        hot, cap = (hot_on, cap_on) if gated else ((float("inf"), float("inf")), 65535)
        done = batches = 0
        verified = self.verify_at <= 0
        t_start = time.time()
        while done < budget:
            now = time.time()
            if deadline and now > deadline and done > 0:
                break
            if not gated and now - t_start >= self.v3_after:
                hot, cap, gated = hot_on, cap_on, True
            self._poll(tree)
            if not verified and ((now - t_start) >= self.verify_at * (deadline - t_start) if deadline
                                 else done >= self.verify_at * budget):
                self._queue(tree.line_nodes(self.verify_k, self.verify_replies, self.verify_len), "ver", front=True)
                verified = True
            nb = min(self.batch, budget - done)
            # profile: seconds per phase, lanes per select
            t0 = time.time()
            ids, anc, psl, ply, keys, pkeys, chk, codes, counts = unpack(
                tree.select(nb, self.cpuct, self.vloss, self.anchor_depth, cap, *hot))
            n = len(ids)
            self._st["t_sel"] += time.time() - t0
            self._st["batches"] += 1
            self._st["lanes"] += n
            if n:
                lane = np.repeat(np.arange(n), counts)
                off = np.r_[0, np.cumsum(counts)]
                prior = np.zeros(len(codes), np.float32); q0 = np.zeros(len(codes), np.float32)
                vals = np.zeros(n, np.float32); slots = np.full(n, -1, np.int32)
                later = np.zeros(n, bool)
                wm = ~anc
                stepped = False
                if wm.any():
                    li = np.nonzero(wm)[0]
                    ent = np.isin(lane, li)
                    step = self._step_graph if self.graphs else self._step_rs
                    t0 = time.time()
                    res = self._unbias(step(keys[li], pkeys[li], psl[li], ply[li], codes[ent], counts[li], chk[li]),
                                       ply[li], counts[li])
                    self._st["t_wm"] += time.time() - t0
                    if res is None:             # state pool full: these are evaluator anchors now
                        anc = np.ones(n, bool)
                    else:
                        prior[ent], q0[ent], vals[li], slots[li] = res
                        stepped = True
                if anc.any():
                    li = np.nonzero(anc)[0]
                    # deferred while world-model work goes on; a batch with no world-model work
                    # (the first one: the root's children) is evaluated at once
                    if self.defer and stepped:
                        for j in li:
                            self._q.append(("leaf", int(ids[j]), keys[j], codes[off[j]:off[j + 1]], int(chk[j])))
                        later[li] = True
                        self._st["deferred"] += len(li)
                    else:
                        ent = np.isin(lane, li)
                        t0 = time.time()
                        prior[ent], q0[ent], vals[li], slots[li] = self._anchor_rs(keys[li], codes[ent], counts[li], chk[li])
                        uw = getattr(self, "_uw_cur", None)     # V10 U1 (PuctRS --uw): these leaves' backup weights
                        if uw is not None:
                            self._uw_cur = None
                            assert len(uw) == len(li), (len(uw), len(li))
                            tree.set_leaf_uw(ids[li].tolist(), uw.tolist())
                        self._st["t_anc"] = self._st.get("t_anc", 0) + time.time() - t0
                        self._st["sync"] += len(li)
                now_ = ~later
                ent = np.isin(lane, np.nonzero(now_)[0])
                tree.expand(ids[now_].tolist(), prior[ent].tolist(), q0[ent].tolist(), slots[now_].tolist(),
                            vals[now_].tolist(), ids[later].tolist())
            else:
                tree.expand([], [], [], [], [])
            batches += 1
            if self.reanchor_every and gated and batches % self.reanchor_every == 0:
                self._queue(tree.wm_nodes(self.reanchor_k, self._hot_thr(tree)), "re")
            self._launch()
            # nothing new to search while every free path ends in a deferred leaf, or too many
            # selections wait: evaluate what is queued (even under defer_min) and let it land
            if not n or tree.deferred_info()[0] > self.defer_cap:
                self._launch(force=True)
                if self._fly is not None:
                    self._st["waits"] += 1
                    self._poll(tree, block=True)
                    self._launch()
            done += nb
        self._finish(tree, cancel=bool(deadline))
        codes_r, nv, wv = tree.root_stats()
        best = int(np.argmax(nv))
        mv = chess.Move.from_uci(_uci(codes_r[best]))
        info = {"value": float(wv[best] / max(nv[best], 1e-9)), "visits": int(nv[best]),
                "evals": self.anchors, "wm_steps": self.wm_steps, "nodes": len(tree), **self._st}
        return mv, info

    def _hot_pair(self):
        """(hot_min, hot_frac) for Tree.select, whose threshold is max(hot_min, hot_frac x root
        visits): an unset one must not block the other (inf, inf = the rule off)."""
        inf = float("inf")
        if self.hot_min == inf and self.hot_frac == inf:
            return inf, inf
        return (0.0 if self.hot_min == inf else self.hot_min), (0.0 if self.hot_frac == inf else self.hot_frac)

    def _hot_thr(self, tree):
        """Visits at which a node counts as hot (Tree.select's rule; 8 if hot is off)."""
        hm, hf = self._hot_pair()
        if self.ground_min > 0:                 # grounding's own re-anchor threshold
            return self.ground_min
        t = max(hm, hf * float(np.sum(tree.root_stats()[1])))
        return t if t < float("inf") else 8.0

    def _queue(self, sel, kind, front=False):
        """Queue the world-model nodes of a wm_nodes / line_nodes result for re-evaluation."""
        its = []
        for it in _items(sel):
            if it[0] not in self._busy:
                self._busy.add(it[0])
                its.append((kind,) + it)
        self._q = its + self._q if front else self._q + its

    @staticmethod
    def _pack_items(take):
        keys = np.stack([t[2] for t in take])
        codes = np.concatenate([t[3] for t in take]).astype(np.int64)
        counts = np.array([len(t[3]) for t in take], np.int64)
        chk = np.array([t[4] for t in take], np.uint8)
        return keys, codes, counts, chk

    def _async_step(self):
        st = getattr(self, "_astep", None)
        if st is None or st.B != self.defer_max:
            try:
                st = AnchorStep(self, self.defer_max, graph=True)
            except Exception as e:                  # capture failed: launches run synchronously
                print(f"info string async anchor graph not captured ({type(e).__name__}: {e})", flush=True)
                st = AnchorStep(self, self.defer_max, graph=False)
            self._astep = st
        return st

    def _launch(self, force=False):
        """Start the next evaluation of queued nodes if none is in flight and defer_min are
        queued (or force, or verification is first in the queue)."""
        if self._fly is not None or not self._q:
            return
        if not force and len(self._q) < self.defer_min and self._q[0][0] != "ver":
            return
        take, self._q = self._q[:self.defer_max], self._q[self.defer_max:]
        keys, codes, counts, chk = self._pack_items(take)
        n = len(take)
        self._st["launches"] += 1
        if self.async_anchors and self.device.type == "cuda" and self.graphs:
            start = self.pool.alloc_range(n)
            st = self._async_step()
            if start is not None and st.graph is not None:
                st.launch(keys, codes, counts, chk, start, self._side)
                self.anchors += n
                self._fly = (take, st, np.arange(start, start + n, dtype=np.int32), 0)
                return
            if start is not None:
                self.pool.n -= n
        # the default (and CPU, eager, or no free slot): evaluate now on the main stream (the
        # per-bucket path); the result lands after defer_lag polls
        t0 = time.time()
        self._fly = (take, None, self._anchor_rs(keys, codes, counts, chk), 0)
        self._st["t_anc"] = self._st.get("t_anc", 0) + time.time() - t0

    def _poll(self, tree, block=False):
        """Apply the launch in flight if it has landed (or wait for it). -> applied."""
        if self._fly is None:
            return False
        take, st, res, age = self._fly
        if st is None:
            if not block and age < self.defer_lag:
                self._fly = (take, st, res, age + 1)
                return False
            pr, qv, val, sl = res
        else:
            if not block and not st.ready():
                return False
            pr, qv, val = st.collect()
            sl = res
        self._fly = None
        self._apply(tree, take, pr, qv, val, sl)
        return True

    def _apply(self, tree, take, pr, qv, val, sl):
        counts = np.array([len(t[3]) for t in take], np.int64)
        off = np.r_[0, np.cumsum(counts)]
        leaf = np.array([t[0] == "leaf" for t in take])
        sl = np.asarray(sl, np.int32)
        for is_leaf in (True, False):
            k = np.nonzero(leaf == is_leaf)[0]
            if not len(k):
                continue
            ent = np.concatenate([np.arange(off[j], off[j + 1]) for j in k])
            ids = [take[j][1] for j in k]
            args = (ids, pr[ent].tolist(), qv[ent].tolist(), sl[k].tolist(), val[k].tolist())
            if is_leaf:
                tree.resolve(*args)
            else:
                tree.reanchor(*args, True, bool(self._ground))
                self._busy.difference_update(ids)
                for j in k:
                    self._st["verified" if take[j][0] == "ver" else "reanchored"] += 1

    def _finish(self, tree, cancel):
        """End of search: nothing may stay deferred. cancel (a timed search): queued work is
        dropped, the launch in flight is waited for (one evaluation at most), and selections
        still waiting are withdrawn exactly (Tree.cancel_deferred). Otherwise everything queued
        is evaluated (a fixed-budget search ends with every simulation counted)."""
        if cancel:
            self._q = []
            self._poll(tree, block=True)
            self._st["cancelled"] += tree.cancel_deferred()
        else:
            while self._fly is not None or self._q:
                self._poll(tree, block=True)
                self._launch(force=True)
        self._busy.clear()
        assert tree.deferred_info()[0] == 0, "deferred selections left after the search"


def _items(sel):
    """A wm_nodes / line_nodes result -> [(id, key (35,) uint8, legal codes int64, in_check)]."""
    ids, keys, chk, codes, counts, _ = sel
    ids = np.frombuffer(ids, np.uint32)
    if not len(ids):
        return []
    keys = np.frombuffer(keys, np.uint8).reshape(len(ids), 35)
    codes = np.frombuffer(codes, "<u2").astype(np.int64)
    counts = np.frombuffer(counts, "<u2").astype(np.int64)
    chk = np.frombuffer(chk, np.uint8)
    off = np.r_[0, np.cumsum(counts)]
    return [(int(ids[k]), keys[k], codes[off[k]:off[k + 1]], int(chk[k])) for k in range(len(ids))]


def unpack(sel):
    """gmcore.Tree.select's byte buffers -> numpy arrays."""
    ids, anc, psl, ply, keys, pkeys, chk, codes, counts = sel
    ids = np.frombuffer(ids, np.uint32)
    n = len(ids)
    return (ids, np.frombuffer(anc, np.uint8).astype(bool), np.frombuffer(psl, np.int32),
            np.frombuffer(ply, np.uint16), np.frombuffer(keys, np.uint8).reshape(n, 35),
            np.frombuffer(pkeys, np.uint8).reshape(n, 35), np.frombuffer(chk, np.uint8),
            np.frombuffer(codes, "<u2").astype(np.int64), np.frombuffer(counts, "<u2").astype(np.int64))


def _uci(code):
    fr, to, pr = code & 63, (code >> 6) & 63, code >> 12
    if pr == 5:                                     # Chess960 castling: king to its rook's square (UCI_Chess960)
        return chess.square_name(fr) + chess.square_name(to)
    return chess.square_name(fr) + chess.square_name(to) + ("", "n", "b", "r", "q")[pr]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--wm", required=True)
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cpuct", type=float, default=1.8)
    ap.add_argument("--anchor-depth", type=int, default=1)
    ap.add_argument("--pool", type=int, default=0, help="state pool slots (default max(16000, sims + 512))")
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--timed", action="store_true")
    ap.add_argument("--python-tree", action="store_true", help="the Python tree instead of gmcore.Tree")
    ap.add_argument("--eager", action="store_true", help="eager world-model expansions (no CUDA graphs)")
    # v2 options (MarsTreeRS class comments); all off = v1
    ap.add_argument("--reuse", action="store_true", help="keep the subtree of the moves played")
    ap.add_argument("--p2-after", type=int, default=0, help="simulations before --max-ply, --rescore, --bias start")
    ap.add_argument("--p2-secs", type=float, default=0.0, help="seconds before --max-ply, --rescore, --bias start")
    ap.add_argument("--max-ply", type=int, default=0, help="world-model steps from an anchor before re-anchoring (0 off)")
    ap.add_argument("--rescore", type=int, default=0, help="world-model nodes re-evaluated per batch (0 off)")
    ap.add_argument("--rescore-min", type=float, default=8.0)
    ap.add_argument("--bias", action="store_true", help="correct world-model values by the measured error")
    ap.add_argument("--graph-anchors", action="store_true", help="anchors as one CUDA graph per batch bucket")
    # v3 options (MarsTreeRS class comments); all off = v1
    ap.add_argument("--hot-min", type=float, default=float("inf"), help="anchor children of nodes with >= this many visits")
    ap.add_argument("--hot-frac", type=float, default=float("inf"), help="... and >= this share of the root's visits")
    ap.add_argument("--ply-cap", type=int, default=0, help="like --max-ply but not delayed by --p2-after/--p2-secs (0 off)")
    ap.add_argument("--defer", action="store_true", help="evaluate anchors below the root's children in queued batches")
    ap.add_argument("--defer-max", type=int, default=128)
    ap.add_argument("--defer-cap", type=int, default=1024)
    ap.add_argument("--reanchor-every", type=int, default=0, help="re-evaluate hot world-model nodes every N batches")
    ap.add_argument("--reanchor-k", type=int, default=64)
    ap.add_argument("--verify-at", type=float, default=0.0, help="share of the move's time at which to verify (0 off)")
    ap.add_argument("--verify-k", type=int, default=3)
    ap.add_argument("--verify-replies", type=int, default=3)
    ap.add_argument("--verify-len", type=int, default=12)
    ap.add_argument("--defer-min", type=int, default=64)
    ap.add_argument("--async-anchors", action="store_true", help="queued evaluations on a side CUDA stream (slower; MarsTreeRS comments)")
    ap.add_argument("--sbias", type=float, default=0.0, help="world-model values corrected by this x the measured bias (0 off)")
    ap.add_argument("--v3-after", type=float, default=0.0, help="hot rule, ply cap and re-anchoring start after this many seconds (0: at once)")
    ap.add_argument("--ground", default="", help="grounding beta[1]:beta[2]:... (needs --reanchor-every; '' off)")
    ap.add_argument("--ground-min", type=float, default=0.0, help="grounding: re-anchor world-model nodes with at least this many visits")
    # v4 options (MarsTreeRS.__init__); all off = v1
    ap.add_argument("--leaf", default="q", choices=("q", "v", "mix"), help="leaf value: 2 max Q - 1 (q), the value head (v), their mean (mix)")
    ap.add_argument("--lcb", type=float, default=0.0, help="play the best lower confidence bound at the root, z = this (0 off)")
    ap.add_argument("--uw", default="", help="backup weights by plies from the anchor, w0:w1:... ('' off)")
    ap.add_argument("--vmean", action="store_true", help="virtual mean instead of virtual loss on in-flight selections")
    a = ap.parse_args()
    a.depth = 0
    device = torch.device(a.device)
    cls = MarsTreeRS if (gmcore is not None and not a.python_tree) else MarsTree
    kw = {} if cls is MarsTree else {"graphs": not a.eager, "reuse": a.reuse, "p2_after": a.p2_after,
                                     "max_ply": a.max_ply, "rescore": a.rescore,
                                     "rescore_min": a.rescore_min, "bias": a.bias,
                                     "graph_anchors": a.graph_anchors, "p2_secs": a.p2_secs,
                                     "hot_min": a.hot_min, "hot_frac": a.hot_frac, "ply_cap": a.ply_cap,
                                     "defer": a.defer, "defer_max": a.defer_max, "defer_cap": a.defer_cap,
                                     "reanchor_every": a.reanchor_every, "reanchor_k": a.reanchor_k,
                                     "verify_at": a.verify_at, "verify_k": a.verify_k,
                                     "verify_replies": a.verify_replies, "verify_len": a.verify_len,
                                     "async_anchors": a.async_anchors, "defer_min": a.defer_min,
                                     "sbias": a.sbias, "v3_after": a.v3_after,
                                     "ground": a.ground, "ground_min": a.ground_min,
                                     "leaf": a.leaf, "lcb": a.lcb, "uw": a.uw, "vmean": a.vmean}
    eng = cls(load(a.ckpt, device), load_wm(a.wm, device), device, sims=a.sims, batch=a.batch,
              cpuct=a.cpuct, anchor_depth=a.anchor_depth, pool=a.pool or None, syzygy=a.syzygy, **kw)
    uci_loop(eng, a, "MARS-T")


if __name__ == "__main__":
    main()

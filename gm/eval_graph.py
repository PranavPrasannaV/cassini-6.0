"""Evaluator inference on a batch of positions as one CUDA-graph replay: the evaluator-side
counterpart of mars_tree.TreeStep, used by PUCT on the Rust tree (puct_rs.py) and alpha-beta
(ab_gm.py).

Per position in: the 35-byte board key, its legal-move codes. Out: priors (softmax of the policy
head over the legal moves), Q in [-1, 1] per legal move (2 * sigmoid(Q head) - 1, the mover's
view) and the leaf value (mars_tree.leaf_value). The numbers are those of MarsTreeRS._anchor_rs
+ _heads (same decoder output, same autocast forward, same head arithmetic); fair_bench.py
checks graphed against eager on the GPU, and selftest() checks the code on the CPU.

Rows past the batch repeat the first position (reads only: the evaluator has no state to touch).
"""
import os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from loader import move_index  # noqa: E402
from mars_tree import decode_board_graph, leaf_value  # noqa: E402
from model import amp_dtype  # noqa: E402


class EvalStep:
    L = 256                     # >= the most legal moves of any chess position (218)
    K = 36                      # key 35, number of legal moves

    def __init__(self, model, device, B, graph, leaf="q", ptemp=1.0, topk=0, q0k=None):
        self.model, self.device, self.B, self.leaf = model, device, B, leaf
        # topk / q0k (0 / None = off): the policy's top-k legal moves (all of them below k). leaf "qk": the leaf
        # value is 2 max Q over them - 1 (the Q head is trained on BT4's top-8 only); q0k = F: the other moves
        # report Q = leaf value - F, their first-play value in the tree
        self.topk, self.q0k = int(topk), q0k
        assert (leaf != "qk" and q0k is None) or self.topk > 0, (leaf, topk, q0k)
        # ptemp (1.0 = off): policy softmax temperature, priors = softmax(logits / ptemp) over the
        # legal moves (Lc0's PolicyTemperature)
        self.ptemp = float(ptemp)
        self.amp = device.type == "cuda"
        pin = device.type == "cuda"
        self.h_in = torch.zeros(B, self.K + self.L, dtype=torch.long, pin_memory=pin)
        self.h_out = torch.zeros(B, 2 * self.L + 1, pin_memory=pin)
        self.d_in = self.h_in.to(device) if pin else self.h_in
        self.arange = torch.arange(self.L, device=device)
        self.graph = None
        if graph:
            self.d_in.zero_(); self.d_in[:, 35] = 1          # an empty board, one "legal" move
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
        x = self.d_in
        pieces, glob, ep = decode_board_graph(x[:, :35])
        cnt = x[:, 35]
        with torch.autocast(self.device.type, dtype=amp_dtype(), enabled=self.amp):
            pol, q, vl = self.model(pieces, glob, ep)
        mask = self.arange.unsqueeze(0) < cnt.unsqueeze(1)
        codes = x[:, self.K:]
        idx = move_index(codes, glob[:, 14].bool().unsqueeze(1).expand_as(codes))
        lg = pol.float().gather(1, idx)
        if self.ptemp != 1.0:
            lg = lg / self.ptemp
        lg = lg.masked_fill(~mask, float("-inf"))
        pr = torch.softmax(lg, 1)
        qv = (2 * torch.sigmoid(q.float().gather(1, idx)) - 1).masked_fill(~mask, -2.0)
        if self.topk:
            kth = pr.topk(min(self.topk, pr.shape[1]), dim=1).values[:, -1:]
            top = mask & (pr >= kth)
            lv = (leaf_value("q", qv.masked_fill(~top, -2.0).max(1).values, vl) if self.leaf == "qk"
                  else leaf_value(self.leaf, qv.max(1).values, vl))
            if self.q0k is not None:
                qv = torch.where(top | ~mask, qv, (lv - self.q0k).unsqueeze(1))
            return torch.cat([pr, qv, lv.unsqueeze(1)], 1)
        return torch.cat([pr, qv, leaf_value(self.leaf, qv.max(1).values, vl).unsqueeze(1)], 1)

    @torch.no_grad()
    def run(self, keys, counts, codes):
        """n positions (keys (n,35) uint8, counts (n,), codes flat in position order) ->
        (priors, Q flat in position/legal order, values), numpy float32."""
        n, L, K = len(counts), self.L, self.K
        h = self.h_in.numpy()
        h[:n, :35] = keys; h[:n, 35] = counts
        off = np.r_[0, np.cumsum(counts)]
        row = np.repeat(np.arange(n), counts)
        col = np.arange(len(codes)) - np.repeat(off[:-1], counts)
        h[:n, K:] = 0
        h[row, K + col] = codes
        if n < self.B:
            h[n:] = h[0]
        if self.graph is not None:
            self.d_in.copy_(self.h_in, non_blocking=True)
            self.graph.replay()
            self.h_out.copy_(self.d_out, non_blocking=True)
            torch.cuda.current_stream().synchronize()
        else:
            if self.d_in is not self.h_in:
                self.d_in.copy_(self.h_in)
            self.h_out.copy_(self._body())
        o = self.h_out.numpy()
        mask = np.zeros((n, L), bool); mask[row, col] = True
        return o[:n, :L][mask], o[:n, L:2 * L][mask], o[:n, 2 * L].copy()


class GraphedEvaluator:
    """EvalStep per batch bucket, captured on first use; batches above the largest bucket are
    split. graphs=False runs the same code eagerly (the reference the graphs are checked against)."""

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

    def __init__(self, model, device, graphs=True, leaf="q", compile="", compile_buckets=(), ptemp=1.0, topk=0, q0k=None):
        self.model, self.device, self.leaf, self.ptemp = model, device, leaf, float(ptemp)
        self.topk, self.q0k = int(topk), q0k            # see EvalStep; 0 / None = off
        self.graphs = graphs and device.type == "cuda"
        self.steps = {}
        self.calls = self.positions = 0
        # compile ("" = off): the forward through torch.compile in that mode, specialised per bucket
        # (dynamic=False), then captured as a CUDA graph as usual. Outputs differ from eager by bf16
        # rounding (compile_check.py measures how much)
        self.fwd = model
        # CM_BF16W=1: model.bf16_linears before compiling, which removes the per-forward weight casts
        if os.environ.get("CM_BF16W") == "1":
            import importlib
            importlib.import_module(type(model).__module__).bf16_linears(model)
        if compile:
            import torch._dynamo
            import mamba as _MB
            if _MB.INFER_SCAN in ("norot", "norotf"):
                _MB.prime_rot(model)            # makes the norot flag a constant under compile
            for k in ("cache_size_limit", "recompile_limit"):
                if hasattr(torch._dynamo.config, k):
                    setattr(torch._dynamo.config, k, max(32, getattr(torch._dynamo.config, k)))
            self.fwd = torch.compile(model, mode=compile, dynamic=False)
        self.compiled = bool(compile)
        # compile_buckets (() = every bucket): compile only these batch sizes, the rest run the
        # model as is. Each compiled size costs ~30 s of start-up, and nearly every PUCT-RS batch
        # fills bucket 64
        self.compile_buckets = tuple(compile_buckets)

    def _compiled(self, B):
        return self.compiled and (not self.compile_buckets or B in self.compile_buckets)

    def _step(self, n):
        B = next(b for b in self.BUCKETS if b >= n)
        key = (B, self.graphs, self.leaf, self.ptemp) + ((self.topk, self.q0k) if self.topk else ())
        if key not in self.steps:
            fwd = self.fwd if self._compiled(B) else self.model
            self.steps[key] = (EvalStep(fwd, self.device, B, self.graphs, self.leaf, self.ptemp, self.topk, self.q0k)
                               if self.topk else EvalStep(fwd, self.device, B, self.graphs, self.leaf, self.ptemp))
        return self.steps[key]

    def run(self, keys, counts, codes):
        n = len(counts)
        top = self.BUCKETS[-1]
        if n <= top:
            self.calls += 1; self.positions += n
            return self._step(n).run(keys, counts, codes)
        off = np.r_[0, np.cumsum(counts)]
        parts = [self.run(keys[s:s + top], counts[s:s + top], codes[off[s]:off[min(s + top, n)]])
                 for s in range(0, n, top)]
        return tuple(np.concatenate(x) for x in zip(*parts))

"""Evaluator inference on a batch of positions as one CUDA-graph replay: the evaluator-side
counterpart of mars_tree.TreeStep, used by PUCT on the Rust tree (puct_rs.py) and alpha-beta
(ab_gm.py).

Per position in: the 35-byte board key, its legal-move codes. Out: priors (softmax of the policy
head over the legal moves), Q in [-1, 1] per legal move (2 * sigmoid(Q head) - 1, the mover's
view) and the leaf value (mars_tree.leaf_value). The numbers are those of MarsTreeRS._anchor_rs
+ _heads (same decoder output, same autocast forward, same head arithmetic); fair_bench.py
checks graphed against eager on the GPU, and selftest() checks the code on the CPU.

Rows past the batch repeat the first position (reads only: the evaluator has no state to touch).

launch / collect (V10 D1, 2026-11-07): run() split in two, so a batch can be on the GPU while the CPU selects the next
one. GraphedEvaluator keeps a pool of EvalSteps per bucket for them (separate from the steps run() uses); the numbers
are run()'s.

draw (V10 B3, 2026-11-07; off): also P(draw) per position, the softmax of the model's wdl aux head (side to move), as a
fourth output; needs a model built with aux_heads "wdl". Off, the outputs and the arithmetic are as before.
"""
import os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from loader import decode_hist, move_index  # noqa: E402
from mars_tree import decode_board_graph, leaf_value  # noqa: E402
from model import amp_dtype  # noqa: E402


class EvalStep:
    L = 256                     # >= the most legal moves of any chess position (218)
    K = 36                      # key 35, number of legal moves

    def __init__(self, model, device, B, graph, leaf="q", ptemp=1.0, topk=0, q0k=None, draw=False, vh=False,
                 hist_k=0, err_out=False, fast_wdl=False):
        self.model, self.device, self.B, self.leaf = model, device, B, leaf
        self.draw = bool(draw)
        self.fast_wdl = bool(fast_wdl)
        # vh (V10 U1, 2026-11-16; False = off): a 4th output, the value head's own value 2 E[win] - 1 (the leaf value
        # stays the leaf rule's); with leaf "q" its distance from 2 max Q - 1 is U1's uncertainty
        self.vh = bool(vh)
        self.err_out = bool(err_out)
        self.hist_k = int(hist_k)
        assert (int(self.draw) + int(self.vh) + int(self.err_out)) <= 1, "draw, vh and err_out are separate 4th outputs"
        core = getattr(model, "_orig_mod", model)
        if (self.draw or self.leaf == "wdl") and not self.fast_wdl:
            assert getattr(core, "wdl_head", None) is not None, "draw / leaf=wdl needs a model with aux_heads wdl"
        if self.err_out:
            assert getattr(core, "err_head", None) is not None, "err_out needs a model with aux_heads err"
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
        self.h_out = torch.zeros(B, (self.L if self.fast_wdl else 2 * self.L) + 1 + self.draw + self.vh + self.err_out, pin_memory=pin)
        self.d_in = self.h_in.to(device) if pin else self.h_in
        if self.hist_k > 1:
            self.h_hist = torch.zeros(B, self.hist_k - 1, 35, dtype=torch.uint8, pin_memory=pin)
            self.h_rep = torch.zeros(B, dtype=torch.long, pin_memory=pin)
            self.d_hist = self.h_hist.to(device) if pin else self.h_hist
            self.d_rep = self.h_rep.to(device) if pin else self.h_rep
        else:
            self.h_hist = self.h_rep = self.d_hist = self.d_rep = None
        self.arange = torch.arange(self.L, device=device)
        self.graph = None
        if graph:
            self.d_in.zero_(); self.d_in[:, 35] = 1          # an empty board, one "legal" move
            if self.d_hist is not None:
                self.d_hist.zero_(); self.d_rep.zero_()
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
        hkw = {}
        if self.hist_k > 1:
            hp, hm = decode_hist(self.d_hist, glob[:, 14].bool())
            hkw = {"hist": hp, "hist_mask": hm, "rep": self.d_rep}
        if self.fast_wdl:
            pol, wl = self.model(pieces, glob, ep, **hkw) if hkw else self.model(pieces, glob, ep)
            mask = self.arange.unsqueeze(0) < cnt.unsqueeze(1)
            codes = x[:, self.K:]
            idx = move_index(codes, glob[:, 14].bool().unsqueeze(1).expand_as(codes))
            lg = pol.float().gather(1, idx)
            if self.ptemp != 1.0:
                lg = lg / self.ptemp
            lg = lg.masked_fill(~mask, float("-inf"))
            pr = torch.softmax(lg, 1)
            wp = torch.softmax(wl.float(), 1)
            lv = wp[:, 0] - wp[:, 2]
            if self.draw:
                return torch.cat([pr, lv.unsqueeze(1), wp[:, 1:2]], 1)
            return torch.cat([pr, lv.unsqueeze(1)], 1)
        need_wdl = self.draw or self.leaf == "wdl"
        wl = el = None
        with torch.autocast(self.device.type, dtype=amp_dtype(), enabled=self.amp):
            if need_wdl or self.err_out:
                core = getattr(self.model, "_orig_mod", self.model)
                core.emit_draw = need_wdl
                core.emit_err = self.err_out
                try:
                    res = self.model(pieces, glob, ep, **hkw)
                finally:
                    core.emit_draw = False
                    core.emit_err = False
                pol, q, vl = res[0], res[1], res[2]
                idx_r = 3
                if need_wdl:
                    wl = res[idx_r]; idx_r += 1
                if self.err_out:
                    el = res[idx_r]
            else:
                pol, q, vl = self.model(pieces, glob, ep, **hkw) if hkw else self.model(pieces, glob, ep)
        mask = self.arange.unsqueeze(0) < cnt.unsqueeze(1)
        codes = x[:, self.K:]
        idx = move_index(codes, glob[:, 14].bool().unsqueeze(1).expand_as(codes))
        lg = pol.float().gather(1, idx)
        if self.ptemp != 1.0:
            lg = lg / self.ptemp
        lg = lg.masked_fill(~mask, float("-inf"))
        pr = torch.softmax(lg, 1)
        qv = (2 * torch.sigmoid(q.float().gather(1, idx)) - 1).masked_fill(~mask, -2.0)
        if self.leaf == "wdl":
            wp = torch.softmax(wl.float(), 1)
            lv = wp[:, 0] - wp[:, 2]
        elif self.topk:
            kth = pr.topk(min(self.topk, pr.shape[1]), dim=1).values[:, -1:]
            top = mask & (pr >= kth)
            lv = (leaf_value("q", qv.masked_fill(~top, -2.0).max(1).values, vl) if self.leaf == "qk"
                  else leaf_value(self.leaf, qv.max(1).values, vl))
            if self.q0k is not None:
                qv = torch.where(top | ~mask, qv, (lv - self.q0k).unsqueeze(1))
        else:
            lv = leaf_value(self.leaf, qv.max(1).values, vl)
        if self.draw:
            return torch.cat([pr, qv, lv.unsqueeze(1), torch.softmax(wl.float(), 1)[:, 1:2]], 1)
        if self.vh:
            return torch.cat([pr, qv, lv.unsqueeze(1), leaf_value("v", lv, vl).float().unsqueeze(1)], 1)
        if self.err_out:
            return torch.cat([pr, qv, lv.unsqueeze(1), torch.nn.functional.softplus(el.float().squeeze(-1)).unsqueeze(1)], 1)
        return torch.cat([pr, qv, lv.unsqueeze(1)], 1)

    def _fill_hist(self, n, hist, rep):
        if self.h_hist is None:
            return
        hh = self.h_hist.numpy()
        hr = self.h_rep.numpy()
        if hist is not None:
            hh[:n] = hist
        else:
            hh[:n] = 0
        if rep is not None:
            hr[:n] = rep
        else:
            hr[:n] = 0
        if n < self.B:
            hh[n:] = hh[0]
            hr[n:] = hr[0]

    @torch.no_grad()
    def run(self, keys, counts, codes, hist=None, rep=None):
        """n positions (keys (n,35) uint8, counts (n,), codes flat in position order) ->
        (priors, Q flat in position/legal order, values), numpy float32; with draw/vh/err_out, + 4th output."""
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
        self._fill_hist(n, hist, rep)
        if self.graph is not None:
            self.d_in.copy_(self.h_in, non_blocking=True)
            if self.d_hist is not None:
                self.d_hist.copy_(self.h_hist, non_blocking=True)
                self.d_rep.copy_(self.h_rep, non_blocking=True)
            self.graph.replay()
            self.h_out.copy_(self.d_out, non_blocking=True)
            torch.cuda.current_stream().synchronize()
        else:
            if self.d_in is not self.h_in:
                self.d_in.copy_(self.h_in)
            if self.d_hist is not None and self.d_hist is not self.h_hist:
                self.d_hist.copy_(self.h_hist)
                self.d_rep.copy_(self.h_rep)
            self.h_out.copy_(self._body())
        return self._unpack(n, row, col)

    def _unpack(self, n, row, col):
        L = self.L
        o = self.h_out.numpy()
        if self.fast_wdl:
            pr = o[row, col].copy()
            if self.draw:
                return pr, None, o[:n, L].copy(), o[:n, L + 1].copy()
            return pr, None, o[:n, L].copy()
        mask = np.zeros((n, L), bool); mask[row, col] = True
        if self.draw or self.vh or self.err_out:
            return o[:n, :L][mask], o[:n, L:2 * L][mask], o[:n, 2 * L].copy(), o[:n, 2 * L + 1].copy()
        return o[:n, :L][mask], o[:n, L:2 * L][mask], o[:n, 2 * L].copy()

    @torch.no_grad()
    def launch(self, keys, counts, codes, hist=None, rep=None):
        """run()'s first half: inputs in, the graph replayed, the outputs' copy queued; collect() waits for them. The
        step must not be launched again before its collect()."""
        assert getattr(self, "_pend", None) is None, "EvalStep.launch: previous launch not collected"
        n, K = len(counts), self.K
        h = self.h_in.numpy()
        h[:n, :35] = keys; h[:n, 35] = counts
        off = np.r_[0, np.cumsum(counts)]
        row = np.repeat(np.arange(n), counts)
        col = np.arange(len(codes)) - np.repeat(off[:-1], counts)
        h[:n, K:] = 0
        h[row, K + col] = codes
        if n < self.B:
            h[n:] = h[0]
        self._fill_hist(n, hist, rep)
        if self.graph is not None:
            if getattr(self, "_event", None) is None:
                self._event = torch.cuda.Event()
            self.d_in.copy_(self.h_in, non_blocking=True)
            if self.d_hist is not None:
                self.d_hist.copy_(self.h_hist, non_blocking=True)
                self.d_rep.copy_(self.h_rep, non_blocking=True)
            self.graph.replay()
            self.h_out.copy_(self.d_out, non_blocking=True)
            self._event.record()
        else:
            if self.d_in is not self.h_in:
                self.d_in.copy_(self.h_in)
            if self.d_hist is not None and self.d_hist is not self.h_hist:
                self.d_hist.copy_(self.h_hist)
                self.d_rep.copy_(self.h_rep)
            self.h_out.copy_(self._body())
        self._pend = (n, row, col)

    def collect(self):
        """run()'s second half: -> run()'s outputs for the launched batch."""
        n, row, col = self._pend
        self._pend = None
        if self.graph is not None:
            self._event.synchronize()
        return self._unpack(n, row, col)


class GraphedEvaluator:
    """EvalStep per batch bucket, captured on first use; batches above the largest bucket are
    split. graphs=False runs the same code eagerly (the reference the graphs are checked against)."""

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

    def __init__(self, model, device, graphs=True, leaf="q", compile="", compile_buckets=(), ptemp=1.0, topk=0, q0k=None,
                 draw=False, vh=False, err_out=False):
        self.model, self.device, self.leaf, self.ptemp = model, device, leaf, float(ptemp)
        self.draw = bool(draw)                          # see EvalStep; False = off
        self.vh = bool(vh)                              # see EvalStep; False = off
        self.err_out = bool(err_out)                    # V11: trained value-error head output
        self.hist_k = int(getattr(getattr(model, "cfg", None), "hist_k", 0))
        self.pool = {}                                  # launch / collect: free EvalSteps per bucket key
        self.topk, self.q0k = int(topk), q0k            # see EvalStep; 0 / None = off
        self.graphs = graphs and device.type == "cuda"
        self.steps = {}
        self.calls = self.positions = 0
        # compile ("" = off): the forward through torch.compile in that mode, specialised per bucket
        # (dynamic=False), then captured as a CUDA graph as usual. Outputs differ from eager by bf16
        # rounding (compile_check.py measures how much)
        self.fwd = model
        self.fast_v7 = os.environ.get("CM_FAST_V7", "").strip()
        self.fp8 = 0
        if self.fast_v7:
            assert self.leaf == "wdl" and not self.vh and not self.err_out, "CM_FAST_V7 needs --leaf wdl"
            import fast_v7
            model = fast_v7.make_fast_v7(model, self.fast_v7, device)
            self.model = self.fwd = model
        else:
            # CM_BF16W=1: model.bf16_linears before compiling, which removes the per-forward weight casts
            if os.environ.get("CM_BF16W") == "1":
                import importlib
                importlib.import_module(type(model).__module__).bf16_linears(model)
            # CM_FP8=1 (V10 D3, off by default): the trunk's GEMMs in e4m3 (fp8lin.py), before compiling
            if os.environ.get("CM_FP8") in ("1", "int8") and device.type == "cuda":
                import fp8lin
                self.fp8 = fp8lin.fp8_linears(model, kind="int8" if os.environ.get("CM_FP8") == "int8" else "fp8")
                print(f"info string fp8 linears {self.fp8}", flush=True)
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
        key = (B, self.graphs, self.leaf, self.ptemp) + ((self.topk, self.q0k) if self.topk else ()) + (("draw",) if self.draw else ()) + (("vh",) if self.vh else ()) + (("err",) if self.err_out else ()) + ((("hk", self.hist_k),) if self.hist_k > 1 else ())
        if key not in self.steps:
            fwd = self.fwd if self._compiled(B) else self.model
            dk = (({"draw": True} if self.draw else {}) | ({"vh": True} if self.vh else {})
                  | ({"err_out": True} if self.err_out else {}) | ({"hist_k": self.hist_k} if self.hist_k > 1 else {})
                  | ({"fast_wdl": True} if self.fast_v7 else {}))
            self.steps[key] = (EvalStep(fwd, self.device, B, self.graphs, self.leaf, self.ptemp, self.topk, self.q0k, **dk)
                               if self.topk else EvalStep(fwd, self.device, B, self.graphs, self.leaf, self.ptemp, **dk))
        return self.steps[key]

    def launch(self, keys, counts, codes, hist=None, rep=None):
        """run() in two halves (see EvalStep.launch): -> a handle for collect(). Batches above the largest bucket are split."""
        n = len(counts)
        top = self.BUCKETS[-1]
        if n > top:
            off = np.r_[0, np.cumsum(counts)]
            return [h for s in range(0, n, top)
                    for h in self.launch(keys[s:s + top], counts[s:s + top], codes[off[s]:off[min(s + top, n)]],
                                         hist=hist[s:s + top] if hist is not None else None,
                                         rep=rep[s:s + top] if rep is not None else None)]
        B = next(b for b in self.BUCKETS if b >= n)
        key = (B, self.graphs, self.leaf, self.ptemp) + ((self.topk, self.q0k) if self.topk else ()) + (("draw",) if self.draw else ()) + (("vh",) if self.vh else ()) + (("err",) if self.err_out else ()) + ((("hk", self.hist_k),) if self.hist_k > 1 else ())
        free = self.pool.setdefault(key, [])
        if free:
            st = free.pop()
        else:
            fwd = self.fwd if self._compiled(B) else self.model
            dk = (({"draw": True} if self.draw else {}) | ({"vh": True} if self.vh else {})
                  | ({"err_out": True} if self.err_out else {}) | ({"hist_k": self.hist_k} if self.hist_k > 1 else {})
                  | ({"fast_wdl": True} if self.fast_v7 else {}))
            st = (EvalStep(fwd, self.device, B, self.graphs, self.leaf, self.ptemp, self.topk, self.q0k, **dk)
                  if self.topk else EvalStep(fwd, self.device, B, self.graphs, self.leaf, self.ptemp, **dk))
        st.launch(keys, counts, codes, hist=hist, rep=rep)
        self.calls += 1; self.positions += n
        return [(key, st)]

    def collect(self, handle):
        outs = []
        for key, st in handle:
            outs.append(st.collect())
            self.pool[key].append(st)
        return outs[0] if len(outs) == 1 else tuple(None if x[0] is None else np.concatenate(x) for x in zip(*outs))

    def run(self, keys, counts, codes, hist=None, rep=None):
        n = len(counts)
        top = self.BUCKETS[-1]
        if n <= top:
            self.calls += 1; self.positions += n
            return self._step(n).run(keys, counts, codes, hist=hist, rep=rep)
        off = np.r_[0, np.cumsum(counts)]
        parts = [self.run(keys[s:s + top], counts[s:s + top], codes[off[s]:off[min(s + top, n)]],
                          hist=hist[s:s + top] if hist is not None else None,
                          rep=rep[s:s + top] if rep is not None else None)
                 for s in range(0, n, top)]
        return tuple(None if x[0] is None else np.concatenate(x) for x in zip(*parts))

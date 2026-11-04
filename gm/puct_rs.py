"""PUCT with the same engineering as MARS-T.

PuctGM (puct_gm.py) walks a Python tree and evaluates leaves eagerly, 32 at a time; MARS-T
walks the Rust tree (gmcore.Tree) and expands 64 leaves per CUDA-graph replay. PuctRS is
MarsTreeRS with every node evaluated by MambaGM, through a CUDA-graphed evaluator
(eval_graph.py), on the same tree code, batch, cpuct, virtual loss, leaf rule, mate-in-one
and tablebase handling, so the world model is the only difference between it and MARS-T.

(Every node is an anchor: the Rust tree treats a node whose parent has no state slot as an
anchor, and PuctRS never allocates one.)

    python puct_rs.py --ckpt CKPT [--sims 4000 --batch 64 --timed]        # UCI engine
"""
import argparse, itertools, os, sys, time

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402
from mars_gm import MarsGM, uci_loop  # noqa: E402
from mars_tree import MarsTreeRS  # noqa: E402
from eval_graph import GraphedEvaluator  # noqa: E402
import mars_tree  # noqa: E402


class _NoPool:
    """Stands in for the world-model state pool: never hands out a slot."""
    scratch, n = -1, 0

    def reset(self):
        pass

    def alloc(self, k):
        return None

    def alloc_range(self, k):
        return None


class PuctRS(MarsTreeRS):
    # reuse: keep the subtree of the moves played since the previous search (MarsTreeRS._reused_tree /
    # gmcore Tree.reroot). Every node is an evaluator node, so nothing is re-evaluated and no pool is
    # compacted (no slots); the kept visits count on top of this move's own budget.
    # smart (off = 0): stop a timed search once its move is decided (MarsTreeRS._decided).
    def __init__(self, model, device, sims=4000, batch=64, cpuct=1.8, vloss=1.0, syzygy=None,
                 graphs=True, leaf="q", reuse=False, smart=0.0, compile="", compile_buckets=(), lcb=0.0,
                 ptemp=1.0, tb_tree=0, nncache=0, ext=0.0, ext_mult=2.0, bt4="", q0="head", fpu=0.33,
                 nodes_total=False, rep=0, keep_special=False, topk=8, cpuct_base=38739.0, cpuct_factor=0.0,
                 collide=0, bestq=0.0, ext_dis=0.0, ext_share=0.25, ext_drop=0.0, contempt=0.0):
        # MarsTree.__init__ would build a world-model state pool; set the same fields directly
        self.reuse, self._last, self.smart = bool(reuse), None, float(smart)
        # lcb as in MarsTreeRS._best_root (0 = most visits); backup weights and virtual mean are
        # world-model options and stay off here
        self.lcb, self._wtab, self.vmean, self.drift_diag, self._last_drift = float(lcb), [], False, False, None
        self.model, self.wm, self.device = model, None, device
        self.sims, self.batch, self.cpuct, self.vloss = sims, batch, cpuct, vloss
        self.anchor_depth = 65535
        self.pool = _NoPool()
        self.helper = MarsGM(model, device, syzygy=syzygy)
        self.amp = device.type == "cuda"
        self.anchors = self.wm_steps = 0
        self.graphs, self.leaf, self.steps = graphs, leaf, {}
        self.prof = dict.fromkeys(("select", "gpu", "expand", "batches", "leaves"), 0.0)
        # compile ("" = off): the evaluator's forward through torch.compile (eval_graph), for the
        # batch sizes in compile_buckets (() = all)
        # ptemp (1.0 = off): policy softmax temperature in the graphed evaluator; the eager reference
        # path (graphs=False) has no such knob
        assert graphs or float(ptemp) == 1.0, "ptemp needs the graphed evaluator"
        # all off by default. bt4: Leela's BT4 (lc0 .pb.gz) as the evaluator (bt4_eval.Bt4Evaluator:
        # policy and value, no per-move Q; needs --leaf v --q0 fpu). q0 "fpu": unvisited moves start at the
        # position's value - fpu (a static first-play value, Lc0's reduction with all policy visited)
        # instead of the Q head's estimate ("head"). nodes_total: a fixed-visit search stops at that many
        # visits including a reused tree's (Lc0's go nodes)
        self.q0, self.fpu, self.nodes_total = q0, float(fpu), bool(nodes_total)
        assert q0 in ("head", "fpu", "topk"), q0
        # opt-in: leaf "qk" = 2 max Q over the policy's top --topk moves - 1; q0 "topk" = moves
        # outside them start at the node's value - fpu (both inside the graphed step: eval_graph.EvalStep)
        b1 = leaf == "qk" or q0 == "topk"
        assert not b1 or (graphs and not bt4), "--leaf qk / --q0 topk need the graphed evaluator"
        if bt4:
            assert graphs and leaf == "v" and q0 == "fpu", "--bt4 needs the graphed path, --leaf v and --q0 fpu"
            from bt4_eval import Bt4Evaluator
            self.ev = Bt4Evaluator(bt4, ptemp=ptemp)
        else:
            self.ev = (GraphedEvaluator(model, device, graphs=graphs, leaf=leaf, compile=compile,
                                        compile_buckets=compile_buckets, ptemp=ptemp, topk=int(topk),
                                        q0k=float(fpu) if q0 == "topk" else None) if b1 else
                       GraphedEvaluator(model, device, graphs=graphs, leaf=leaf, compile=compile,
                                        compile_buckets=compile_buckets, ptemp=ptemp))
        # tb_tree (0 = off): probe Syzygy WDL inside the tree at new nodes with at most this many
        # pieces, no castling rights and the 50-move counter just reset (gmcore Tree.set_tb); a hit is
        # an exact terminal, never evaluated. The root keeps its own tablebase move (MarsGM._tb_move)
        self.tb_tree = int(tb_tree)
        if self.tb_tree:
            assert syzygy and os.path.isdir(syzygy), f"--tb-tree needs the Syzygy directory ({syzygy})"
            mars_tree.gmcore.syzygy_open(syzygy)
        # nncache (0 = off): evaluator outputs kept by exact 35-byte board key, across moves and games
        # (an evaluation depends on the key alone), up to this many positions; a leaf already seen skips
        # the GPU, and each select takes enough leaves that ~0.92 of a batch are new, so a call still
        # carries a full compiled bucket
        self.nncache = int(nncache)
        # ext (0 = off): time extension on an unstable root (MarsTreeRS._extend)
        self.ext, self.ext_mult, self.ext_cap = float(ext), float(ext_mult), None
        # rep: gmcore Tree.set_rep_rule. 0 = any earlier occurrence since the last irreversible move is a draw
        # (python-chess is_repetition(2)); 2 = Stockfish's rule (a draw only if the earlier occurrence is inside the
        # tree after the root, else at the 3rd occurrence); 1 = Lc0's TwoFoldDraws (the root counts as inside the
        # tree). A reused tree re-checks its repetition draws at reroot
        assert int(rep) in (0, 1, 2), rep
        self.rep = int(rep)
        # keep_special: keep the reused tree across a single-reply or Syzygy move
        self.keep_special = bool(keep_special)
        # all off by default: cpuct_factor > 0 = Lc0's cpuct growth, cpuct + factor x ln((N + cpuct_base) /
        # cpuct_base), N the node's visits (gmcore Tree.set_cpuct_growth); collide 1 = Lc0's collision rule (a
        # selection that reached a leaf another selection of its batch evaluates is withdrawn, not backed up
        # with that leaf's value; Tree.set_collide); bestq > 0 = Ceres' root pick, the best Q among root moves
        # with at least bestq x the top visit count (0 = most visits)
        self.cpuct_base, self.cpuct_factor = float(cpuct_base), float(cpuct_factor)
        assert int(collide) in (0, 1), collide
        self.collide, self.bestq = int(collide), float(bestq)
        # contempt (0 = off): gmcore Tree.set_contempt, a draw terminal in the tree is worth -contempt to the side to
        # move at the root and +contempt to the other side, instead of 0
        self.contempt = float(contempt)
        assert not (self.bestq and self.lcb), "--bestq and --lcb are two root picks"
        # ext_dis / ext_drop (both 0 = off): time extensions, asked once at the deadline (or the budget), by
        # ext_mult x the time (or visits) spent so far, capped by ext_cap, which the UCI loop sets from the clock.
        # ext_dis > 0 = (i) the best-Q root move among those with >= ext_share x the top visit count is not the
        # most-visited move and beats its Q by more than ext_dis (Lc0 #1310); ext_drop > 0 = (ii) the most-visited
        # move's Q lies more than ext_drop below the value this engine reported on its previous move of the same
        # game (two plies back)
        self.ext_dis, self.ext_share, self.ext_drop = float(ext_dis), float(ext_share), float(ext_drop)
        self.ext_b3 = bool(self.ext_dis or self.ext_drop)
        assert not (self.ext_b3 and self.ext), "--ext (C7) and --ext-dis / --ext-drop are two extension rules"
        self._prev_root, self._stack = None, None
        self._cache, self._hit_ema = {}, 0.0
        self.cache_hits = self.cache_leaves = 0

    def warmup(self):
        top = next(b for b in self.ev.BUCKETS if b >= self.batch)
        for B in self.ev.BUCKETS:
            if self.ev.compiled and B > top:        # never used (select <= batch); each compiles
                break
            self.ev._step(B)
        self.search(chess.Board(), sims=512)

    def _select_n(self):
        if not self.nncache:
            return self.batch
        return int(min(2 * self.batch, max(self.batch, round(0.92 * self.batch / max(0.05, 1.0 - self._hit_ema)))))

    def _anchor_rs(self, keys, codes, counts, chk):
        if mars_tree.CHESS960:                      # Chess960 (opt-in): castling codes -> the network's codes
            codes = mars_tree.net_codes(codes)
        if self.q0 == "fpu":                        # unvisited moves start at value - fpu
            pr, _, val, sl = self._anchor_q0(keys, codes, counts, chk)
            return pr, (np.repeat(val, counts) - self.fpu).astype(np.float32), val, sl
        return self._anchor_q0(keys, codes, counts, chk)

    def _anchor_q0(self, keys, codes, counts, chk):
        if not self.graphs:                         # the eager reference: MarsTreeRS's anchor path
            return super()._anchor_rs(keys, codes, counts, chk)
        if self.nncache:
            return self._cached(keys, codes, counts)
        pr, qv, val = self.ev.run(np.ascontiguousarray(keys), counts, codes)
        self.anchors += len(counts)
        return pr, qv, val, np.full(len(counts), -1, np.int32)

    def _reuse_budget(self, tree, budget):
        if not self.nodes_total:
            return budget
        _, nv, _ = tree.root_stats()                # visits already below the (reused) root
        return max(1, budget - int(round(float(np.sum(nv)))))

    def _cached(self, keys, codes, counts):
        """_anchor_rs through the evaluation cache: new keys, each once, in calls of at most a
        batch; every leaf's outputs then come from the cache."""
        n = len(counts)
        keys = np.ascontiguousarray(keys)
        off = np.r_[0, np.cumsum(counts)]
        kb = [keys[i].tobytes() for i in range(n)]
        C = self._cache
        new, seen = [], set()
        for i, k in enumerate(kb):
            if k not in C and k not in seen:
                seen.add(k); new.append(i)
        for s in range(0, len(new), self.batch):
            part = new[s:s + self.batch]
            pc = counts[part]
            pr, qv, val = self.ev.run(keys[part], pc, np.concatenate([codes[off[i]:off[i + 1]] for i in part]))
            o = np.r_[0, np.cumsum(pc)]
            for j, i in enumerate(part):
                C[kb[i]] = (pr[o[j]:o[j + 1]].copy(), qv[o[j]:o[j + 1]].copy(), val[j])
        self.anchors += len(new)
        hit = n - len(new)
        self.cache_hits += hit; self.cache_leaves += n
        self._hit_ema = 0.9 * self._hit_ema + 0.1 * (hit / max(n, 1))
        ent = [C[k] for k in kb]
        if len(C) > self.nncache:                   # oldest first (dicts keep insertion order)
            for k in list(itertools.islice(C, len(C) - int(0.9 * self.nncache))):
                del C[k]
        return (np.concatenate([e[0] for e in ent]), np.concatenate([e[1] for e in ent]),
                np.array([e[2] for e in ent], np.float32), np.full(n, -1, np.int32))

    def _v4_tree(self, tree):
        super()._v4_tree(tree)
        if self.tb_tree:                            # fresh or reused: before the first select
            tree.set_tb(self.tb_tree)
        if self.rep:                                # fresh: before the first select; reused: already set
            tree.set_rep_rule(self.rep)
        if self.cpuct_factor:                       # a reused tree has them already (setting again = no-op)
            tree.set_cpuct_growth(self.cpuct_base, self.cpuct_factor)
        if self.collide:
            tree.set_collide(self.collide)
        if self.contempt:                           # fresh: before the first select; reused: the same value, a no-op
            tree.set_contempt(self.contempt)

    def _best_root(self, tree, nv, wv):
        if not self.bestq:
            return super()._best_root(tree, nv, wv)
        # Ceres: the best Q among root moves with at least bestq x the top visit count
        nv = np.asarray(nv, np.float64)
        wv = np.asarray(wv, np.float64)
        q = np.where(nv >= self.bestq * nv.max(), wv / np.maximum(nv, 1e-9), -np.inf)
        best = int(np.argmax(q))
        return best, float(q[best])

    def search(self, board, sims=None, deadline=None):
        h0, l0 = self.cache_hits, self.cache_leaves
        if self.ext_b3:
            self._stack = list(board.move_stack)
        mv, info = super().search(board, sims, deadline)
        if self.ext_b3:
            self._prev_root = (self._stack, info.get("value"))
        if self.tb_tree and "nodes" in info:
            info["tb_hits"] = self.last_tree.tb_hits()
        if self.collide and "nodes" in info:
            info["collisions"] = self.last_tree.collisions()
        if self.nncache and self.cache_leaves > l0:
            info["cache_hit"] = round((self.cache_hits - h0) / (self.cache_leaves - l0), 3)
        return mv, info

    def _extend(self, tree, snap, done, budget0, deadline, t_start):
        """The ext_dis / ext_drop rules when set, else --ext (MarsTreeRS._extend). -> {"on": False} or {"on": True,
        budget, deadline, at, dq, why}; dq = the larger of the two margins that fired."""
        if not self.ext_b3:
            return super()._extend(tree, snap, done, budget0, deadline, t_start)
        _, nv, wv = tree.root_stats()
        nv = np.asarray(nv, np.float64)
        q = np.asarray(wv, np.float64) / np.maximum(nv, 1e-9)
        top, why, dq = int(np.argmax(nv)), [], 0.0
        if self.ext_dis:
            qe = np.where(nv >= self.ext_share * nv[top], q, -np.inf)
            b = int(np.argmax(qe))
            if b != top and qe[b] - q[top] > self.ext_dis:
                why.append("dis"); dq = max(dq, float(qe[b] - q[top]))
        if self.ext_drop and self._prev_root is not None:
            ps, pv = self._prev_root
            s = self._stack
            if (pv is not None and s is not None and len(s) == len(ps) + 2 and s[:len(ps)] == ps
                    and q[top] < pv - self.ext_drop):
                why.append("drop"); dq = max(dq, float(pv - q[top]))
        if not why:
            return {"on": False}
        budget = done + int(self.ext_mult * budget0)
        if deadline:
            deadline = t_start + (1.0 + self.ext_mult) * (deadline - t_start)
            if self.ext_cap:
                deadline = min(deadline, self.ext_cap)
            if deadline <= time.time():
                return {"on": False}
        return {"on": True, "budget": budget, "deadline": deadline, "at": done, "dq": round(dq, 4), "why": "+".join(why)}

    def _step_graph(self, *a):
        raise AssertionError("PuctRS has no world-model expansions")

    _step_rs = _step_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="our evaluator (required unless --bt4)")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cpuct", type=float, default=1.8)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--timed", action="store_true")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="keep the subtree of the moves played")
    ap.add_argument("--lcb", type=float, default=0.0, help="play the best lower confidence bound at the root, z = this (0 off)")
    ap.add_argument("--compile", default="", help="torch.compile mode for the evaluator ('' = off)")
    ap.add_argument("--smart", type=float, default=0.0,
                    help="stop when the move is decided; remaining visits divided by this (0 = off)")
    ap.add_argument("--togo", type=int, default=30, help="moves the clock is spread over without movestogo")
    ap.add_argument("--compile-buckets", default="", help="comma list of batch sizes to compile ('' = all)")
    ap.add_argument("--leaf", default="q", choices=("q", "v", "mix", "qk"),
                    help="new leaf value: 2 max Q - 1 (q, default), the value head (v), their mean (mix), "
                         "2 max Q over the policy's top --topk moves - 1 (qk)")
    ap.add_argument("--topk", type=int, default=8, help="the policy top-k of --leaf qk / --q0 topk")
    ap.add_argument("--cpuct-factor", type=float, default=0.0,
                    help="Lc0's cpuct growth, cpuct + F ln((N + base) / base) (0 = off; Lc0 3.894)")
    ap.add_argument("--cpuct-base", type=float, default=38739.0, help="the --cpuct-factor growth base (Lc0 38739)")
    ap.add_argument("--collide", type=int, default=0, choices=(0, 1),
                    help="1 = Lc0's collision rule (withdraw, do not back up, a batch's duplicate selections)")
    ap.add_argument("--bestq", type=float, default=0.0,
                    help="Ceres' root pick, the best Q among moves with >= this x the top visits (0 = most visits)")
    ap.add_argument("--ptemp", type=float, default=1.0, help="policy softmax temperature (1.0 = off)")
    ap.add_argument("--tb-tree", type=int, default=0,
                    help="probe Syzygy inside the tree at nodes with at most this many pieces (0 = off)")
    ap.add_argument("--nncache", type=int, default=0,
                    help="evaluation cache of this many positions, by exact board key (0 = off)")
    ap.add_argument("--ext", type=float, default=0.0,
                    help="search on when the root Q moved by more than this since a quarter of the budget (0 = off)")
    ap.add_argument("--ext-mult", type=float, default=2.0, help="--ext: extra visits, x the move's budget")
    ap.add_argument("--bt4", default="", help="Leela BT4 weights (.pb.gz) as the evaluator, through lc0's bindings")
    ap.add_argument("--q0", default="head", choices=("head", "fpu", "topk"),
                    help="unvisited moves' value: the Q head's (head, default) or the position's value - --fpu; topk "
                         "uses the Q head's inside the policy's top --topk moves, the position's value - --fpu outside")
    ap.add_argument("--fpu", type=float, default=0.33, help="first-play reduction for --q0 fpu (Lc0's 0.33)")
    ap.add_argument("--nodes-total", action="store_true",
                    help="--sims counts a reused tree's visits too (Lc0's go nodes); fixed-visit play only")
    ap.add_argument("--max-budget", type=int, default=100000,
                    help="timed play: the clock's ceiling on a move's visits")
    ap.add_argument("--rep", type=int, default=0, choices=(0, 1, 2),
                    help="repetition rule: 0 any earlier occurrence (default), 1 Lc0's two-fold, 2 Stockfish's")
    # clock v2: mars_gm.Clock2
    ap.add_argument("--clock", default="v1", choices=("v1", "v2"), help="v2: stop on time only and spend saved time")
    ap.add_argument("--clock-df", type=float, default=0.97, help="--clock v2: stop at this share of the move's time")
    ap.add_argument("--clock-incf", type=float, default=1.0, help="--clock v2: share of the increment spent each move")
    ap.add_argument("--clock-cap", type=float, default=0.2, help="--clock v2: cap on a move's share of the time left")
    ap.add_argument("--clock-boost", type=float, default=0.0, help="--clock v2: extra time share for full moves b0..b1")
    ap.add_argument("--clock-b0", type=int, default=20)
    ap.add_argument("--clock-b1", type=int, default=50)
    ap.add_argument("--clock-margin", type=float, default=0.1, help="--clock v2: seconds kept back each move")
    ap.add_argument("--keep-special", action="store_true", help="keep the reused tree across single-reply / Syzygy moves")
    ap.add_argument("--ext-dis", type=float, default=0.0,
                    help="extend when the best-Q root move (>= --ext-share x top visits) beats the "
                         "most-visited one's Q by more than this (0 = off)")
    ap.add_argument("--ext-share", type=float, default=0.25, help="--ext-dis: visit share a best-Q candidate needs")
    ap.add_argument("--ext-drop", type=float, default=0.0,
                    help="extend when root Q is this far below our previous move's value (0 = off)")
    a = ap.parse_args()
    assert bool(a.ckpt) != bool(a.bt4), "exactly one of --ckpt / --bt4"
    a.depth = 0
    device = torch.device(a.device)
    eng = PuctRS(load(a.ckpt, device) if a.ckpt else None, device, sims=a.sims, batch=a.batch, cpuct=a.cpuct,
                 syzygy=a.syzygy, graphs=not a.eager, reuse=a.reuse, lcb=a.lcb, smart=a.smart, compile=a.compile,
                 compile_buckets=tuple(int(x) for x in a.compile_buckets.split(",") if x),
                 leaf=a.leaf, ptemp=a.ptemp, tb_tree=a.tb_tree, nncache=a.nncache, ext=a.ext, ext_mult=a.ext_mult,
                 bt4=a.bt4, q0=a.q0, fpu=a.fpu, nodes_total=a.nodes_total, rep=a.rep, topk=a.topk,
                 keep_special=a.keep_special, cpuct_base=a.cpuct_base, cpuct_factor=a.cpuct_factor,
                 collide=a.collide, bestq=a.bestq, ext_dis=a.ext_dis, ext_share=a.ext_share, ext_drop=a.ext_drop)
    uci_loop(eng, a, "PUCT-RS")


if __name__ == "__main__":
    main()

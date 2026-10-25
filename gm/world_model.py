"""MARS world model: a causal Mamba that steps a line of moves one token at a time, reading
MambaGM-quality policy, Q and value at every ply.

MambaGM is bidirectional over the 64 squares, so every position costs a full 64-token, 16-layer
forward. The world model primes a recurrent state once at an anchor position, then extends it by
one O(1) step per move. It is distilled from MambaGM.

Sequence (training and inference see the same thing):

    [ 64 prime tokens ][ root token ][ move token 1 ] ... [ move token K ]
      MambaGM's final     position 0    position after move 1 ...
      square states       (no delta)

  * Prime tokens: the frozen evaluator's normed square states (B,64,768), projected. At an
    anchor the search runs MambaGM anyway, so the world model starts from the teacher's full
    reading of the position at no extra evaluator cost.
  * Every later token describes an exactly known position (the search always has the board):
      - the exact board delta: for each square whose contents changed (2 for a quiet move,
        3 for en passant, 4 for castling), an embedding of what left and what arrived, so a
        capture never looks like a quiet move;
      - an exact board accumulator: the sum of piece-square embeddings over occupied squares,
        so board content reaches every step undamped and the recurrence never has to carry it;
      - exact features: piece counts, material, in check, legal-move count, castling,
        en passant, halfmove clock, ply index.
    Everything is in the canonical frame of the side to move at that ply, as in MambaGM, so
    the heads use MambaGM's move index space unchanged.
  * Heads at every position from the root on: policy and Q over NUM_MOVES (a square-pair head
    on the exact board, FiLM-conditioned on the latent, plus a full-rank linear head), a
    64-bin HL-Gauss value read from the latent and the exact token together, a projection
    onto MambaGM's pooled embedding (consistency, as in EfficientZero / SPR), and a drift head
    that predicts its own value error against the teacher (for adaptive re-anchoring;
    calibrated against measured drift, not an out-of-distribution detector).

The backbone is engine/mamba.py's Mamba3Block in causal mode (complex rotations, trapezoidal
scan, fused Triton kernel) with real negative-eigenvalue tracking channels, plus SwiGLU.
prime() + step() reproduce forward() exactly (tested by selftest()).

Compressed prime (WMConfig.prime_k, default 64 = the above): the prime scan over 64 tokens is
most of an anchor's world-model cost. prime_k 8 = one token per rank (its 8 square states
concatenated, projected); 2 = the mean and the max over the squares; 0 = no prime at all (the
root token's exact board only).

Think steps (WMConfig.think, default 0 = none): after every position token, K learned "think"
tokens (no board content) let the recurrence compute longer on the same information before the
heads are read at the last of them, each one more O(1) step. Trained with K drawn per batch from
wm_train.py --think-k, so one model can be read at any K <= think.
"""
import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NUM_MOVES, VALUE_BINS, PairHead, SwiGLU  # noqa: E402
from mamba import MambaConfig, Mamba3Block, RMSNorm  # noqa: E402  (engine/, via model.py)
import wm_kernels  # noqa: E402

N_FEAT = 15 + 13 + 2        # glob (15) + board features (13) + in_check, n_legal (2)
SQ = torch.arange(64)
FLIP = SQ ^ 56              # the other side's canonical frame: mirror ranks, swap colours


@dataclass
class WMConfig:
    d_model: int = 768
    n_layer: int = 12
    d_state: int = 32
    n_track: int = 8             # real signed-eigenvalue channels (parity, side to move)
    expand: int = 2
    mlp_mult: float = 2.75
    d_teacher: int = 768
    d_sq: int = 256              # per-square width of the head's board readout
    d_head: int = 128
    max_ply: int = 64
    acc: bool = True             # exact board accumulator in every token
    prime_k: int = 64            # prime tokens (module docstring): 64, 8, 2 or 0
    think: int = 0               # think tokens available after each position (module docstring)
    use_triton_scan: bool = False
    grad_checkpoint: bool = False


def flip_board(pieces, flip=None):
    """Canonical pieces of one side -> the same board in the other side's canonical frame."""
    p = pieces[:, FLIP.to(pieces.device) if flip is None else flip]
    return torch.where(p == 0, p, torch.where(p <= 6, p + 6, p - 6))


def board_features(pieces, val=None):
    """(N,64) canonical pieces -> (N,13): counts of P,N,B,R,Q for us and them (/8), material
    for us, them and the difference (/39)."""
    counts = torch.stack([(pieces == k).sum(1) for k in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11)], 1).float()
    if val is None:
        val = torch.tensor([1, 3, 3, 5, 9], device=pieces.device, dtype=torch.float32)
    us, them = (counts[:, :5] * val).sum(1), (counts[:, 5:] * val).sum(1)
    return torch.cat([counts / 8.0, torch.stack([us, them, us - them], 1) / 39.0], 1)


class WMLayer(nn.Module):
    def __init__(self, cfg: WMConfig, mcfg: MambaConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.mamba = Mamba3Block(mcfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.mlp_mult)

    def forward(self, x):
        x = x + self.mamba(self.norm1(x))
        return x + self.mlp(self.norm2(x))

    def prime(self, x):
        """-> (output, state) with state = (h fp32, du_prev, Bc_prev): the trapezoid's previous
        input kept as its rank-1 factors (gm/wm_kernels.py)."""
        xin = self.norm1(x)
        h, (hs, _) = self.mamba.forward_with_state(xin)
        du, bc = wm_kernels.factored_last(self.mamba, xin[:, -1])
        x = x + h
        return x + self.mlp(self.norm2(x)), (hs.float(), du, bc)

    def step(self, x, state):
        fused = x.is_cuda and wm_kernels.HAS_TRITON and not getattr(self, "reference_step", False)
        h, state = (wm_kernels.step_fused if fused else wm_kernels.step_ref)(self.mamba, self.norm1(x), state)
        x = x + h
        return x + self.mlp(self.norm2(x)), state


class WorldModel(nn.Module):
    def __init__(self, cfg: WMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        mcfg = MambaConfig(d_model=d, n_layer=cfg.n_layer, d_state=cfg.d_state,
                           n_track_state=cfg.n_track, expand=cfg.expand, mimo_p=1,
                           bidirectional=False, use_triton_scan=cfg.use_triton_scan, vocab_size=8)
        # tokens
        assert cfg.prime_k in (64, 8, 2, 0), cfg.prime_k
        if cfg.prime_k:
            self.prime_proj = nn.Linear(cfg.d_teacher * (8 if cfg.prime_k == 8 else 1), d)
            self.prime_pos = nn.Parameter(torch.randn(cfg.prime_k, d) * 0.02)
        self.feat = nn.Linear(N_FEAT, d)
        self.ply = nn.Embedding(cfg.max_ply + 1, d)
        self.d_old = nn.Embedding(13 * 64, d)       # what left a changed square
        self.d_new = nn.Embedding(13 * 64, d)       # what arrived on it
        if cfg.acc:
            self.acc = nn.EmbeddingBag(13 * 64, d, mode="sum")
        self.tok_norm = RMSNorm(d)
        # trunk
        self.layers = nn.ModuleList(WMLayer(cfg, mcfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(d)
        # heads: board readout for the square-pair heads
        self.sq = nn.Embedding(13 * 64, cfg.d_sq)
        self.sq_film = nn.Linear(d, 2 * cfg.d_sq)
        self.sq_film._zero_init = True
        self.sq_norm = RMSNorm(cfg.d_sq)
        self.sq_mlp = SwiGLU(cfg.d_sq, 2.0)
        self.sq_out = RMSNorm(cfg.d_sq)
        self.pol_pair = PairHead(cfg.d_sq, cfg.d_head)
        self.q_pair = PairHead(cfg.d_sq, cfg.d_head)
        self.pol_lin = nn.Linear(d, NUM_MOVES)
        self.q_lin = nn.Linear(d, NUM_MOVES)
        self.value = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, VALUE_BINS))
        self.cons = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2 * cfg.d_teacher))
        self.drift = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, 1))
        # device-resident constants: a step must not copy from the host (CUDA-graph capture)
        self.register_buffer("sq_idx", SQ.clone(), persistent=False)
        self.register_buffer("flip_idx", FLIP.clone(), persistent=False)
        self.register_buffer("mat_val", torch.tensor([1., 3., 3., 5., 9.]), persistent=False)
        self.apply(self._init)
        for layer in self.layers:
            nn.init.normal_(layer.mamba.out_proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(layer.mlp.w3.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
        nn.init.zeros_(self.pol_lin.weight); nn.init.zeros_(self.q_lin.weight)
        if cfg.think:                                 # last, so think = 0 leaves the other inits unchanged
            self.think_tok = nn.Parameter(torch.randn(cfg.think, d))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            if getattr(m, "_zero_init", False):
                nn.init.zeros_(m.weight)
            else:
                nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None and not getattr(m.bias, "_no_reinit", False):
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.Embedding, nn.EmbeddingBag)):
            nn.init.normal_(m.weight, std=0.02)

    def prime_tokens(self, teacher_h):
        """(N,64,d_teacher) MambaGM final square states -> (N,prime_k,d)."""
        k = self.cfg.prime_k
        if k == 0:
            return teacher_h.new_zeros(teacher_h.shape[0], 0, self.cfg.d_model)
        h = teacher_h.to(self.prime_proj.weight.dtype)
        if k == 8:
            h = h.reshape(h.shape[0], 8, -1)                  # canonical a1..h8: one row per rank
        elif k == 2:
            h = torch.stack([h.mean(1), h.amax(1)], 1)
        return self.prime_proj(h) + self.prime_pos

    def board_token(self, pieces, glob, extra, ply, prev=None):
        """One position token. pieces (N,64) canonical for the side to move; glob (N,15);
        extra (N,2) = [in_check, n_legal/64]; ply (N,) long; prev (N,64) = the previous
        position in ITS side's canonical frame (None at the root)."""
        dev = pieces.device
        sq = self.sq_idx
        x = self.feat(torch.cat([glob, board_features(pieces, self.mat_val), extra], 1)) + self.ply(ply.clamp(max=self.cfg.max_ply))
        if self.cfg.acc:
            x = x + self.acc(pieces * 64 + sq, per_sample_weights=(pieces > 0).to(self.acc.weight.dtype))
        if prev is not None:
            pf = flip_board(prev, self.flip_idx)
            changed = pf != pieces
            w, idx = changed.to(torch.float32).topk(4, dim=1)          # <= 4 squares change
            old = torch.gather(pf, 1, idx) * 64 + idx
            new = torch.gather(pieces, 1, idx) * 64 + idx
            x = x + ((self.d_old(old) + self.d_new(new)) * w.unsqueeze(-1).to(x.dtype)).sum(1)
        return x

    def heads(self, y, tok, pieces):
        """y (N,d) normed trunk output; tok (N,d) the position's own token; pieces (N,64).
        -> policy logits, Q logits (N,NUM_MOVES), value-bin logits (N,64), consistency
        embedding (N,2*d_teacher), predicted |value error| (N,)."""
        z = self.sq(pieces * 64 + self.sq_idx)                                   # (N,64,d_sq)
        s, b = self.sq_film(y).unsqueeze(1).chunk(2, dim=-1)
        z = z * (1 + s) + b
        z = self.sq_out(z + self.sq_mlp(self.sq_norm(z)))
        pol = self.pol_pair(z) + self.pol_lin(y)
        q = self.q_pair(z) + self.q_lin(y)
        v = self.value(torch.cat([y, self.tok_norm(tok)], -1))
        return pol, q, v, self.cons(y), self.drift(y.detach()).squeeze(-1)

    def forward(self, teacher_h, pieces, glob, extra, think=0):
        """teacher_h (B,64,dt); pieces (B,T,64); glob (B,T,15); extra (B,T,2), T = K+1
        positions (root first). Heads for every position, flattened to (B*T, ...). think: K
        think tokens after every position, heads read at the last of them."""
        B, T = pieces.shape[:2]
        dev = pieces.device
        ply = torch.arange(T, device=dev).repeat(B)
        P = pieces.reshape(B * T, 64)
        prev = torch.cat([P[:1], P[:-1]], 0)       # row r-1; ply-0 rows are handled below
        tok = self.board_token(P, glob.reshape(B * T, 15), extra.reshape(B * T, 2), ply, prev)
        root = self.board_token(pieces[:, 0], glob[:, 0], extra[:, 0], ply[:B] * 0)
        tok = tok.view(B, T, -1).clone()
        tok[:, 0] = root
        xt = self.tok_norm(tok)
        if think:
            th = self.think_tok[:think].to(xt.dtype)
            xt = torch.cat([xt.unsqueeze(2), th.expand(B, T, think, th.shape[-1])], 2).reshape(B, T * (think + 1), -1)
        x = torch.cat([self.prime_tokens(teacher_h), xt], 1)
        for layer in self.layers:
            if self.cfg.grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        y = self.norm(x[:, self.cfg.prime_k:])
        if think:
            y = y.view(B, T, think + 1, -1)[:, :, -1]
        elif self.cfg.think and self.training:     # K = 0 steps: keep think_tok in the graph (DDP)
            y = y + 0.0 * self.think_tok.sum()
        return self.heads(y.reshape(B * T, -1), tok.reshape(B * T, -1), P)

    @torch.no_grad()
    def prime(self, teacher_h, pieces, glob, extra, think=0):
        """Anchor: -> (heads at the anchor position, state). state = per-layer SSM states."""
        ply = torch.zeros(pieces.shape[0], dtype=torch.long, device=pieces.device)
        tok = self.board_token(pieces, glob, extra, ply)
        x = torch.cat([self.prime_tokens(teacher_h), self.tok_norm(tok).unsqueeze(1)], 1)
        if think:
            th = self.think_tok[:think].to(x.dtype)
            x = torch.cat([x, th.expand(x.shape[0], think, th.shape[-1])], 1)
        state = []
        for layer in self.layers:
            x, st = layer.prime(x)
            state.append(st)
        return self.heads(self.norm(x[:, -1]), tok, pieces), state

    @torch.no_grad()
    def step(self, state, pieces, glob, extra, prev, ply, think=0):
        """Extend each line by one move: pieces/glob/extra describe the position after the
        move, prev the position before it, ply (N,) its distance from the anchor; then think
        more steps on think tokens."""
        tok = self.board_token(pieces, glob, extra, ply, prev)
        x = self.tok_norm(tok)
        for k in range(think + 1):
            if k:
                x = self.think_tok[k - 1].to(x.dtype).expand_as(x)
            new = []
            for layer, st in zip(self.layers, state):
                x, st = layer.step(x, st)
                new.append(st)
            state = new
        return self.heads(self.norm(x), tok, pieces), state


class StepRunner:
    """Runs WorldModel.step for a fixed set of lines, eagerly or as CUDA-graph replays.

    The recurrent state lives in the runner (for graphs, in the captured graph's own static
    buffers, so a ply copies only the small per-line inputs, never the multi-MB state). Lines
    keep their rows for the whole rollout; finished lines are simply no longer read (fixed
    shapes are what make the graph replayable). Graphs are captured lazily per batch bucket.
    """

    # Every bucket's graph runs on views of one state buffer of the largest size: buckets never
    # run at the same time, and a private state per bucket costs gigabytes at thousands of lines.
    # Larger rollout sets are chunked.
    BUCKETS = (32, 64, 128, 256, 512, 1024, 2048)
    MAX_LINES = BUCKETS[-1]

    def __init__(self, wm, device, graphs=True, amp=True):
        self.wm, self.device = wm, device
        self.graphs = graphs and device.type == "cuda"
        self.amp = amp and device.type == "cuda"
        self.cache = {}
        self.cur = None
        self.state_buf = None

    def _step(self, state, pieces, glob, extra, prev, ply):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            return self.wm.step(state, pieces, glob, extra, prev, ply)

    def _capture(self, B):
        dev = self.device
        g = {"pieces": torch.zeros(B, 64, dtype=torch.long, device=dev),
             "glob": torch.zeros(B, 15, device=dev), "extra": torch.zeros(B, 2, device=dev),
             "prev": torch.zeros(B, 64, dtype=torch.long, device=dev),
             "ply": torch.ones(B, dtype=torch.long, device=dev)}
        cfg = self.wm.cfg
        d_inner = cfg.expand * cfg.d_model
        if self.state_buf is None:
            M = self.MAX_LINES
            self.state_buf = [(torch.zeros(M, d_inner, cfg.d_state, device=dev),
                               torch.zeros(M, d_inner, device=dev), torch.zeros(M, cfg.d_state, device=dev))
                              for _ in range(cfg.n_layer)]
        g["state"] = [tuple(t[:B] for t in st) for st in self.state_buf]

        def body():
            heads, new = self._step(g["state"], g["pieces"], g["glob"], g["extra"], g["prev"], g["ply"])
            for old, nw in zip(g["state"], new):
                for o, t in zip(old, nw):
                    if o.data_ptr() != t.data_ptr():     # the fused step updates h, du in place
                        o.copy_(t)
            return heads
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                body()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            g["heads"] = body()
        g["graph"] = graph
        return g

    def load(self, state, n):
        """Take over the primed state of n lines (rows of state)."""
        self.n = n
        if not self.graphs:
            self.state = state
            return
        B = next((b for b in self.BUCKETS if b >= n), None)
        if B is None:
            raise ValueError(f"{n} lines > largest graph bucket {self.BUCKETS[-1]}")
        if B not in self.cache:
            self.cache[B] = self._capture(B)
        self.cur = self.cache[B]
        for old, new in zip(self.cur["state"], state):
            for o, t in zip(old, new):
                o[:n].copy_(t)

    @torch.no_grad()
    def step(self, pieces, glob, extra, prev, ply):
        """One move for all n lines -> heads (n rows)."""
        if not self.graphs:
            heads, self.state = self._step(self.state, pieces, glob, extra, prev, ply)
            return heads
        g, n = self.cur, self.n
        g["pieces"][:n].copy_(pieces); g["glob"][:n].copy_(glob); g["extra"][:n].copy_(extra)
        g["prev"][:n].copy_(prev); g["ply"][:n].copy_(ply)
        g["graph"].replay()
        return tuple(h[:n] for h in g["heads"])


def select_state(state, idx):
    """Rows idx of every layer's state tuple (copies)."""
    return [tuple(t[idx] for t in st) for st in state]


def selftest(device="cpu", prime_k=64, think=0):
    """prime() + step() must reproduce forward() (the train/search equivalence contract)."""
    import chess
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    from chessbench_map import board_key
    from loader import decode_board
    torch.manual_seed(0)
    cfg = WMConfig(d_model=64, n_layer=2, d_state=8, n_track=2, d_teacher=32, d_sq=32, d_head=16, prime_k=prime_k,
                   think=max(think, 0))
    m = WorldModel(cfg).to(device).eval()
    for p in m.parameters():                     # untrained zero-init heads would hide bugs
        p.data.add_(torch.randn_like(p) * 0.02)
    b = chess.Board()
    keys = []
    # en passant, captures, a capturing promotion, castling on both sides
    for uci in "e2e4 d7d5 e4e5 f7f5 e5f6 g8h6 f6g7 b8c6 g7h8q d8d6 g1f3 c8e6 f1e2 e8c8 e1g1".split():
        keys.append(board_key(b.fen())); b.push_uci(uci)
    keys.append(board_key(b.fen()))
    T = len(keys)
    import numpy as np
    kt = torch.from_numpy(np.frombuffer(b"".join(keys), np.uint8).reshape(T, 35).copy()).to(device)
    pieces, glob, _ = decode_board(kt)
    extra = torch.rand(T, 2, device=device)
    th = torch.randn(1, 64, 32, device=device)
    with torch.no_grad():
        pol, q, v, e, dr = m(th, pieces[None], glob[None], extra[None], think=think)
    (pol0, q0, v0, _, _), st = m.prime(th, pieces[:1], glob[:1], extra[:1], think=think)
    errs = [float((v0 - v[:1]).abs().max()), float((q0 - q[:1]).abs().max())]
    for t in range(1, T):
        (pt, qt, vt, _, _), st = m.step(st, pieces[t:t + 1], glob[t:t + 1], extra[t:t + 1],
                                        pieces[t - 1:t], torch.tensor([t], device=device), think=think)
        errs += [float((vt - v[t:t + 1]).abs().max()), float((qt - q[t:t + 1]).abs().max()),
                 float((pt - pol[t:t + 1]).abs().max())]
    print(f"world model (prime_k {prime_k}, think {think}) step-vs-scan max |diff| = {max(errs):.2e} over {T} positions")
    assert max(errs) < 1e-4, errs
    return max(errs)


if __name__ == "__main__":
    for k in (64, 8, 2, 0):
        selftest(prime_k=k)
    for k in (1, 3):
        selftest(think=k)
    for d, L, N in ((768, 12, 32), (1024, 12, 32), (768, 12, 16)):
        m = WorldModel(WMConfig(d_model=d, n_layer=L, d_state=N, n_track=N // 4))
        tr = sum(p.numel() for n, p in m.named_parameters() if n.startswith("layers"))
        print(f"d={d} L={L} N={N}: {sum(p.numel() for p in m.parameters())/1e6:.1f}M params "
              f"({tr/1e6:.1f}M trunk)")

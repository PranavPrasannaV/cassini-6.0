"""Distill Leela Chess Zero's BT4 network into a grouped training pack (see loader.py, lc0_v6.py).

For every position of a source pack (the 35-byte board keys of chessbench_map.board_key) this
writes, per legal move, BT4's policy, and per position BT4's W/D/L, value and moves-left, plus a
per-move action value Q for the K most likely moves, obtained by evaluating the child positions
(one extra network call per child: a depth-1 look-ahead, exactly what an lc0 search does at the
root's children).

usage:
  python bt4_label.py SRC_PREFIX OUT_PREFIX --net PATH [--n N] [--start S] [--topk 8]
                      [--batch 1024] [--backend cuda-fp16] [--gpu 0]
  python bt4_label.py SRC_PREFIX OUT_PREFIX --net PATH --bench       # throughput + GPU memory
  python bt4_label.py --selfcheck                                    # no GPU / lc0 / torch needed
  python bt4_label.py SRC_PREFIX OUT_PREFIX --merge-only --start S --n N

Output pack (every file a plain .npy; the first four are byte-identical in layout to
loader.load_packed, the same boards/offsets/moves as the source slice, positions renumbered 0..n):
  <out>.boards.npy   (P,35) uint8    copied from the source
  <out>.offsets.npy  (P+1,) int64    copied (rebased to 0)
  <out>.moves.npy    (M,) uint16     copied; same move order as the source
  <out>.win.npy      (M,) uint16     round(Q*65535) for the top-K moves, 0 elsewhere. Q = expected
                                     score of the mover = 1 - (1 + q_child)/2 (q_child is from the
                                     opponent's view). Terminal child: checkmate 1.0; stalemate,
                                     insufficient material, halfmove clock >= 100: 0.5.
  <out>.qmask.npy    (M,) uint8      1 where the move has a Q (the top-K moves), else 0
  <out>.pol.npy      (M,) uint16     round(softmax over the legal moves of the policy logits * 65535)
  <out>.bt4.npy      (P,) struct     wdl (3 x float32: W, D, L for the side to move), q = W - L,
                                     m = BT4 moves-left output (plies, raw head value)
W = (1 + q - d)/2, D = d, L = (1 - q - d)/2, as in lc0_v6.py. Expected score = (1 + q)/2.

Inputs (checked against the lc0 source; references at the end of this docstring):
  * No move history is available in a pack, so every position is evaluated from its FEN. lc0
    encodes FEN positions with FillEmptyHistory::FEN_ONLY: the missing history planes are filled
    with copies of the earliest known position (src/python/weights.h as_input, encoder.cc:257).
    Children are evaluated with the parent as one real history step by default
    (--child-history parent; GameState(parent_fen, [move])), which is what lc0's own search does
    at the children of a root set from a FEN. --child-history fen evaluates each child from its own
    FEN instead. Halfmove clock comes from the key; fullmove is set to halfmove//2 + 1.
  * Repetition (3-fold) cannot be detected without history; only 50-move / mate / stalemate /
    insufficient material are scored by rule.
  * Policy temperature is 1 (a plain softmax over the legal moves' logits; lc0's search default
    temperature is higher, so these are the network's own, slightly sharper, probabilities).

Sharding, resume (bounded RAM):
  * The work is cut into segments of --segment positions (default 65536). Each finished segment
    is five+ .npy files named OUT.seg<lo>-<hi>.* plus an OUT.seg<lo>-<hi>.done marker written last,
    so a killed run is restarted with the same command and skips every finished segment.
  * One process per GPU, each a contiguous range, all sharing one OUT_PREFIX directory:
        CUDA_VISIBLE_DEVICES=g python bt4_label.py SRC OUT --net NET --shard g/G ... &   (g=0..G-1)
    --shard g/G takes the g-th of G contiguous ranges (rounded to whole segments, intersected with
    --start/--n) and does not merge. When all shards are done, one process runs
        python bt4_label.py SRC OUT --merge-only [--start S --n N]
    which checks the segments tile [S, S+N) without gaps and streams them into the final pack
    (then deletes the segments unless --keep-segments). A single, non-sharded run merges itself.
  * The generated lc0 bindings (v0.32.1) hold the GIL while the network runs, so Python-side input
    preparation and GPU compute do not overlap inside one process; running 2-3 shard processes on
    the same GPU (--shard i/k with CUDA_VISIBLE_DEVICES repeated) fills the GPU. Memory per process
    is the net (~0.4 GB fp16) plus activations for --eval-batch positions.

Cost is dominated by the network calls, 1 + topk per position (9 with the default K=8), plus
Python/python-chess work per position. --bench measures throughput and extrapolates.

lc0 python API used (v0.32.1; lczero.backends, CPython-generated, variadic calls):
  w  = Weights(path)                         src/python/weights.h:49
  be = Backend(w, "cuda-fp16", "gpu=0,max_batch=1024")      weights.h:199-209 (options string is
                                             parsed by OptionsDict::AddSubdictFromString)
  gs = GameState(fen)  /  GameState(fen, [uci...])          weights.h:237-266, gen_py_bindings.py:109
  inp = gs.as_input(be)                      weights.h:263 (FEN_ONLY history fill)
  gs.moves() (real-orientation UCI strings), gs.policy_indices() (same order, 0..1857)  :268-285
  outs = be.evaluate(*inps)                  weights.h:215-229, gen_py_bindings.py:102
  o.q() o.d() o.m(); o.p_raw(*idx) = policy logits; o.p_softmax(*idx) (FastExp approximation)
                                             weights.h:139-141,142,154
  On lc0 master (pybind11 rewrite, v0.33.0-rc0) the same names take lists instead of varargs;
  the wrapper below detects `type(Backend).__name__ == "pybind11_type"` and adapts.
  Do not call Weights.filters() on an attention net in v0.32.1 (it reads residual(0), weights.h:57).
"""
import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chessbench_map import board_key, move_code   # noqa: E402

PIECE_CH = " PNBRQKpnbrqk"
BT4_DTYPE = np.dtype([("wdl", "<f4", (3,)), ("q", "<f4"), ("m", "<f4")])
PACK_KEYS = ("boards", "offsets", "moves", "win")
OUT_KEYS = ("boards", "offsets", "moves", "win", "pol", "qmask", "bt4")


def key_to_fen(k):
    """Exact inverse of chessbench_map.board_key (up to the dropped fullmove number).

    Layout (chessbench_map.py): bytes 0..31 hold 64 nibbles, square s (a1=0 .. h8=63) in the low
    nibble of byte s>>1 when s is even, the high nibble when odd; nibble 0 empty, 1-6 PNBRQK, 7-12
    pnbrqk. Byte 32 = black-to-move | castling<<1 (K=1, Q=2, k=4, q=8). Byte 33 = ep file + 1 (0
    none; the key stores it only when the FEN did, and python-chess prints it only when an en-passant
    capture is legal). Byte 34 = min(halfmove clock, 255). Fullmove is set to halfmove//2 + 1."""
    k = bytes(k)
    rows = []
    for rank in range(7, -1, -1):
        s, run = [], 0
        for f in range(8):
            sq = rank * 8 + f
            v = (k[sq >> 1] >> (4 * (sq & 1))) & 15
            if v == 0:
                run += 1
            else:
                if run:
                    s.append(str(run)); run = 0
                if v > 12:
                    raise ValueError(f"bad piece nibble {v}")
                s.append(PIECE_CH[v])
        if run:
            s.append(str(run))
        rows.append("".join(s))
    black = k[32] & 1
    cast = (k[32] >> 1) & 15
    cs = ("K" if cast & 1 else "") + ("Q" if cast & 2 else "") + \
         ("k" if cast & 4 else "") + ("q" if cast & 8 else "") or "-"
    ep = "-" if k[33] == 0 else chr(96 + k[33]) + ("3" if black else "6")
    half = k[34]
    return f"{'/'.join(rows)} {'b' if black else 'w'} {cs} {ep} {half} {half // 2 + 1}"


_MC = {}


def uci_code(u):
    """UCI string -> packed move code, cached (chessbench_map.move_code)."""
    c = _MC.get(u)
    if c is None:
        c = _MC[u] = move_code(u)
    return c


def code_move(chess, c):
    """Packed code from|to<<6|promo<<12 (1 n, 2 b, 3 r, 4 q) -> chess.Move."""
    p = c >> 12
    return chess.Move(c & 63, (c >> 6) & 63, p + 1 if p else None)


def selfcheck(n=1000, seed=0):
    import chess
    rng = random.Random(seed)
    curated = [
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",     # ep, white
        "rnbqkbnr/pppp1ppp/8/8/3Pp3/5N2/PPP1PPPP/RNBQKB1R b KQkq d3 0 3",      # ep, black
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",                                # all castling
        "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 17 40",                                # partial rights
        "4k3/P6P/8/8/8/8/p6p/4K3 w - - 99 120",                                # promotions, clock 99
        "8/8/8/4k3/8/8/4K3/8 b - - 100 90",                                    # bare kings
        "rnbq1bnr/pppPkppp/8/8/8/8/PPPP1PPP/RNBQKBNR w KQ - 1 5",              # promo capture
    ]
    boards = [chess.Board(f) for f in curated]
    while len(boards) < n:
        b = chess.Board()
        for ply in range(rng.randint(0, 160)):
            ms = list(b.legal_moves)
            if not ms or b.is_game_over():
                break
            b.push(rng.choice(ms))
            if rng.random() < 0.12 and len(boards) < n:
                boards.append(b.copy(stack=False))
    feat = dict(black=0, ep=0, castle=0, promo_moves=0, clock_gt0=0, positions=0, moves=0)
    for b in boards:
        k = board_key(b.fen())
        kn = np.frombuffer(k, np.uint8)                       # the numpy row path used in main()
        fen2 = key_to_fen(kn)
        assert key_to_fen(k) == fen2
        assert board_key(fen2) == k, (b.fen(), fen2)          # key -> fen -> key is the identity
        assert fen2.rsplit(" ", 1)[0] == b.fen().rsplit(" ", 1)[0], (b.fen(), fen2)
        b2 = chess.Board(fen2)
        assert b2.board_fen() == b.board_fen() and b2.turn == b.turn
        assert b2.castling_rights == b.castling_rights
        assert (b2.ep_square if b2.has_legal_en_passant() else None) == \
               (b.ep_square if b.has_legal_en_passant() else None)
        assert b2.halfmove_clock == min(b.halfmove_clock, 255)
        codes = {uci_code(m.uci()) for m in b.legal_moves}
        assert codes == {uci_code(m.uci()) for m in b2.legal_moves}
        for m in b.legal_moves:                               # code -> chess.Move -> code
            c = uci_code(m.uci())
            assert code_move(chess, c) == m and uci_code(code_move(chess, c).uci()) == c
            feat["promo_moves"] += c >> 12 > 0
        feat["black"] += int(not b.turn); feat["ep"] += k[33] > 0
        feat["castle"] += (k[32] >> 1) > 0; feat["clock_gt0"] += k[34] > 0
        feat["positions"] += 1; feat["moves"] += len(codes)
    print(f"selfcheck OK: {feat['positions']} positions, {feat['moves']} legal moves; "
          f"key -> fen -> key identical, python-chess board/turn/castling/ep/clock/legal-move set "
          f"identical, move code <-> chess.Move round trip exact")
    print("coverage:", {k: v for k, v in feat.items() if k not in ("positions", "moves")})


class Lc0:
    """Thin adapter over lczero.backends: Weights/Backend/GameState, variadic (v0.32.1) or list
    (master) call convention, evaluation chunked to the backend's max_batch."""

    def __init__(self, net, backend="cuda-fp16", gpu=0, max_batch=1024):
        try:
            import lczero.backends as L
        except ImportError as e:
            raise SystemExit(f"cannot import lczero.backends ({e}); run gm/infra/build_lc0.sh")
        self.L = L
        self.listapi = type(L.Backend).__name__ == "pybind11_type"
        avail = list(L.Backend.available_backends())
        if backend not in avail:
            raise SystemExit(f"backend {backend!r} not compiled in; available: {avail}")
        self.max_batch = max_batch
        self.weights = L.Weights(net)
        self.be = L.Backend(self.weights, backend, f"gpu={gpu},max_batch={max_batch}")
        caps = self.be.capabilities()
        print(f"lc0: backend={backend} gpu={gpu} max_batch={max_batch} api={'list' if self.listapi else 'variadic'}"
              f" input_format={caps.input_format()} moves_left_format={caps.moves_left_format()}"
              f" net.policy_format={self.weights.policy_format()} value_format={self.weights.value_format()}",
              flush=True)

    def state(self, fen, moves=None):
        return self.L.GameState(fen, moves) if moves else self.L.GameState(fen)

    def evaluate(self, inputs):
        out, mb = [], self.max_batch
        for i in range(0, len(inputs), mb):
            ch = inputs[i:i + mb]
            out.extend(self.be.evaluate(ch) if self.listapi else self.be.evaluate(*ch))
        return out

    def p_raw(self, o, idx):
        return o.p_raw(list(idx)) if self.listapi else o.p_raw(*idx)


def new_stats():
    return dict(positions=0, moves=0, src_move_not_in_lc0=0, lc0_move_not_in_src=0,
                illegal_src_move=0, children_eval=0, children_mate=0, children_draw=0,
                no_legal=0, t_prep=0.0, t_gpu=0.0, t_post=0.0)


def label_batch(lc, keys, offs, moves, topk, child_history, st):
    """keys (n,35) uint8; offs (n+1,) int64 rebased to 0; moves (m,) uint16 -> (win, pol, qmask,
    bt4) aligned with the source rows."""
    import chess
    n, m = len(keys), int(offs[-1])
    win = np.zeros(m, np.uint16); pol = np.zeros(m, np.uint16); qmask = np.zeros(m, np.uint8)
    bt4 = np.zeros(n, BT4_DTYPE)
    t0 = time.perf_counter()
    fens = [key_to_fen(k) for k in keys]
    ins, lmoves, lidx = [], [], []
    for fen in fens:
        gs = lc.state(fen)
        ins.append(gs.as_input(lc.be)); lmoves.append(gs.moves()); lidx.append(gs.policy_indices())
    t1 = time.perf_counter()
    outs = lc.evaluate(ins)
    t2 = time.perf_counter()
    st["t_prep"] += t1 - t0; st["t_gpu"] += t2 - t1

    children, owners = [], []          # network inputs of non-terminal children, (pos, flat move row)
    src_all = moves.tolist()
    for i in range(n):
        o = outs[i]
        q, d, mm = o.q(), o.d(), o.m()
        bt4["wdl"][i] = (max((1 + q - d) / 2, 0.0), d, max((1 - q - d) / 2, 0.0))
        bt4["q"][i] = q; bt4["m"][i] = mm
        lo, hi = int(offs[i]), int(offs[i + 1])
        if hi == lo:
            st["no_legal"] += 1
            continue
        src = src_all[lo:hi]
        raw = np.asarray(lc.p_raw(o, lidx[i]), np.float64)
        e = np.exp(raw - raw.max()) if len(raw) else raw
        p = e / e.sum() if len(raw) else e
        pm = dict(zip((uci_code(u) for u in lmoves[i]), p))
        ps = np.array([pm.get(c, -1.0) for c in src])
        miss = ps < 0
        st["src_move_not_in_lc0"] += int(miss.sum())
        st["lc0_move_not_in_src"] += max(len(pm) - (len(src) - int(miss.sum())), 0)
        if miss.any():
            ps[miss] = 0.0
            if ps.sum() > 0:
                ps /= ps.sum()
        pol[lo:hi] = np.rint(ps * 65535).astype(np.uint16)
        st["positions"] += 1; st["moves"] += hi - lo
        if topk <= 0:
            continue
        board = chess.Board(fens[i])
        for j in np.argsort(-ps, kind="stable")[:topk].tolist():
            mv = code_move(chess, src[j])
            if not board.is_legal(mv):
                st["illegal_src_move"] += 1
                continue
            board.push(mv)
            term = None
            if board.is_checkmate():
                term = 1.0; st["children_mate"] += 1
            elif board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
                term = 0.5; st["children_draw"] += 1
            cfen = board.fen() if (term is None and child_history == "fen") else None
            board.pop()
            qmask[lo + j] = 1
            if term is not None:
                win[lo + j] = int(round(term * 65535))
                continue
            gs = lc.state(cfen) if cfen else lc.state(fens[i], [mv.uci()])
            children.append(gs.as_input(lc.be)); owners.append(lo + j)
    t3 = time.perf_counter()
    st["t_prep"] += t3 - t2
    if children:
        couts = lc.evaluate(children)
        t4 = time.perf_counter(); st["t_gpu"] += t4 - t3
        qc = np.fromiter((o.q() for o in couts), np.float64, len(couts))
        win[np.array(owners)] = np.rint((1.0 - qc) / 2.0 * 65535).clip(0, 65535).astype(np.uint16)
        st["children_eval"] += len(children)
        st["t_post"] += time.perf_counter() - t4
    return win, pol, qmask, bt4


def open_src(prefix):
    """loader.load_packed's four arrays, memory-mapped (re-implemented here so that this process
    never imports torch: a torch cuBLAS loaded before lc0's can clash with lc0's own)."""
    return tuple(np.load(f"{prefix}.{k}.npy", mmap_mode="r") for k in PACK_KEYS)


def seg_name(out, lo, hi):
    return f"{out}.seg{lo:011d}-{hi:011d}"


def run_segment(lc, src, out, lo, hi, args, st_total, t_start):
    boards, offsets, moves, _ = src
    name = seg_name(out, lo, hi)
    keys_all = np.asarray(boards[lo:hi])
    offs_all = np.asarray(offsets[lo:hi + 1]).astype(np.int64)
    m0 = int(offs_all[0])
    mv_all = np.asarray(moves[m0:int(offs_all[-1])])
    offs_all = offs_all - m0
    wins, pols, qms, bts = [], [], [], []
    st = new_stats()
    last = time.time()
    for a in range(0, hi - lo, args.batch):
        b = min(a + args.batch, hi - lo)
        o = offs_all[a:b + 1] - offs_all[a]
        w, p, q, bt = label_batch(lc, keys_all[a:b], o, mv_all[offs_all[a]:offs_all[b]],
                                  args.topk, args.child_history, st)
        wins.append(w); pols.append(p); qms.append(q); bts.append(bt)
        if time.time() - last > 15:
            done = st["positions"] + st_total["positions"]
            print(f"[{time.time() - t_start:7.0f}s] seg {lo}-{hi}: {b}/{hi - lo} | total {done:,} pos "
                  f"({done / (time.time() - t_start):.1f}/s) gpu {st['t_gpu']:.0f}s prep {st['t_prep']:.0f}s",
                  flush=True)
            last = time.time()
    arrs = dict(boards=keys_all, offsets=offs_all, moves=mv_all, win=np.concatenate(wins),
                pol=np.concatenate(pols), qmask=np.concatenate(qms), bt4=np.concatenate(bts))
    for k, a in arrs.items():
        np.save(f"{name}.{k}.npy.tmp.npy", a)
        os.replace(f"{name}.{k}.npy.tmp.npy", f"{name}.{k}.npy")
    with open(name + ".done.tmp", "w") as f:             # marker last: it is what resume trusts
        json.dump(dict(lo=lo, hi=hi, n=hi - lo, m=int(len(mv_all)), topk=args.topk,
                       child_history=args.child_history, stats=st), f)
    os.replace(name + ".done.tmp", name + ".done")
    for k, v in st.items():
        st_total[k] += v


def find_segments(out, start, end):
    """Greedy tiling of [start,end) by finished segments; (list, covered_up_to)."""
    segs = {}
    for f in glob.glob(glob.escape(out) + ".seg*-*.done"):
        mt = re.search(r"\.seg(\d+)-(\d+)\.done$", f)
        if mt:
            lo, hi = int(mt.group(1)), int(mt.group(2))
            if lo >= start and hi <= end:
                segs.setdefault(lo, []).append(hi)
    chosen, cur = [], start
    while cur < end and cur in segs:
        hi = max(segs[cur]); chosen.append((cur, hi)); cur = hi
    return chosen, cur


def merge(out, start, end, keep):
    chosen, cur = find_segments(out, start, end)
    if cur != end:
        print(f"merge: segments cover [{start},{cur}) of [{start},{end}); not all shards are done yet")
        return False
    meta = [json.load(open(seg_name(out, lo, hi) + ".done")) for lo, hi in chosen]
    modes = {(x["topk"], x["child_history"]) for x in meta}
    if len(modes) > 1:
        raise SystemExit(f"segments were labelled with different (topk, child_history): {sorted(modes)}")
    P, M = sum(x["n"] for x in meta), sum(x["m"] for x in meta)
    dts = {k: np.load(f"{seg_name(out, *chosen[0])}.{k}.npy", mmap_mode="r").dtype for k in OUT_KEYS}
    shapes = dict(boards=(P, 35), offsets=(P + 1,), moves=(M,), win=(M,), pol=(M,), qmask=(M,), bt4=(P,))
    mm = {k: np.lib.format.open_memmap(f"{out}.{k}.npy", "w+", dts[k], shapes[k]) for k in OUT_KEYS}
    pi = mi = 0
    mm["offsets"][0] = 0
    agg = new_stats()
    for (lo, hi), x in zip(chosen, meta):
        s = {k: np.load(f"{seg_name(out, lo, hi)}.{k}.npy") for k in OUT_KEYS}
        n, m = x["n"], x["m"]
        mm["boards"][pi:pi + n] = s["boards"]
        mm["offsets"][pi + 1:pi + n + 1] = mi + s["offsets"][1:]
        for k in ("moves", "win", "pol", "qmask"):
            mm[k][mi:mi + m] = s[k]
        mm["bt4"][pi:pi + n] = s["bt4"]
        pi += n; mi += m
        for k in agg:
            agg[k] += x["stats"][k]
    for a in mm.values():
        a.flush()
    del mm
    if not keep:
        for lo, hi in chosen:
            for f in glob.glob(glob.escape(seg_name(out, lo, hi)) + ".*"):
                os.remove(f)
    print(f"merged {len(chosen)} segments -> {out}.*.npy: {P:,} positions, {M:,} moves")
    print("stats:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in agg.items()})
    return True


def gpu_mem(gpu):
    try:
        r = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=name,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or r.stderr.strip()
    except Exception as e:                                   # no nvidia-smi
        return f"nvidia-smi unavailable ({e})"


def bench(lc, src, args, P):
    boards, offsets, moves, _ = src
    B, nb = args.batch, 20
    print(f"bench: {nb} batches of {B} positions (+2 warm-up each), source has {P:,} positions", flush=True)
    res = {}
    for label, k in (("parent-only", 0), (f"parent+top{args.topk}", args.topk)):
        for rep in range(nb + 2):
            lo = (args.start + rep * B) % max(P - B, 1)
            offs = np.asarray(offsets[lo:lo + B + 1]).astype(np.int64)
            mv = np.asarray(moves[int(offs[0]):int(offs[-1])])
            if rep == 2:
                st = new_stats(); t0 = time.perf_counter()
            elif rep == 0:
                st = new_stats()
            label_batch(lc, np.asarray(boards[lo:lo + B]), offs - offs[0], mv, k, args.child_history, st)
        dt = time.perf_counter() - t0
        evals = nb * B + st["children_eval"]
        res[label] = nb * B / dt
        print(f"  {label:16s} {nb * B / dt:9.1f} positions/s | {evals / dt:9.1f} network evals/s | "
              f"gpu {st['t_gpu']:.1f}s prep {st['t_prep']:.1f}s post {st['t_post']:.1f}s of {dt:.1f}s | "
              f"missing-move {st['src_move_not_in_lc0']} illegal {st['illegal_src_move']}", flush=True)
    print("nvidia-smi:", gpu_mem(args.gpu))
    for k, v in res.items():
        print(f"  extrapolation {k}: 10M positions = {1e7 / v / 3600:.1f} GPU-hours")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--net"); ap.add_argument("--n", type=int); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--topk", type=int, default=8, help="moves per position that get a child-eval Q (0 = none)")
    ap.add_argument("--batch", type=int, default=1024, help="positions labelled per step")
    ap.add_argument("--eval-batch", type=int, default=1024, help="network batch (lc0 max_batch option)")
    ap.add_argument("--backend", default="cuda-fp16"); ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--segment", type=int, default=65536, help="positions per resumable segment")
    ap.add_argument("--child-history", choices=("parent", "fen"), default="parent")
    ap.add_argument("--shard", help="g/G: the g-th of G contiguous ranges; implies --no-merge")
    ap.add_argument("--no-merge", action="store_true"); ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--keep-segments", action="store_true")
    ap.add_argument("--bench", action="store_true"); ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()

    if args.selfcheck:
        return selfcheck()
    if not args.src:
        ap.error("SRC_PREFIX required")
    src = open_src(args.src)
    P = len(src[0])
    start = args.start
    end = P if args.n is None else min(P, start + args.n)
    if args.bench:
        if not args.net:
            ap.error("--net required")
        return bench(Lc0(args.net, args.backend, args.gpu, args.eval_batch), src, args, P)
    if not args.out:
        ap.error("OUT_PREFIX required")
    if args.shard:
        g, G = (int(x) for x in args.shard.split("/"))
        per = -(-(end - start) // G)
        per = -(-per // args.segment) * args.segment       # whole segments per shard
        start, end = min(start + g * per, end), min(start + (g + 1) * per, end)
        args.no_merge = True
        print(f"shard {g}/{G}: positions [{start},{end})")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.merge_only:
        return 0 if merge(args.out, start, end, args.keep_segments) else 1
    if not args.net:
        ap.error("--net required")
    segs = [(lo, min(lo + args.segment, end)) for lo in range(start, end, args.segment)]
    todo = [s for s in segs if not os.path.exists(seg_name(args.out, *s) + ".done")]
    print(f"{len(segs)} segments of {args.segment} over [{start},{end}); {len(segs) - len(todo)} already done",
          flush=True)
    st_total = new_stats(); t0 = time.time()
    if todo:
        lc = Lc0(args.net, args.backend, args.gpu, args.eval_batch)
        for lo, hi in todo:
            run_segment(lc, src, args.out, lo, hi, args, st_total, t0)
        print(f"labelled {st_total['positions']:,} positions in {time.time() - t0:.0f}s "
              f"({st_total['positions'] / max(time.time() - t0, 1e-9):.1f}/s)", flush=True)
    if not args.no_merge:
        return 0 if merge(args.out, start, end, args.keep_segments) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

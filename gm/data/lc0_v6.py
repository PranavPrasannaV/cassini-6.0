"""Leela Chess Zero V6 training chunks -> our grouped training pack (see loader.py).

Lc0 V6 record: 8356 bytes, packed little-endian (lc0 src/trainingdata/trainingdata_v6.h,
lczero-training tf/chunkparser.py). A chunk is a gzip file of consecutive records of one
self-play game, in game order. Conventions, verified on test80 chunks (all input_format 1,
the classical 112-plane format; see test_lc0_v6.py):

  * Frame. Everything (planes, the 1858 policy slots, played_idx/best_idx) is in the
    side-to-move frame: for black to move the board is mirrored vertically (square ^ 56)
    and the colours swapped, so "ours" is always the side to move. The side to move is
    side_to_move_or_enpassant (0 white, 1 black) for input_format 1/2.
  * Planes. 13 planes per history step x 8 steps: ours P N B R Q K, theirs P N B R Q K,
    repetition. Each uint64 is bit-reversed within bytes, so np.unpackbits of its 8
    little-endian bytes yields squares a1..h8 in order (unpackbits index = square). Step 0
    is the current position; step 1 the position before the last move, in the CURRENT
    side-to-move frame; history before the game start is zero.
  * Castling. input_format 1: castling_us_oo/us_ooo/them_oo/them_ooo are 0/1 flags.
  * En passant. Not stored for input_format 1. We take it from the legal-move set (a pawn
    capturing diagonally onto an empty square is en passant), which equals python-chess's
    FEN "legal" en-passant convention that board_key(board.fen()) uses everywhere else.
    record_to_board derives it independently from history step 1 instead (a test checks
    the two agree).
  * Policy. probabilities[i] = MCTS visit fraction of policy_index[i] (lczero-training
    tf/policy_index.py, stm frame); illegal moves are -1. The slots >= 0 are exactly the
    legal moves. Queen/rook/bishop promotions carry a suffix; a KNIGHT promotion is the
    bare 4-character move (e.g. "a7a8"). Castling is king-takes-own-rook
    (e1h1 / e1a1, Lc0's internal Chess960-style move), mapped here to our e1g1 / e1c1.
  * Chess960. test80 mixes FRC games into its chunks; positions whose castling flags do not
    fit standard chess (king on e1/e8, rook in the corner) are skipped (decode()["frc"]).
  * Values. root_q/best_q/played_q/result_q/orig_q are Q = W - L from the side to move's
    point of view, *_d is the draw probability, *_m / plies_left are plies. Win/draw/loss
    probabilities for the side to move: W = (1 + q - d)/2, D = d, L = (1 - q - d)/2.
    Expected score = W + D/2 = (1 + q)/2.

Pack written by convert() (P positions, M legal moves), every file a plain .npy:
  <prefix>.boards.npy   (P,35) uint8   board keys (chessbench_map.board_key layout)
  <prefix>.offsets.npy  (P+1,) int64   moves of position p are rows offsets[p]:offsets[p+1]
  <prefix>.moves.npy    (M,) uint16    move codes from|to<<6|promo<<12, REAL orientation,
                                        promo 0 none, 1 n, 2 b, 3 r, 4 q (chessbench_map)
  <prefix>.win.npy      (M,) uint16    all ZERO: Lc0 has no per-move action values, use
                                        lc0.npy for value targets and mask the Q loss
  <prefix>.pol.npy      (M,) uint16    round(Lc0 visit probability * 65535)
  <prefix>.lc0.npy      (P,) struct    root_q root_d best_q best_d played_q result_q
                                        result_d plies_left (float32), best_code
                                        played_code (uint16 move codes, real orientation)
  <prefix>.lc7.npy      (P,) struct    V7 chunks only: q_st d_st q_st_c d_st_c q_after
                                        (float32), visits (uint16), prov (uint8), opp_code (uint16, the
                                        opponent's reply, real orientation; 0xFFFF none), game (uint32, chunk
                                        index in the pack), ply (uint16, record index in its game)
  <prefix>.game.npy     (P,) uint32    V6 chunks only (2026-10-28): the chunk index in the pack (= the game)
load_packed(prefix) in loader.py opens the first four unchanged.

V7 records (lc0 PR #2348, trainingdata_v7.h; 8396 bytes = the V6 record + d_st, opp_played_idx, next_played_idx,
reserved[8]; version 7). The corpus READMEs (k2hybrid-bt4tf13g-v7op1, cleanvisits-bt4tf13g-v7op1): result_* /
plies_left are rescored (Syzygy <= 7 men, deblunder, 8-man op1 relabels), reserved[0] = their provenance (0 game,
1 tablebase, 2 / 3 deblunder, 4 op1); q_st / d_st = backward EMAs (alpha 5/6) of root_q / root_d; reserved[1] /
reserved[2] = the same EMAs restarted at deblunder triggers; reserved[3] = -(next record's best_q). Checked on
games of both corpora: version 7, input_format 1, opp_played_idx == the next record's played_idx on every record,
reserved[3] == -next best_q, q_st matches the EMA.

usage: python lc0_v6.py convert OUT_PREFIX CHUNK... [--min-visits N]
       python lc0_v6.py build OUT_PREFIX NTARS [RUN=test80] [YEARS=2024,2025] [PROCS=8]
       python lc0_v6.py stats CHUNK...
"""
import gzip
import os
import sys
import time

import numpy as np

REC_SIZE = 8356
REC_DTYPE = np.dtype([
    ("version", "<u4"), ("input_format", "<u4"),
    ("probabilities", "<f4", (1858,)), ("planes", "<u8", (104,)),
    ("castling_us_ooo", "u1"), ("castling_us_oo", "u1"),
    ("castling_them_ooo", "u1"), ("castling_them_oo", "u1"),
    ("side_to_move_or_enpassant", "u1"), ("rule50_count", "u1"),
    ("invariance_info", "u1"), ("dummy", "u1"),
    ("root_q", "<f4"), ("best_q", "<f4"), ("root_d", "<f4"), ("best_d", "<f4"),
    ("root_m", "<f4"), ("best_m", "<f4"), ("plies_left", "<f4"),
    ("result_q", "<f4"), ("result_d", "<f4"),
    ("played_q", "<f4"), ("played_d", "<f4"), ("played_m", "<f4"),
    ("orig_q", "<f4"), ("orig_d", "<f4"), ("orig_m", "<f4"),
    ("visits", "<u4"), ("played_idx", "<u2"), ("best_idx", "<u2"),
    ("policy_kld", "<f4"), ("q_st", "<f4"),
])
assert REC_DTYPE.itemsize == REC_SIZE
REC7_SIZE = 8396
REC7_DTYPE = np.dtype(REC_DTYPE.descr + [("d_st", "<f4"), ("opp_played_idx", "<u2"), ("next_played_idx", "<u2"),
                                         ("reserved", "<f4", (8,))])
assert REC7_DTYPE.itemsize == REC7_SIZE
LC7_DTYPE = np.dtype([
    ("q_st", "<f4"), ("d_st", "<f4"), ("q_st_c", "<f4"), ("d_st_c", "<f4"), ("q_after", "<f4"),
    ("visits", "<u2"), ("prov", "u1"), ("opp_code", "<u2"), ("game", "<u4"), ("ply", "<u2"),
])

LC0_DTYPE = np.dtype([
    ("root_q", "<f4"), ("root_d", "<f4"), ("best_q", "<f4"), ("best_d", "<f4"),
    ("played_q", "<f4"), ("result_q", "<f4"), ("result_d", "<f4"), ("plies_left", "<f4"),
    ("best_code", "<u2"), ("played_code", "<u2"),
])

# input formats whose planes are untransformed and whose castling bytes are 0/1 flags
SUPPORTED_FORMATS = (1,)


def _policy_index():
    """The 1858 Lc0 policy moves (stm frame), generated in policy_index.py's order:
    for each from-square a1..h8, queen-line and knight destinations sorted by square, then
    the 66 promotion moves (to rank 8: q, r, b suffixes; the knight promotion is the bare
    queen-direction move)."""
    out = []
    for fr in range(64):
        ff, fr_r = fr % 8, fr // 8
        dests = []
        for to in range(64):
            if to == fr:
                continue
            tf, tr = to % 8, to // 8
            df, dr = abs(tf - ff), abs(tr - fr_r)
            if df == 0 or dr == 0 or df == dr or (df, dr) in ((1, 2), (2, 1)):
                dests.append(to)
        out += [_sq(fr) + _sq(t) for t in dests]
    for ff in range(8):
        for tf in (ff - 1, ff, ff + 1):
            if 0 <= tf < 8:
                for p in "qrb":
                    out.append(_sq(48 + ff) + _sq(56 + tf) + p)
    return out


def _sq(s):
    return "abcdefgh"[s % 8] + str(s // 8 + 1)


POLICY_INDEX = _policy_index()
assert len(POLICY_INDEX) == 1858
# canonical (stm-frame) from / to / promo-suffix code (0 none, 2 b, 3 r, 4 q) per slot
_PROMO = {"": 0, "n": 1, "b": 2, "r": 3, "q": 4}
T_FROM = np.array([(ord(u[0]) - 97) + 8 * (int(u[1]) - 1) for u in POLICY_INDEX], np.int64)
T_TO = np.array([(ord(u[2]) - 97) + 8 * (int(u[3]) - 1) for u in POLICY_INDEX], np.int64)
T_PROMO = np.array([_PROMO[u[4:5]] for u in POLICY_INDEX], np.int64)


def read_chunk(path, raw=None):
    """gzip chunk -> structured array (N,) of REC_DTYPE (read-only view of the bytes).
    raw: the gzip bytes already in memory (a streamed tar member); path then only names it."""
    if raw is None:
        with open(path, "rb") as f:
            raw = f.read()
    data = gzip.decompress(raw)
    if len(data) >= 4 and int.from_bytes(data[:4], "little") == 7:      # V7
        if len(data) % REC7_SIZE:
            raise ValueError(f"{path}: {len(data)} bytes is not a multiple of {REC7_SIZE} (not a V7 chunk?)")
        recs = np.frombuffer(data, dtype=REC7_DTYPE)
        if not (recs["version"] == 7).all():
            raise ValueError(f"{path}: versions {np.unique(recs['version'])}, expected 7")
        bad = ~np.isin(recs["input_format"], SUPPORTED_FORMATS)
        if bad.any():
            raise ValueError(f"{path}: unsupported input_format {np.unique(recs['input_format'][bad])}")
        return recs
    if len(data) % REC_SIZE:
        raise ValueError(f"{path}: {len(data)} bytes is not a multiple of {REC_SIZE} "
                         "(not a V6 chunk?)")
    recs = np.frombuffer(data, dtype=REC_DTYPE)
    if len(recs) and not (recs["version"] == 6).all():
        raise ValueError(f"{path}: versions {np.unique(recs['version'])}, expected 6")
    bad = ~np.isin(recs["input_format"], SUPPORTED_FORMATS)
    if bad.any():
        raise ValueError(f"{path}: unsupported input_format {np.unique(recs['input_format'][bad])}"
                         f" (supported {SUPPORTED_FORMATS}; canonical formats 3/4/5/132/133 "
                         "need the invariance transforms undone first)")
    return recs


def _squares(planes):
    """(N,K) uint64 planes -> (N,K,64) bool, square a1..h8 order."""
    b = np.ascontiguousarray(planes).view(np.uint8).reshape(planes.shape[0], -1, 8)
    return np.unpackbits(b, axis=-1).astype(bool)


def decode(recs):
    """Records -> dict of vectorised arrays.

    canon (N,64) int8   stm-frame pieces: 0 empty, 1-6 ours PNBRQK, 7-12 theirs, -1 overlap
    black (N,) bool     black to move
    valid (N,) bool     position reconstructable (kings, pawns, legal moves, no overlap)
    legal: rec (L,) int64 record index, slot (L,) Lc0 policy index, code (L,) uint16 real
           move code, prob (L,) float32
    keys  (N,35) uint8  board keys (chessbench_map layout), ep from the legal-move set
    """
    N = len(recs)
    occ = _squares(recs["planes"][:, :12])                      # (N,12,64)
    cnt = occ.sum(1)
    canon = (occ * np.arange(1, 13, dtype=np.int8)[None, :, None]).sum(1).astype(np.int8)
    canon[cnt > 1] = -1
    black = recs["side_to_move_or_enpassant"] == 1

    # legal moves: probabilities >= 0
    probs = recs["probabilities"]
    rec, slot = np.nonzero(probs >= 0)
    prob = probs[rec, slot]
    fr, to, promo = T_FROM[slot], T_TO[slot], T_PROMO[slot].copy()
    piece = canon[rec, fr]
    target = canon[rec, to]
    knight_promo = (promo == 0) & (piece == 1) & (to >= 56)
    promo[knight_promo] = 1
    # castling given as king-takes-own-rook -> king destination (e1h1 -> e1g1, e1a1 -> e1c1)
    ktr = (piece == 6) & (fr == 4) & (target == 4) & ((to == 7) | (to == 0))
    to = np.where(ktr & (to == 7), 6, np.where(ktr & (to == 0), 2, to))
    flip = black[rec].astype(np.int64) * 56
    code = ((fr ^ flip) | ((to ^ flip) << 6) | (promo << 12)).astype(np.uint16)

    # sanity per move: from-square holds our piece, target not ours (unless king-takes-rook),
    # promotion suffix only on pawn moves
    move_ok = ((piece >= 1) & (piece <= 6) & ((target <= 0) | (target >= 7) | ktr)
               & ((promo == 0) | (piece == 1)))
    nlegal = np.bincount(rec, minlength=N)
    bad_moves = np.bincount(rec, weights=~move_ok, minlength=N) > 0

    ours_k = (canon == 6).sum(1); their_k = (canon == 12).sum(1)
    pawn_edge = ((canon[:, :8] == 1) | (canon[:, :8] == 7) |
                 (canon[:, 56:] == 1) | (canon[:, 56:] == 7)).any(1)
    # Castling flags must fit standard chess: king on e1/e8, rook in that corner. Chess960
    # positions (test80 mixes in FRC games) fail this while they still have a right; our
    # 4-bit castling key cannot say which rook may castle, so they are skipped. FRC
    # positions after both sides have lost every right are ordinary positions and kept.
    us_k, us_q = recs["castling_us_oo"] > 0, recs["castling_us_ooo"] > 0
    th_k, th_q = recs["castling_them_oo"] > 0, recs["castling_them_ooo"] > 0
    frc = ((us_k & ~((canon[:, 4] == 6) & (canon[:, 7] == 4)))
           | (us_q & ~((canon[:, 4] == 6) & (canon[:, 0] == 4)))
           | (th_k & ~((canon[:, 60] == 12) & (canon[:, 63] == 10)))
           | (th_q & ~((canon[:, 60] == 12) & (canon[:, 56] == 10))))
    valid = ((cnt <= 1).all(1) & (ours_k == 1) & (their_k == 1) & ~pawn_edge
             & (nlegal > 0) & ~bad_moves & ~frc
             & np.isin(recs["input_format"], SUPPORTED_FORMATS))

    # en passant (legal convention): a pawn moving diagonally onto an empty square
    epm = (piece == 1) & (target == 0) & ((fr & 7) != (to & 7)) & (to >> 3 == 5)
    ep_file = np.zeros(N, np.uint8)
    ep_file[rec[epm]] = (to[epm] & 7) + 1

    # real-orientation nibbles: mirror ranks and swap colours for black to move
    real = canon.copy()
    sq = np.arange(64)
    real[black] = canon[black][:, sq ^ 56]
    sw = real[black]
    sw = np.where(sw >= 7, sw - 6, np.where(sw >= 1, sw + 6, sw))
    real[black] = sw
    real = np.clip(real, 0, 12).astype(np.uint8)

    wk = np.where(black, th_k, us_k); wq = np.where(black, th_q, us_q)
    bk = np.where(black, us_k, th_k); bq = np.where(black, us_q, th_q)
    cast = wk.astype(np.uint8) | wq << 1 | bk << 2 | bq << 3

    keys = np.empty((N, 35), np.uint8)
    keys[:, :32] = real[:, 0::2] | (real[:, 1::2] << 4)
    keys[:, 32] = black.astype(np.uint8) | (cast << 1)
    keys[:, 33] = ep_file
    keys[:, 34] = recs["rule50_count"]
    return dict(canon=canon, black=black, valid=valid, frc=frc, keys=keys, nlegal=nlegal,
                rec=rec, slot=slot, code=code, prob=prob)


def slot_to_code(recs, slots, canon=None):
    """Lc0 policy slot per record (e.g. played_idx) -> our real move code, (N,) uint16."""
    if canon is None:
        canon = decode(recs)["canon"]
    n = len(recs)
    slots = np.asarray(slots, np.int64)
    fr, to, promo = T_FROM[slots], T_TO[slots], T_PROMO[slots].copy()
    r = np.arange(n)
    piece, target = canon[r, fr], canon[r, to]
    promo[(promo == 0) & (piece == 1) & (to >= 56)] = 1
    ktr = (piece == 6) & (fr == 4) & (target == 4) & ((to == 7) | (to == 0))
    to = np.where(ktr & (to == 7), 6, np.where(ktr & (to == 0), 2, to))
    flip = (recs["side_to_move_or_enpassant"] == 1).astype(np.int64) * 56
    return ((fr ^ flip) | ((to ^ flip) << 6) | (promo << 12)).astype(np.uint16)


def code_to_uci(code):
    code = int(code)
    fr, to, pr = code & 63, (code >> 6) & 63, code >> 12
    return _sq(fr) + _sq(to) + ("", "n", "b", "r", "q")[pr]


def record_to_board(rec):
    """One record -> chess.Board of the current position in real orientation (castling
    rights, en passant from history step 1, halfmove clock = rule50; no move history).
    The en-passant square is set whenever the last move was a double pawn push; python-chess
    then reports it in fen() only when an en-passant capture is legal."""
    import chess
    recs = np.asarray(rec).reshape(1)
    canon = decode(recs)["canon"][0]
    black = bool(recs["side_to_move_or_enpassant"][0] == 1)
    board = chess.Board(None)
    for s in range(64):
        p = int(canon[s])
        if p <= 0:
            continue
        ours = p <= 6
        pt = (p - 1) % 6 + 1
        color = (chess.BLACK if black else chess.WHITE) if ours else \
                (chess.WHITE if black else chess.BLACK)
        board.set_piece_at(s ^ 56 if black else s, chess.Piece(pt, color))
    board.turn = chess.BLACK if black else chess.WHITE
    r = recs[0]
    us, them = (chess.BLACK, chess.WHITE) if black else (chess.WHITE, chess.BLACK)
    cr = 0
    for flag, color, side in ((r["castling_us_oo"], us, "k"), (r["castling_us_ooo"], us, "q"),
                              (r["castling_them_oo"], them, "k"),
                              (r["castling_them_ooo"], them, "q")):
        if flag:
            rank = 0 if color == chess.WHITE else 7
            cr |= chess.BB_SQUARES[(7 if side == "k" else 0) + 8 * rank]
    board.castling_rights = cr
    board.halfmove_clock = int(r["rule50_count"])
    # en passant: their pawn went rank 7 -> rank 5 (stm frame) between history steps 1 and 0
    sqs = _squares(recs["planes"][:, :26])[0]
    prev_tp, cur_tp = sqs[13 + 6], sqs[6]
    if sqs[13:25].any():
        left = np.nonzero(prev_tp[48:56] & ~cur_tp[48:56])[0]
        arrived = np.nonzero(cur_tp[32:40] & ~prev_tp[32:40])[0]
        if len(left) == 1 and len(arrived) == 1 and left[0] == arrived[0]:
            ep = 40 + int(left[0])
            board.ep_square = ep ^ 56 if black else ep
    return board


class _NpyAppender:
    """Append rows to an .npy file of unknown length; the header is rewritten on close."""
    HEADER = 1024

    def __init__(self, path, dtype, row_shape=()):
        self.path, self.dtype, self.row_shape, self.n = path, np.dtype(dtype), row_shape, 0
        self.f = open(path, "wb")
        self.f.write(b"\0" * self.HEADER)

    def append(self, a):
        a = np.ascontiguousarray(a, dtype=self.dtype)
        assert a.shape[1:] == self.row_shape
        self.f.write(a.tobytes())
        self.n += a.shape[0]

    def close(self):
        d = {"descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False,
             "shape": (self.n,) + tuple(self.row_shape)}
        h = repr(d).encode("latin1")
        body = self.HEADER - 10
        assert len(h) + 1 <= body
        h = h + b" " * (body - len(h) - 1) + b"\n"
        self.f.seek(0)
        self.f.write(b"\x93NUMPY\x01\x00" + np.uint16(body).tobytes() + h)
        self.f.close()


def convert(chunk_paths, out_prefix, min_visits=0, log_every=0):
    """Stream chunks into a pack (format in the module docstring). RAM is bounded by one
    chunk. Returns a stats dict (positions written, skipped by reason)."""
    files = {
        "boards": _NpyAppender(out_prefix + ".boards.npy", np.uint8, (35,)),
        "offsets": _NpyAppender(out_prefix + ".offsets.npy", np.int64),
        "moves": _NpyAppender(out_prefix + ".moves.npy", np.uint16),
        "win": _NpyAppender(out_prefix + ".win.npy", np.uint16),
        "pol": _NpyAppender(out_prefix + ".pol.npy", np.uint16),
        "lc0": _NpyAppender(out_prefix + ".lc0.npy", LC0_DTYPE),
    }
    files["offsets"].append(np.zeros(1, np.int64))
    st = dict(chunks=0, records=0, positions=0, moves=0, invalid=0, low_visits=0,
              bad_chunks=0)
    mtot = 0
    kind = None                                      # 6 or 7: one record version per pack (lc7 rows align)
    t0 = time.time()
    for k, path in enumerate(chunk_paths):
        raw = None
        if isinstance(path, tuple):                  # (name, gzip bytes) from a streamed tar
            path, raw = path
        try:
            recs = read_chunk(path, raw)
        except (ValueError, OSError, EOFError) as e:
            st["bad_chunks"] += 1
            print(f"skip {path}: {e}", file=sys.stderr)
            continue
        v = 7 if recs.dtype == REC7_DTYPE else 6
        if kind is None:
            kind = v
            if v == 7:
                files["lc7"] = _NpyAppender(out_prefix + ".lc7.npy", LC7_DTYPE)
            else:
                files["game"] = _NpyAppender(out_prefix + ".game.npy", np.uint32)
        if v != kind:
            st["bad_chunks"] += 1
            print(f"skip {path}: V{v} records in a V{kind} pack", file=sys.stderr)
            continue
        st["chunks"] += 1; st["records"] += len(recs)
        if not len(recs):
            continue
        d = decode(recs)
        keep = d["valid"] & (recs["visits"] >= min_visits)
        st["invalid"] += int((~d["valid"]).sum())
        st["low_visits"] += int((d["valid"] & ~keep).sum())
        mk = keep[d["rec"]]
        cnt = np.bincount(d["rec"][mk], minlength=len(recs))[keep]
        files["boards"].append(d["keys"][keep])
        files["offsets"].append(mtot + np.cumsum(cnt, dtype=np.int64))
        files["moves"].append(d["code"][mk])
        files["win"].append(np.zeros(int(mk.sum()), np.uint16))
        files["pol"].append(np.round(np.clip(d["prob"][mk], 0, 1) * 65535).astype(np.uint16))
        lc = np.empty(int(keep.sum()), LC0_DTYPE)
        kr = recs[keep]
        for f in ("root_q", "root_d", "best_q", "best_d", "played_q", "result_q",
                  "result_d", "plies_left"):
            lc[f] = kr[f]
        lc["best_code"] = slot_to_code(recs, recs["best_idx"], d["canon"])[keep]
        lc["played_code"] = slot_to_code(recs, recs["played_idx"], d["canon"])[keep]
        files["lc0"].append(lc)
        if v == 7:
            l7 = np.empty(int(keep.sum()), LC7_DTYPE)
            res = kr["reserved"]
            l7["q_st"], l7["d_st"] = kr["q_st"], kr["d_st"]
            l7["q_st_c"], l7["d_st_c"], l7["q_after"] = res[:, 1], res[:, 2], res[:, 3]
            l7["visits"] = np.minimum(kr["visits"], 65535)
            l7["prov"] = res[:, 0].astype(np.uint8)
            # the opponent's reply = the next record's played move in OUR code (its own frame), only where the next
            # record is the next ply (opp_played_idx agrees) and decodes (an FRC castling move would not map)
            pc = slot_to_code(recs, recs["played_idx"], d["canon"])
            opp = np.full(len(recs), 0xFFFF, np.uint16)
            ok = (recs["opp_played_idx"][:-1] == recs["played_idx"][1:]) & d["valid"][1:]
            opp[:-1] = np.where(ok, pc[1:], 0xFFFF)
            l7["opp_code"] = opp[keep]
            l7["game"] = st["chunks"] - 1
            l7["ply"] = np.arange(len(recs))[keep]
            files["lc7"].append(l7)
        else:
            files["game"].append(np.full(int(keep.sum()), st["chunks"] - 1, np.uint32))
        mtot += int(cnt.sum())
        st["positions"] += int(keep.sum()); st["moves"] = mtot
        if log_every and (k + 1) % log_every == 0:
            dt = time.time() - t0
            print(f"[{dt:6.0f}s] {k+1} chunks {st['positions']:,} pos "
                  f"({st['positions']/dt:,.0f}/s)", flush=True)
    for f in files.values():
        f.close()
    st["seconds"] = time.time() - t0
    return st


LISTING = "https://storage.lczero.org/files/training_data/{run}/"
UA = {"User-Agent": "curl/8.0"}           # the server answers urllib's default agent with 403


def list_tars(run="test80", years=("2024", "2025"), min_bytes=100 << 20):
    """(name, bytes) of the run's hourly tars from the given years, larger than min_bytes
    (2026 test80 tars are 10 KB stubs)."""
    import re, urllib.request
    req = urllib.request.Request(LISTING.format(run=run), headers=UA)
    html = urllib.request.urlopen(req, timeout=120).read().decode()
    out = []
    for name, size in re.findall(r'href="([^"]+\.tar)">[^<]*</a>\s+\S+\s+\S+\s+(\d+)', html):
        m = re.search(r"-(\d{8})-\d{4}\.tar$", name)
        if m and m.group(1)[:4] in years and int(size) >= min_bytes:
            out.append((name, int(size)))
    return out


def stream_tar(url):
    """Yield (name, gzip bytes) of every .gz member of a remote tar, streamed: nothing is
    written to disk."""
    import tarfile, urllib.request
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=600) as r, tarfile.open(fileobj=r, mode="r|") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".gz"):
                yield m.name, t.extractfile(m).read()


def _build_one(job):
    url, prefix = job
    for attempt in range(3):
        try:
            return convert(stream_tar(url), prefix)
        except Exception as e:                       # a dropped connection: redo this tar
            print(f"{url}: {type(e).__name__}: {e} (attempt {attempt + 1})", file=sys.stderr, flush=True)
    return None


def merge(prefixes, out_prefix):
    """Concatenate packs (all six files, + lc7 for V7 packs / game for V6 packs: game ids offset per pack) into one,
    streamed."""
    files = {k: None for k in ("boards", "offsets", "moves", "win", "pol", "lc0")}
    if prefixes and os.path.exists(f"{prefixes[0]}.lc7.npy"):
        files["lc7"] = None
    elif prefixes and os.path.exists(f"{prefixes[0]}.game.npy"):
        files["game"] = None
    mtot = goff = 0
    for i, pre in enumerate(prefixes):
        arrs = {k: np.load(f"{pre}.{k}.npy", mmap_mode="r") for k in files}
        if files["boards"] is None:
            files = {k: _NpyAppender(f"{out_prefix}.{k}.npy", a.dtype, a.shape[1:]) for k, a in arrs.items()}
            files["offsets"].append(np.zeros(1, np.int64))
        for k, a in arrs.items():
            if k == "offsets":
                files[k].append(np.asarray(a[1:]) + mtot)
            elif k == "lc7":
                for j in range(0, len(a), 1 << 24):
                    b = np.array(a[j:j + (1 << 24)])
                    b["game"] += goff
                    files[k].append(b)
            elif k == "game":
                for j in range(0, len(a), 1 << 24):
                    files[k].append(np.asarray(a[j:j + (1 << 24)]) + np.uint32(goff))
            else:
                for j in range(0, len(a), 1 << 24):
                    files[k].append(np.asarray(a[j:j + (1 << 24)]))
        mtot += int(arrs["offsets"][-1])
        if "lc7" in arrs and len(arrs["lc7"]):
            goff += int(arrs["lc7"]["game"].max()) + 1
        if "game" in arrs and len(arrs["game"]):
            goff += int(np.asarray(arrs["game"]).max()) + 1
    for f in files.values():
        f.close()
    return mtot


def build(out_prefix, ntars, run="test80", years=("2024", "2025"), procs=8, seed=0):
    """ntars tars spread evenly over the run's (years) tars -> one pack at out_prefix."""
    from multiprocessing import Pool
    tars = list_tars(run, years)
    if not tars:
        raise SystemExit(f"no tars of {run} in {years}")
    pick = [tars[int(i)] for i in np.linspace(0, len(tars) - 1, min(ntars, len(tars)))]
    print(f"{len(tars)} tars of {run} {years} ({sum(s for _, s in tars) / 1e12:.1f} TB); taking "
          f"{len(pick)} ({sum(s for _, s in pick) / 1e9:.1f} GB): {pick[0][0]} .. {pick[-1][0]}", flush=True)
    jobs = [(LISTING.format(run=run) + n, f"{out_prefix}_part{i:03d}") for i, (n, _) in enumerate(pick)]
    t0 = time.time()
    with Pool(procs) as pool:
        res = []
        for j, st in zip(jobs, pool.imap(_build_one, jobs)):
            res.append((j[1], st))
            print(f"[{time.time() - t0:6.0f}s] {os.path.basename(j[1])}: {st}", flush=True)
    parts = [p for p, st in res if st and st["positions"]]
    tot = {k: sum(st[k] for _, st in res if st) for k in ("records", "positions", "invalid", "bad_chunks")}
    merge(parts, out_prefix)
    for p in parts:
        for k in ("boards", "offsets", "moves", "win", "pol", "lc0"):
            os.remove(f"{p}.{k}.npy")
    tot.update(failed_tars=sum(1 for _, st in res if not st), seconds=time.time() - t0)
    return tot


def stats(chunk_paths):
    from collections import Counter
    fmt, n, inv, pl, vis, nleg = Counter(), 0, 0, [], [], []
    for p in chunk_paths:
        recs = read_chunk(p)
        d = decode(recs)
        fmt.update(recs["input_format"].tolist())
        n += len(recs); inv += int((~d["valid"]).sum())
        pl.append(recs["plies_left"]); vis.append(recs["visits"]); nleg.append(d["nlegal"])
    pl, vis, nleg = (np.concatenate(x) if x else np.zeros(0) for x in (pl, vis, nleg))
    return dict(chunks=len(chunk_paths), records=n, invalid=inv, input_format=dict(fmt),
                mean_plies_left=float(pl.mean()) if n else 0.0,
                mean_visits=float(vis.mean()) if n else 0.0,
                min_visits=int(vis.min()) if n else 0,
                mean_legal=float(nleg.mean()) if n else 0.0)


def _expand(args):
    import glob
    out = []
    for a in args:
        out += sorted(glob.glob(a)) if any(c in a for c in "*?[") else [a]
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "build":
        # build OUT_PREFIX NTARS [RUN] [YEARS] [PROCS]
        out, nt = sys.argv[2], int(sys.argv[3])
        run = sys.argv[4] if len(sys.argv) > 4 else "test80"
        yrs = tuple(sys.argv[5].split(",")) if len(sys.argv) > 5 else ("2024", "2025")
        pr = int(sys.argv[6]) if len(sys.argv) > 6 else 8
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        print(build(out, nt, run, yrs, pr)); sys.exit(0)
    if len(sys.argv) < 3 or sys.argv[1] not in ("convert", "stats"):
        print(__doc__.rsplit("usage:", 1)[1]); sys.exit(2)
    argv = sys.argv[2:]
    mv = 0
    if "--min-visits" in argv:
        i = argv.index("--min-visits"); mv = int(argv[i + 1]); del argv[i:i + 2]
    if sys.argv[1] == "convert":
        out, chunks = argv[0], _expand(argv[1:])
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        st = convert(chunks, out, min_visits=mv, log_every=1000)
        st["pos_per_s"] = st["positions"] / max(st["seconds"], 1e-9)
        print(st)
    else:
        print(stats(_expand(argv)))

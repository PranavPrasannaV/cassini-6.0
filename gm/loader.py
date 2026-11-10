"""Batches of grouped ChessBench positions for MambaGM, decoded on the GPU.

The reduce stage leaves per-bucket arrays (layout in data/chessbench_reduce.py). This
loader concatenates the buckets it is given into RAM, samples positions uniformly without
replacement, gathers each position's move list on the CPU (numpy, a background thread),
and decodes boards, canonicalises to the side to move and builds dense targets on the GPU.
The data is first packed into four flat memory-mapped files (pack()).

Batch (all on device):
  pieces (B,64) long    canonical pieces: 0 empty, 1-6 ours PNBRQK, 7-12 theirs
  glob   (B,15) float   castling us K,Q them K,Q | ep file one-hot (9) | halfmove/100 | colour
  ep_sq  (B,) long      canonical en-passant target square, 64 = none
  win    (B,NUM_MOVES)  Stockfish win probability after each legal move (0 where illegal)
  legal  (B,NUM_MOVES)  bool
"""
import json, os, queue, threading

import numpy as np
import torch

from model import NUM_MOVES
import targets


def pack(data_dir, buckets, out_prefix):
    """Concatenate reduced buckets into four flat .npy files, streamed (bounded RAM).

    Training processes then memory-map them, so every DDP rank on a node shares one copy
    in the page cache instead of holding its own ~80 GB.
    """
    pres = [os.path.join(data_dir, f"b{b:03d}") for b in buckets]
    pres = [p for p in pres if os.path.exists(p + ".boards.npy")]
    counts = [np.load(p + ".counts.npy", mmap_mode="r") for p in pres]
    P = sum(len(c) for c in counts); M = int(sum(int(c.sum(dtype=np.int64)) for c in counts))
    out = {
        "boards": np.lib.format.open_memmap(out_prefix + ".boards.npy", "w+", np.uint8, (P, 35)),
        "offsets": np.lib.format.open_memmap(out_prefix + ".offsets.npy", "w+", np.int64, (P + 1,)),
        "moves": np.lib.format.open_memmap(out_prefix + ".moves.npy", "w+", np.uint16, (M,)),
        "win": np.lib.format.open_memmap(out_prefix + ".win.npy", "w+", np.uint16, (M,)),
    }
    pi = mi = 0
    out["offsets"][0] = 0
    for p, c in zip(pres, counts):
        n, m = len(c), int(c.sum(dtype=np.int64))
        out["boards"][pi:pi + n] = np.load(p + ".boards.npy")
        out["offsets"][pi + 1:pi + n + 1] = mi + np.cumsum(c, dtype=np.int64)
        out["moves"][mi:mi + m] = np.load(p + ".moves.npy")
        out["win"][mi:mi + m] = np.load(p + ".win.npy")
        pi += n; mi += m
    for a in out.values():
        a.flush()
    return P, M


def load_packed(prefix):
    return tuple(np.load(f"{prefix}.{k}.npy", mmap_mode="r")
                 for k in ("boards", "offsets", "moves", "win"))


def gather(arrs, idx):
    """Positions idx of packed arrays -> CPU tensors (boards, row, moves, win) for decode()."""
    boards, offsets, moves, wins = arrs
    lo, hi = np.asarray(offsets[idx]), np.asarray(offsets[idx + 1])
    cnt = (hi - lo).astype(np.int64)
    row = np.repeat(np.arange(len(idx)), cnt)
    flat = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
    out = (torch.from_numpy(np.ascontiguousarray(boards[idx])),
           torch.from_numpy(row),
           torch.from_numpy(moves[flat].astype(np.int32)),
           torch.from_numpy(wins[flat].astype(np.int32)))
    return tuple(t.pin_memory() for t in out) if torch.cuda.is_available() else out


def fixed_batches(prefix, batch_size, k, rank=0, world=1):
    """The first k batches GroupedLoader(prefix, start=0) gives this rank, as CPU tensors: a
    fixed validation set, so successive val checks score the same positions."""
    arrs = load_packed(prefix)
    perm = np.random.default_rng(0).permutation(len(arrs[0]))[rank::world]
    return [gather(arrs, np.sort(perm[s * batch_size:(s + 1) * batch_size])) for s in range(k)]


class GroupedLoader:
    """Uniform sampling without replacement: epoch e is permutation rng(e) of all positions,
    each rank takes its stride, in batches. start = batches this rank has already consumed
    (across epochs); a resumed run passes its saved cursor and continues where it stopped."""

    def __init__(self, prefix, batch_size, device, seed=0, rank=0, world=1, prefetch=6, start=0,
                 arrs=None, start_b=0):
        self.arrs = load_packed(prefix) if arrs is None else arrs
        # Bt4Loader(subset=N) sets self.sub (sorted position indices) before this runs: epochs cover those only
        self.n = len(self.arrs[0]) if getattr(self, "sub", None) is None else len(self.sub)
        self.B, self.device = batch_size, device
        self.rank, self.world = rank, world
        self.per_epoch = len(range(rank, self.n, world)) // batch_size
        if self.per_epoch < 1:
            raise ValueError(f"{prefix}: fewer than one batch of {batch_size} per rank")
        self.epoch, self.skip = divmod(int(start), self.per_epoch)
        if start_b and int(start_b) != batch_size:
            # train.py --cursor-rows: start counts batches of start_b rows (the resume changed the rows per rank per
            # step, e.g. --lc0 added). Stay in the same epoch and continue at the first batch of batch_size at or
            # after the rows already taken (none replayed, under one batch skipped)
            e, s = divmod(int(start), len(range(rank, self.n, world)) // int(start_b))
            self.epoch, self.skip = e, -(-s * int(start_b) // batch_size)
            if self.skip >= self.per_epoch:
                self.epoch, self.skip = e + 1, 0
        self.start = self.epoch * self.per_epoch + self.skip     # the cursor in batches of batch_size
        self.q = queue.Queue(maxsize=prefetch)
        self._stop = False
        self.thread = threading.Thread(target=self._producer, daemon=True)
        self.thread.start()

    def _producer(self):
        while not self._stop:
            # Same permutation on every rank (seeded by epoch), each rank takes its stride.
            perm = np.random.default_rng(self.epoch).permutation(self.n)[self.rank::self.world]
            for b in range(self.skip, self.per_epoch):
                if self._stop:
                    return
                self.q.put(gather(self.arrs, np.sort(perm[b * self.B:(b + 1) * self.B])))
            self.skip = 0
            self.epoch += 1

    def __iter__(self):
        return self

    def __next__(self):
        boards, row, mv, win = self.q.get()
        d = self.device
        return decode(boards.to(d, non_blocking=True), row.to(d, non_blocking=True),
                      mv.to(d, non_blocking=True), win.to(d, non_blocking=True))

    def close(self):
        self._stop = True


def decode(boards, row, mv, win16):
    """boards (B,35) uint8 board keys -> canonical model inputs and dense targets."""
    B = boards.shape[0]
    dev = boards.device
    pieces, glob, ep_sq = decode_board(boards)
    black = glob[:, 14].bool()
    idx = move_index(mv.long(), black[row])
    win = torch.zeros(B, NUM_MOVES, device=dev)
    legal = torch.zeros(B, NUM_MOVES, dtype=torch.bool, device=dev)
    win[row, idx] = win16.float() / 65535.0
    legal[row, idx] = True
    return pieces, glob, ep_sq, win, legal


def decode_board(boards):
    """boards (B,35) uint8 board keys -> canonical (pieces, glob, ep_sq), no targets."""
    B = boards.shape[0]
    dev = boards.device
    b = boards.long()
    nib = torch.stack([b[:, :32] & 15, b[:, :32] >> 4], dim=2).reshape(B, 64)  # a1..h8
    black = (b[:, 32] & 1).bool()
    cast = (b[:, 32] >> 1) & 15
    ep_file = b[:, 33]                       # 0 none, 1..8
    half = b[:, 34].float()

    sq = torch.arange(64, device=dev)
    src = torch.where(black.unsqueeze(1), sq ^ 56, sq)          # mirror ranks for black
    pieces = torch.gather(nib, 1, src)
    swapped = torch.where(pieces == 0, pieces, torch.where(pieces <= 6, pieces + 6, pieces - 6))
    pieces = torch.where(black.unsqueeze(1), swapped, pieces)

    wk, wq, bk, bq = (cast & 1), (cast >> 1) & 1, (cast >> 2) & 1, (cast >> 3) & 1
    us_k = torch.where(black, bk, wk); us_q = torch.where(black, bq, wq)
    th_k = torch.where(black, wk, bk); th_q = torch.where(black, wq, bq)
    glob = torch.zeros(B, 15, device=dev)
    glob[:, 0], glob[:, 1], glob[:, 2], glob[:, 3] = us_k, us_q, th_k, th_q
    glob[torch.arange(B, device=dev), 4 + ep_file] = 1.0
    glob[:, 13] = half / 100.0
    glob[:, 14] = black.float()
    # Canonically the side to move always captures en passant onto the 6th rank.
    ep_sq = torch.where(ep_file > 0, 40 + ep_file - 1, torch.full_like(ep_file, 64))
    return pieces, glob, ep_sq


def move_index(code, black):
    """Packed move (from | to<<6 | promo<<12, real orientation) -> canonical index."""
    fr, to, promo = code & 63, (code >> 6) & 63, code >> 12
    fr = torch.where(black, fr ^ 56, fr); to = torch.where(black, to ^ 56, to)
    under = (promo >= 1) & (promo <= 3)
    ff, tf = fr & 7, to & 7
    under_idx = 4096 + ((ff * 3 + (tf - ff + 1)) * 3 + (promo - 1))
    return torch.where(under, under_idx, fr * 64 + to)


class Lc0Loader(GroupedLoader):
    """Batches of an Lc0 pack (data/lc0_v6.py convert): same sampling and resume cursor as
    GroupedLoader, plus each move's visit probability and the per-position Lc0 values.
    next() -> a targets.py batch dict:
      policy target  the MCTS visit distribution
      Q targets      only the best and the played move: expected score (1 + q) / 2 of
                     best_q / played_q (Lc0 stores no value for the other moves)
      value          w_root * (1 + root_q)/2 + (1 - w_root) * (1 + result_q)/2
      moves left     plies_left (a moves-left head is trained on these rows only)"""

    def __init__(self, prefix, batch_size, device, w_root=0.75, qmin=0.0, aux7=False, **kw):
        self.pol = np.load(prefix + ".pol.npy", mmap_mode="r")
        self.lc0 = np.load(prefix + ".lc0.npy", mmap_mode="r")
        self.w_root = w_root
        # aux7 (opt-in): a V7 pack's lc7 rows (data/lc0_v6.py) -> the batch keys qst / qstmask (Lc0's short-term
        # value q_st as expected score) and oppt / oppmask (the opponent's reply to the played move)
        self.lc7 = np.load(prefix + ".lc7.npy", mmap_mode="r") if aux7 else None
        # qmin (0 = off): on t1_pack packs, a per-move Q target only for moves that hold at least
        # this share of the root visits (0.0375 ~ 30 of BT4's 800 nodes); a single-visit Q is noise
        self.qmin = float(qmin)
        # packs from data/t1_pack.py: per-move Q of every searched move (qall, expected score * 65535)
        # where qmask is set. Without them, Q targets cover the best and played moves only
        self.qall = self.qmask_all = None
        if os.path.exists(prefix + ".qmask.npy"):
            self.qall = np.load(prefix + ".qall.npy", mmap_mode="r")
            self.qmask_all = np.load(prefix + ".qmask.npy", mmap_mode="r")
        super().__init__(prefix, batch_size, device, **kw)

    def _producer(self):
        while not self._stop:
            perm = np.random.default_rng(self.epoch).permutation(self.n)[self.rank::self.world]
            for b in range(self.skip, self.per_epoch):
                if self._stop:
                    return
                idx = np.sort(perm[b * self.B:(b + 1) * self.B])
                boards, row, mv, _ = gather(self.arrs, idx)
                offsets = self.arrs[1]
                lo, hi = np.asarray(offsets[idx]), np.asarray(offsets[idx + 1])
                cnt = (hi - lo).astype(np.int64)
                flat = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
                pol = torch.from_numpy(self.pol[flat].astype(np.int32))
                lc = self.lc0[idx]
                f = {k: torch.from_numpy(np.ascontiguousarray(lc[k]).astype(np.float32))
                     for k in ("root_q", "best_q", "played_q", "result_q", "plies_left")}
                codes = torch.from_numpy(np.stack([lc["best_code"], lc["played_code"]], 1).astype(np.int32))
                if self.qall is not None:
                    f["qall"] = torch.from_numpy(self.qall[flat].astype(np.float32))
                    f["qmask_all"] = torch.from_numpy(self.qmask_all[flat].astype(np.float32))
                if self.lc7 is not None:                  # aux7
                    l7 = self.lc7[idx]
                    f["q_st"] = torch.from_numpy(np.ascontiguousarray(l7["q_st"]).astype(np.float32))
                    f["opp_code"] = torch.from_numpy(np.ascontiguousarray(l7["opp_code"]).astype(np.int64))
                out = (boards, row, mv, pol, codes, f)
                if torch.cuda.is_available():
                    out = (*(t.pin_memory() for t in out[:5]), {k: v.pin_memory() for k, v in f.items()})
                self.q.put(out)
            self.skip = 0
            self.epoch += 1

    def __next__(self):
        boards, row, mv, pol, codes, f = self.q.get()
        d = self.device
        boards, row, mv, pol, codes = (t.to(d, non_blocking=True) for t in (boards, row, mv, pol, codes))
        f = {k: v.to(d, non_blocking=True) for k, v in f.items()}
        B = boards.shape[0]
        pieces, glob, ep_sq = decode_board(boards)
        black = glob[:, 14].bool()
        idx = move_index(mv.long(), black[row])
        legal = torch.zeros(B, NUM_MOVES, dtype=torch.bool, device=d)
        legal[row, idx] = True
        pt = torch.zeros(B, NUM_MOVES, device=d)
        pt[row, idx] = pol.float() / 65535.0
        pt = pt / pt.sum(-1, keepdim=True).clamp_min(1e-6)
        r = torch.arange(B, device=d)
        win = torch.zeros(B, NUM_MOVES, device=d)
        qmask = torch.zeros_like(legal)
        bi = move_index(codes[:, 0].long(), black); pi = move_index(codes[:, 1].long(), black)
        if "qall" in f:                             # t1_pack: every searched move's Q
            win[row, idx] = f["qall"] / 65535.0
            qmask[row, idx] = f["qmask_all"] > 0
            if self.qmin > 0:
                qmask[row, idx] &= pol.float() >= self.qmin * 65535.0 - 0.5
        else:
            # played first, best second: when they coincide the best move's value wins
            win[r, pi] = (1 + f["played_q"]) / 2; qmask[r, pi] = True
            win[r, bi] = (1 + f["best_q"]) / 2; qmask[r, bi] = True
        qmask &= legal
        vt = self.w_root * (1 + f["root_q"]) / 2 + (1 - self.w_root) * (1 + f["result_q"]) / 2
        t = torch.ones(B, dtype=torch.bool, device=d)
        out = {"pieces": pieces, "glob": glob, "ep_sq": ep_sq, "legal": legal, "win": win,
               "qmask": qmask, "pol": pt, "ptgt": t, "pmask": t, "vt": vt.clamp(0, 1), "vmask": t,
               "mlt": f["plies_left"].clamp_min(0), "mlmask": t}
        if "q_st" in f:                                   # aux7
            qs = f["q_st"]
            out["qstmask"] = torch.isfinite(qs)
            out["qst"] = ((1 + qs.nan_to_num(0.0)) / 2).clamp(0, 1)
            oc = f["opp_code"]
            pr = oc >> 12
            # 0xFFFF = no reply (game end / next record skipped); the opponent's under-promotions land on canonical
            # rank 1, where PairHead has no under-promotion slots: no target
            ok = (oc != 0xFFFF) & ~((pr >= 1) & (pr <= 3))
            out["oppt"] = torch.where(ok, move_index(oc, black), torch.zeros_like(oc))
            out["oppmask"] = ok
        return out


BT4_MOVE_KEYS = ("win", "qmask")      # per-move arrays of a --topk pack (data/bt4_label.py)
BT4_POS_KEYS = ("bt4",)               # per-position arrays (W/D/L, q, moves left)


def bt4_merge(parts_dir, out_prefix):
    """The BT4 label parts in parts_dir (p<START>_<N>[_kK].{pol,offsets}.npy [+ win, qmask, bt4],
    each the labels of train positions [START, START+N) from data/bt4_label.py) -> one pack
    out.pol.npy, out.offsets.npy (rebased to 0), the extra arrays every part has (win/qmask =
    BT4's child-evaluated Q of the top-K moves, bt4 = its W/D/L per position) and out.meta.json
    {start, n, parts, keys}. The parts must tile one contiguous range and carry the same set of
    arrays."""
    import glob, re
    parts = []
    for f in glob.glob(os.path.join(parts_dir, "p*_*.pol.npy")):
        m = re.search(r"p(\d+)_(\d+)(_k\d+)?\.pol\.npy$", f)
        if m:
            parts.append((int(m.group(1)), int(m.group(2)), f[:-len(".pol.npy")]))
    if not parts:
        raise SystemExit(f"bt4_merge: no parts in {parts_dir}")
    parts.sort()
    for (s0, n0, _), (s1, _, _) in zip(parts, parts[1:]):
        if s0 + n0 != s1:
            raise SystemExit(f"bt4_merge: parts do not tile: [{s0},{s0 + n0}) then {s1}")
    keys = [k for k in BT4_MOVE_KEYS + BT4_POS_KEYS if os.path.exists(parts[0][2] + f".{k}.npy")]
    for _, _, p in parts:
        have = [k for k in BT4_MOVE_KEYS + BT4_POS_KEYS if os.path.exists(p + f".{k}.npy")]
        if have != keys:
            raise SystemExit(f"bt4_merge: {p} has arrays {have}, the first part {keys}")
    offs = [np.load(p + ".offsets.npy", mmap_mode="r") for _, _, p in parts]
    pols = [np.load(p + ".pol.npy", mmap_mode="r") for _, _, p in parts]
    extra = {k: [np.load(p + f".{k}.npy", mmap_mode="r") for _, _, p in parts] for k in keys}
    for i, ((s, n, p), o, q) in enumerate(zip(parts, offs, pols)):
        if len(o) != n + 1 or int(o[0]) != 0 or int(o[-1]) != len(q):
            raise SystemExit(f"bt4_merge: {p}: offsets/pol sizes disagree")
        for k in keys:
            want = len(q) if k in BT4_MOVE_KEYS else n
            if len(extra[k][i]) != want:
                raise SystemExit(f"bt4_merge: {p}: {k} has {len(extra[k][i])} rows, expected {want}")
    P, M = sum(n for _, n, _ in parts), sum(len(q) for q in pols)
    oo = np.lib.format.open_memmap(out_prefix + ".offsets.npy", "w+", np.int64, (P + 1,))
    pp = np.lib.format.open_memmap(out_prefix + ".pol.npy", "w+", np.uint16, (M,))
    outs = {k: np.lib.format.open_memmap(out_prefix + f".{k}.npy", "w+", extra[k][0].dtype,
                                         (M if k in BT4_MOVE_KEYS else P,)) for k in keys}
    pi = mi = 0
    oo[0] = 0
    for i, ((s, n, _), o, q) in enumerate(zip(parts, offs, pols)):
        oo[pi + 1:pi + n + 1] = mi + np.asarray(o[1:])
        for a in range(0, len(q), 1 << 28):
            pp[mi + a:mi + min(a + (1 << 28), len(q))] = q[a:a + (1 << 28)]
            for k in BT4_MOVE_KEYS:
                if k in outs:
                    outs[k][mi + a:mi + min(a + (1 << 28), len(q))] = extra[k][i][a:a + (1 << 28)]
        for k in BT4_POS_KEYS:
            if k in outs:
                outs[k][pi:pi + n] = extra[k][i]
        pi += n; mi += len(q)
    oo.flush(); pp.flush()
    for a in outs.values():
        a.flush()
    meta = {"start": parts[0][0], "n": P, "parts": [os.path.basename(p) for _, _, p in parts], "keys": keys}
    with open(out_prefix + ".meta.json", "w") as f:
        json.dump(meta, f)
    return meta


def _bt4_part_range(name):
    import re
    m = re.match(r"p(\d+)_(\d+)(_k\d+)?$", name)
    if not m:
        raise SystemExit(f"bt4_stream: bad part name {name}")
    return int(m.group(1)), int(m.group(2))


def bt4_stream_init(parts_dir, out_prefix, names):
    """bt4_merge one part at a time, so the parts never all sit on disk next to the merged pack. Needs every part's
    offsets and part 0's other arrays in parts_dir; allocates the merged pack, writes its offsets and saves the layout
    to out_prefix.stream.json. Then bt4_stream_add per part (the caller deletes the part's files after each) and
    bt4_stream_finish. Same output as bt4_merge over the same parts."""
    names = [x for x in names.split(",") if x] if isinstance(names, str) else list(names)
    parts = sorted((_bt4_part_range(x) + (x,)) for x in names)
    for (s0, n0, _), (s1, _, _) in zip(parts, parts[1:]):
        if s0 + n0 != s1:
            raise SystemExit(f"bt4_merge: parts do not tile: [{s0},{s0 + n0}) then {s1}")
    full = [x for _, _, x in parts if os.path.exists(os.path.join(parts_dir, x + ".pol.npy"))]
    if not full:
        raise SystemExit(f"bt4_stream: no part in {parts_dir} has its arrays yet (fetch one before init)")
    first = os.path.join(parts_dir, full[0])
    keys = [k for k in BT4_MOVE_KEYS + BT4_POS_KEYS if os.path.exists(first + f".{k}.npy")]
    dts = {k: np.load(first + f".{k}.npy", mmap_mode="r").dtype for k in keys}
    lay, P, M = [], 0, 0
    for s, n, x in parts:
        o = np.load(os.path.join(parts_dir, x + ".offsets.npy"), mmap_mode="r")
        if len(o) != n + 1 or int(o[0]) != 0:
            raise SystemExit(f"bt4_merge: {x}: offsets/pol sizes disagree")
        lay.append({"name": x, "start": s, "n": n, "m": int(o[-1]), "pi": P, "mi": M, "done": False})
        P += n; M += int(o[-1])
    oo = np.lib.format.open_memmap(out_prefix + ".offsets.npy", "w+", np.int64, (P + 1,))
    oo[0] = 0
    for e in lay:
        o = np.load(os.path.join(parts_dir, e["name"] + ".offsets.npy"), mmap_mode="r")
        oo[e["pi"] + 1:e["pi"] + e["n"] + 1] = e["mi"] + np.asarray(o[1:])
    oo.flush(); del oo
    np.lib.format.open_memmap(out_prefix + ".pol.npy", "w+", np.uint16, (M,)).flush()
    for k in keys:
        np.lib.format.open_memmap(out_prefix + f".{k}.npy", "w+", dts[k], (M if k in BT4_MOVE_KEYS else P,)).flush()
    with open(out_prefix + ".stream.json", "w") as f:
        json.dump({"parts": lay, "keys": keys, "P": P, "M": M}, f)
    return {"P": P, "M": M, "keys": keys, "parts": len(lay)}


def bt4_stream_add(parts_dir, out_prefix, name):
    """Copy part `name` (its offsets, pol and the extra arrays, all in parts_dir) into the pack bt4_stream_init made."""
    with open(out_prefix + ".stream.json") as f:
        st = json.load(f)
    e = next((x for x in st["parts"] if x["name"] == name), None)
    if e is None:
        raise SystemExit(f"bt4_stream: {name} is not in the layout")
    p = os.path.join(parts_dir, name)
    have = [k for k in BT4_MOVE_KEYS + BT4_POS_KEYS if os.path.exists(p + f".{k}.npy")]
    if have != st["keys"]:
        raise SystemExit(f"bt4_merge: {p} has arrays {have}, the first part {st['keys']}")
    o = np.load(p + ".offsets.npy", mmap_mode="r")
    q = np.load(p + ".pol.npy", mmap_mode="r")
    n, m = e["n"], e["m"]
    if len(o) != n + 1 or int(o[0]) != 0 or int(o[-1]) != len(q) or len(q) != m:
        raise SystemExit(f"bt4_merge: {p}: offsets/pol sizes disagree")
    extra = {k: np.load(p + f".{k}.npy", mmap_mode="r") for k in st["keys"]}
    for k in st["keys"]:
        want = m if k in BT4_MOVE_KEYS else n
        if len(extra[k]) != want:
            raise SystemExit(f"bt4_merge: {p}: {k} has {len(extra[k])} rows, expected {want}")
    oo = np.load(out_prefix + ".offsets.npy", mmap_mode="r")
    if not np.array_equal(np.asarray(oo[e["pi"] + 1:e["pi"] + n + 1]), e["mi"] + np.asarray(o[1:])):
        raise SystemExit(f"bt4_stream: {p}: offsets differ from the ones init wrote")
    pi, mi = e["pi"], e["mi"]
    pp = np.load(out_prefix + ".pol.npy", mmap_mode="r+")
    outs = {k: np.load(out_prefix + f".{k}.npy", mmap_mode="r+") for k in st["keys"]}
    for a in range(0, m, 1 << 28):
        b = min(a + (1 << 28), m)
        pp[mi + a:mi + b] = q[a:b]
        for k in BT4_MOVE_KEYS:
            if k in outs:
                outs[k][mi + a:mi + b] = extra[k][a:b]
    for k in BT4_POS_KEYS:
        if k in outs:
            outs[k][pi:pi + n] = extra[k]
    pp.flush()
    for x in outs.values():
        x.flush()
    del pp, outs
    e["done"] = True
    with open(out_prefix + ".stream.json.tmp", "w") as f:
        json.dump(st, f)
    os.replace(out_prefix + ".stream.json.tmp", out_prefix + ".stream.json")


def bt4_stream_finish(out_prefix):
    """Every part added -> out_prefix.meta.json (the meta bt4_merge writes); the layout file is removed."""
    with open(out_prefix + ".stream.json") as f:
        st = json.load(f)
    left = [e["name"] for e in st["parts"] if not e["done"]]
    if left:
        raise SystemExit(f"bt4_stream: parts not added: {left[:5]} ({len(left)})")
    meta = {"start": st["parts"][0]["start"], "n": st["P"], "parts": [e["name"] for e in st["parts"]], "keys": st["keys"]}
    with open(out_prefix + ".meta.json", "w") as f:
        json.dump(meta, f)
    os.remove(out_prefix + ".stream.json")
    return meta


class Bt4Loader(GroupedLoader):
    """BT4 distillation: ChessBench rows of the train positions [start, start+n) that Leela's BT4
    labelled (bt4_merge), with BT4's policy (softmax of its raw logits over the legal moves,
    temperature 1) as the policy target. By default Q and
    value targets stay Stockfish's (targets.from_cb). The rows come from the train pack itself,
    sliced; the labeller copied its move lists in order, which the constructor checks position by
    position. Same sampling and resume cursor as GroupedLoader.

    On a --topk pack (bt4_merge keys win, qmask, bt4):
      q_src  "sf"  Stockfish's Q on every legal move (default, as above)
             "bt4" BT4's child-evaluated Q on the top-K moves only (qmask = BT4's); other moves
                   get no Q target
             "mix" mix * BT4 + (1 - mix) * Stockfish on the top-K moves, Stockfish alone elsewhere
      v_src  "sf" the best move's Stockfish win probability (default); "bt4" BT4's expected score
             (1 + q) / 2 for the side to move; "mix" their mix-weighted mean
    Both teachers score the mover's expected result in [0, 1], so the mix is in one unit.
      wdl_src "none" (default) or "bt4": BT4's win / draw / loss probabilities for the side to
             move as b["wdlt"] (B, 3), with b["wdlmask"] (rows whose three sum to more than 0.5)."""

    def __init__(self, prefix, src, batch_size, device, q_src="sf", v_src="sf", mix=0.5, ml_src="none", subset=0,
                 first=0, wdl_src="none", **kw):
        meta = json.load(open(prefix + ".meta.json"))
        s, n = int(meta["start"]), int(meta["n"])
        if q_src not in ("sf", "bt4", "mix") or v_src not in ("sf", "bt4", "mix"):
            raise ValueError(f"Bt4Loader: q_src / v_src must be sf, bt4 or mix, got {q_src} / {v_src}")
        if not 0.0 <= float(mix) <= 1.0:
            raise ValueError(f"Bt4Loader: mix must be in [0, 1], got {mix}")
        keys = meta.get("keys", [])
        if q_src != "sf" and not all(k in keys for k in BT4_MOVE_KEYS):
            raise ValueError(f"{prefix}: q_src={q_src} needs a --topk pack (win, qmask); it has {keys}")
        if v_src != "sf" and "bt4" not in keys:
            raise ValueError(f"{prefix}: v_src={v_src} needs the per-position bt4 array; it has {keys}")
        if ml_src not in ("none", "bt4"):
            raise ValueError(f"Bt4Loader: ml_src must be none or bt4, got {ml_src}")
        if ml_src == "bt4" and "bt4" not in keys:
            raise ValueError(f"{prefix}: ml_src=bt4 needs the per-position bt4 array; it has {keys}")
        if wdl_src not in ("none", "bt4"):
            raise ValueError(f"Bt4Loader: wdl_src must be none or bt4, got {wdl_src}")
        if wdl_src == "bt4" and "bt4" not in keys:
            raise ValueError(f"{prefix}: wdl_src=bt4 needs the per-position bt4 array; it has {keys}")
        self.wdl_src = wdl_src
        self.q_src, self.v_src, self.mix = q_src, v_src, float(mix)
        self.ml_src = ml_src       # "bt4": BT4's moves-left output (plies) as the mlt target
        boards, offsets, moves, win = load_packed(src)
        if s + n > len(boards):
            raise ValueError(f"{prefix}: positions [{s},{s + n}) beyond {src}'s {len(boards):,}")
        o = np.load(prefix + ".offsets.npy", mmap_mode="r")
        lo, hi = int(offsets[s]), int(offsets[s + n])
        self.pol = np.load(prefix + ".pol.npy", mmap_mode="r")
        if len(o) != n + 1 or int(o[-1]) != hi - lo or len(self.pol) != hi - lo:
            raise ValueError(f"{prefix}: sizes do not match {src} [{s},{s + n})")
        self.bwin = self.bqm = self.bt4 = None
        if q_src != "sf":
            self.bwin = np.load(prefix + ".win.npy", mmap_mode="r")
            self.bqm = np.load(prefix + ".qmask.npy", mmap_mode="r")
            if len(self.bwin) != hi - lo or len(self.bqm) != hi - lo:
                raise ValueError(f"{prefix}: win/qmask sizes do not match {src} [{s},{s + n})")
        if v_src != "sf" or ml_src == "bt4" or wdl_src == "bt4":
            self.bt4 = np.load(prefix + ".bt4.npy", mmap_mode="r")
            if len(self.bt4) != n:
                raise ValueError(f"{prefix}: bt4 has {len(self.bt4)} rows, expected {n}")
        for a in range(0, n + 1, 1 << 23):           # every position's move count, 8M at a time
            b = min(a + (1 << 23), n + 1)
            if not np.array_equal(np.asarray(o[a:b]), np.asarray(offsets[s + a:s + b]) - lo):
                raise ValueError(f"{prefix}: move lists differ from {src} near position {s + a}")
        # subset = N: train on a fixed uniform random N of these n positions only
        self.sub = None
        if subset:
            if not 0 < int(subset) <= n:
                raise ValueError(f"Bt4Loader: subset must be in (0, {n}], got {subset}")
            self.sub = np.sort(np.random.default_rng(20261016).choice(n, int(subset), replace=False))
        # first = F: epoch 0 takes positions [0, F) first, in the order a run on those F alone takes them, then the
        # rest (_order), so a run trained on [0, F) can be resumed into one pass with no position seen twice
        self.first = int(first)
        if self.first and (not 0 < self.first <= n or subset):
            raise ValueError(f"Bt4Loader: first must be in (0, {n}] and not combined with subset, got {first}")
        super().__init__(prefix, batch_size, device, arrs=(boards[s:s + n], o, moves[lo:hi], win[lo:hi]), **kw)

    def _order(self, epoch):
        """This rank's positions for an epoch, in order: permutation rng(epoch), each rank its stride; with first = F,
        epoch 0 is instead rng(0)'s permutation of [0, F) (what a run on those F alone takes in its epoch 0), then
        F + rng((0, F))'s permutation of the other n - F positions."""
        if not (self.first and epoch == 0 and self.first < self.n):
            return np.random.default_rng(epoch).permutation(self.n)[self.rank::self.world]
        head = np.random.default_rng(0).permutation(self.first)[self.rank::self.world]
        tail = np.random.default_rng((0, self.first)).permutation(self.n - self.first)[self.rank::self.world]
        return np.concatenate([head, tail + self.first])

    def _producer(self):
        while not self._stop:
            perm = self._order(self.epoch)
            for b in range(self.skip, min(self.per_epoch, len(perm) // self.B)):
                if self._stop:
                    return
                idx = np.sort(perm[b * self.B:(b + 1) * self.B])
                if self.sub is not None:
                    idx = np.sort(self.sub[idx])
                boards, row, mv, win = gather(self.arrs, idx)
                offsets = self.arrs[1]
                lo, hi = np.asarray(offsets[idx]), np.asarray(offsets[idx + 1])
                cnt = (hi - lo).astype(np.int64)
                flat = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
                item = [boards, row, mv, win, torch.from_numpy(self.pol[flat].astype(np.int32))]
                if self.bwin is not None:
                    item += [torch.from_numpy(self.bwin[flat].astype(np.int32)),
                             torch.from_numpy(self.bqm[flat].astype(np.uint8))]
                if self.bt4 is not None and self.v_src != "sf":
                    item.append(torch.from_numpy(np.ascontiguousarray(self.bt4["q"][idx]).astype(np.float32)))
                if self.ml_src == "bt4":
                    item.append(torch.from_numpy(np.ascontiguousarray(self.bt4["m"][idx]).astype(np.float32)))
                if self.wdl_src == "bt4":                    # last in, first out (__next__)
                    item.append(torch.from_numpy(np.ascontiguousarray(self.bt4["wdl"][idx]).astype(np.float32)))
                if torch.cuda.is_available():
                    item[4:] = [t.pin_memory() for t in item[4:]]
                self.q.put(tuple(item))
            self.skip = 0
            self.epoch += 1

    def __next__(self):
        item = self.q.get()
        d = self.device
        boards, row, mv, win, pol = (t.to(d, non_blocking=True) for t in item[:5])
        extra = [t.to(d, non_blocking=True) for t in item[5:]]
        b = targets.from_cb(*decode(boards, row, mv, win))
        B = boards.shape[0]
        idx = move_index(mv.long(), b["glob"][:, 14].bool()[row])
        pt = torch.zeros(B, NUM_MOVES, device=d)
        pt[row, idx] = pol.float() / 65535.0
        b["pol"] = pt / pt.sum(-1, keepdim=True).clamp_min(1e-6)
        b["ptgt"] = torch.ones(B, dtype=torch.bool, device=d)
        if self.q_src != "sf":
            bw, bq = extra[:2]
            qw = torch.zeros(B, NUM_MOVES, device=d)
            qm = torch.zeros(B, NUM_MOVES, dtype=torch.bool, device=d)
            qw[row, idx] = bw.float() / 65535.0
            qm[row, idx] = bq.bool()
            qm &= b["legal"]
            if self.q_src == "bt4":
                b["win"], b["qmask"] = qw.masked_fill(~qm, 0.0), qm
            else:
                b["win"] = torch.where(qm, self.mix * qw + (1.0 - self.mix) * b["win"], b["win"])
        if self.wdl_src == "bt4":
            w = extra.pop().clamp_min(0.0)
            b["wdlmask"] = w.sum(-1) > 0.5
            b["wdlt"] = w / w.sum(-1, keepdim=True).clamp_min(1e-6)
        if self.ml_src == "bt4":
            ml = extra.pop()
            b["mlt"], b["mlmask"] = ml.clamp_min(0.0), torch.isfinite(ml)
        if self.v_src != "sf":
            vb = ((1.0 + extra[-1]) / 2.0).clamp(0.0, 1.0)
            b["vt"] = vb if self.v_src == "bt4" else self.mix * vb + (1.0 - self.mix) * b["vt"]
        return b


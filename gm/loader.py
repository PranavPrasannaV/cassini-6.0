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


def decode_hist(hist_boards, black):
    """V11: past board keys hist_boards (B, K, 35) uint8 (real orientation, zero-padded before game start)
    and current side-to-move black (B,) bool -> (hist_pieces (B, K, 64) long in current STM frame,
    hist_mask (B, K) bool)."""
    B, K, _ = hist_boards.shape
    dev = hist_boards.device
    mask = (hist_boards[:, :, :32] != 0).any(dim=-1)                # (B, K) bool; a real board always has 2 kings
    b = hist_boards[:, :, :32].long()
    nib = torch.stack([b & 15, b >> 4], dim=-1).reshape(B, K, 64)   # a1..h8 real orientation
    sq = torch.arange(64, device=dev)
    src = torch.where(black[:, None, None], sq ^ 56, sq).expand(B, K, 64)
    hp = torch.gather(nib, 2, src)
    sw = torch.where(hp == 0, hp, torch.where(hp <= 6, hp + 6, hp - 6))
    hp = torch.where(black[:, None, None], sw, hp)
    hp = hp.masked_fill(~mask.unsqueeze(-1), 0)
    return hp, mask


def _gather_hist_rep(boards_arr, idx, hist_k, game_arr, ply_arr):
    """CPU helper: gather past hist_k-1 boards (B, hist_k-1, 35) uint8 and exact repetition count (B,) uint8
    (prior occurrences within halfmove plies of the same game, clamped to 2)."""
    B = len(idx)
    K = hist_k - 1
    hb = np.zeros((B, K, 35), dtype=np.uint8)
    rep = np.zeros(B, dtype=np.uint8)
    if game_arr is None:
        return torch.from_numpy(hb), torch.from_numpy(rep)
    g0 = np.asarray(game_arr[idx])
    p0 = np.asarray(ply_arr[idx]) if ply_arr is not None else None
    valid = np.ones(B, dtype=bool)
    for t in range(1, hist_k):
        j = np.maximum(idx - t, 0)
        ok = valid & (idx >= t) & (np.asarray(game_arr[j]) == g0)
        if p0 is not None:
            ok &= (p0 >= t) & (np.asarray(ply_arr[j]) == (p0 - t))
        if ok.any():
            hb[ok, t - 1] = boards_arr[j[ok]]
        valid = ok
    # Repetition count: only positions with halfmove >= 4 can repeat a prior position in the same game
    cur = np.asarray(boards_arr[idx])
    hm = cur[:, 34]
    cand = np.nonzero(hm >= 4)[0]
    for r in cand:
        i = int(idx[r])
        h = min(int(hm[r]), i)
        if h < 4:
            continue
        gi = int(g0[r])
        key = cur[r, :34]
        cnt = 0
        # Same side to move occurs every 2 plies backwards
        for d in range(2, h + 1, 2):
            j = i - d
            if int(game_arr[j]) != gi:
                break
            if np.array_equal(boards_arr[j, :34], key):
                cnt += 1
                if cnt >= 2:
                    break
        rep[r] = cnt
    return torch.from_numpy(hb), torch.from_numpy(rep)


def _decode_lc0_item(item, device, w_root, qmin, policy_only, wdl, err, hist_k, best_q=False, val_q_only=False, pol_temp=1.0):
    boards, row, mv, pol, codes, f = item
    d = device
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
    pt_sum = pt.sum(-1)
    pt = pt / pt_sum.unsqueeze(-1).clamp_min(1e-6)
    if pol_temp != 1.0:
        pt = torch.where(legal & (pt_sum.unsqueeze(-1) > 1e-6), pt.clamp_min(1e-12).pow(1.0 / pol_temp), torch.zeros_like(pt))
        pt = pt / pt.sum(-1, keepdim=True).clamp_min(1e-6)
    r = torch.arange(B, device=d)
    win = torch.zeros(B, NUM_MOVES, device=d)
    qmask = torch.zeros_like(legal)
    bi = move_index(codes[:, 0].long(), black); pi = move_index(codes[:, 1].long(), black)
    if "qall" in f:                             # t1_pack: every searched move's Q
        win[row, idx] = f["qall"] / 65535.0
        qmask[row, idx] = f["qmask_all"] > 0
        if qmin > 0:
            qmask[row, idx] &= pol.float() >= qmin * 65535.0 - 0.5
    else:
        # played first, best second: when they coincide the best move's value wins
        win[r, pi] = (1 + f["played_q"]) / 2; qmask[r, pi] = True
        win[r, bi] = (1 + f["best_q"]) / 2; qmask[r, bi] = True
    qmask &= legal
    rq_k = "best_q" if best_q else "root_q"
    rd_k = "best_d" if best_q else "root_d"
    vt = w_root * (1 + f[rq_k]) / 2 + (1 - w_root) * (1 + f["result_q"]) / 2
    t = torch.ones(B, dtype=torch.bool, device=d)
    pmask_ok = pt_sum > 1e-6
    vmask_ok = torch.isfinite(vt)
    ml_raw = f["plies_left"]
    mlmask_ok = torch.isfinite(ml_raw) & (ml_raw >= 0)
    out = {"pieces": pieces, "glob": glob, "ep_sq": ep_sq, "legal": legal, "win": win,
           "qmask": qmask, "pol": pt, "ptgt": pmask_ok, "pmask": pmask_ok,
           "vt": vt.nan_to_num(0.5).clamp(0, 1), "vmask": vmask_ok,
           "mlt": ml_raw.nan_to_num(0.0).clamp_min(0), "mlmask": mlmask_ok}
    if wdl and rd_k in f:
        qm = w_root * f[rq_k] + (1 - w_root) * f["result_q"]
        dm = w_root * f[rd_k] + (1 - w_root) * f["result_d"]
        ok = torch.isfinite(qm) & torch.isfinite(dm)
        qm_c, dm_c = qm.nan_to_num(0.0), dm.nan_to_num(0.0).clamp(0.0, 1.0)
        w3 = torch.stack([(1.0 + qm_c - dm_c) * 0.5, dm_c, (1.0 - qm_c - dm_c) * 0.5], dim=-1).clamp(0.0, 1.0)
        out["wdlt"] = w3 / w3.sum(-1, keepdim=True).clamp_min(1e-6)
        out["wdlmask"] = ok & (w3.sum(-1) > 0.5)
    if err:
        rq = f["result_q"]
        out["errmask"] = torch.isfinite(rq)
        out["res_ev"] = ((1.0 + rq.nan_to_num(0.0)) * 0.5).clamp(0.0, 1.0)
    if hist_k > 1 and "hist_boards" in f:
        hp, hm = decode_hist(f["hist_boards"], black)
        out["hist"] = hp
        out["hist_mask"] = hm
        out["rep"] = f["rep"].long().clamp(0, 2)
    if "q_st" in f:                                   # aux7
        qs = f["q_st"]
        out["qstmask"] = torch.isfinite(qs)
        out["qst"] = ((1 + qs.nan_to_num(0.0)) / 2).clamp(0, 1)
        if "d_st" in f:
            ds = f["d_st"]
            out["dstmask"] = torch.isfinite(ds)
            out["dst"] = ds.nan_to_num(0.0).clamp(0.0, 1.0)
        oc = f["opp_code"]
        pr = oc >> 12
        # 0xFFFF = no reply (game end / next record skipped); the opponent's under-promotions land on canonical
        # rank 1, where PairHead has no under-promotion slots: no target
        ok = (oc != 0xFFFF) & ~((pr >= 1) & (pr <= 3))
        out["oppt"] = torch.where(ok, move_index(oc, black), torch.zeros_like(oc))
        out["oppmask"] = ok
    if "rk_good" in f:                                # B4: the pair, and no value / moves-left target
        out["rkg"] = move_index(f["rk_good"], black)
        out["rkb"] = move_index(f["rk_bad"], black)
        out["rkm"] = legal[r, out["rkg"]] & legal[r, out["rkb"]]
        out["vmask"] = torch.zeros_like(t)
        out["mlmask"] = torch.zeros_like(t)
    if policy_only:
        out["vmask"] = torch.zeros_like(t)
        out["mlmask"] = torch.zeros_like(t)
        out["qmask"] = torch.zeros_like(out["qmask"])
        if "wdlmask" in out:
            out["wdlmask"] = torch.zeros_like(t)
        if "errmask" in out:
            out["errmask"] = torch.zeros_like(t)
    if val_q_only:
        out["ptgt"] = torch.zeros_like(t)
        out["pmask"] = torch.zeros_like(t)
        out["mlmask"] = torch.zeros_like(t)
        if "errmask" in out:
            out["errmask"] = torch.zeros_like(t)
        if "rep" in out:
            no_rep = (out["rep"] == 0)
            out["vmask"] = out["vmask"] & no_rep
            out["qmask"] = out["qmask"] & no_rep.unsqueeze(1)
            if "wdlmask" in out:
                out["wdlmask"] = out["wdlmask"] & no_rep
    return out


class Lc0Loader(GroupedLoader):
    """Batches of an Lc0 pack (data/lc0_v6.py convert): same sampling and resume cursor as
    GroupedLoader, plus each move's visit probability and the per-position Lc0 values.
    next() -> a targets.py batch dict:
      policy target  the MCTS visit distribution
      Q targets      only the best and the played move: expected score (1 + q) / 2 of
                     best_q / played_q (Lc0 stores no value for the other moves)
      value          w_root * (1 + root_q)/2 + (1 - w_root) * (1 + result_q)/2
      moves left     plies_left (a moves-left head is trained on these rows only)"""

    def __init__(self, prefix, batch_size, device, w_root=0.75, qmin=0.0, aux7=False, policy_only=False,
                 wdl=False, err=False, hist_k=0, best_q=False, val_q_only=False, pol_temp=1.0, **kw):
        self.pol = np.load(prefix + ".pol.npy", mmap_mode="r")
        # policy_only (2026-11-15, B1 follow-up; off by default): the rows train the policy only (no value, Q or
        # moves-left target), so a pack whose value labels drift the value head (v10a) can still teach its policy
        self.policy_only = bool(policy_only)
        self.lc0 = np.load(prefix + ".lc0.npy", mmap_mode="r")
        self.w_root = w_root
        self.wdl = bool(wdl)
        self.err = bool(err)
        self.hist_k = int(hist_k)
        self.best_q = bool(best_q)
        self.val_q_only = bool(val_q_only)
        self.pol_temp = float(pol_temp)
        # aux7 (opt-in): a V7 pack's lc7 rows (data/lc0_v6.py) -> the batch keys qst / qstmask (Lc0's short-term
        # value q_st as expected score) and oppt / oppmask (the opponent's reply to the played move).
        # Tolerates a V6 pack (no .lc7.npy) when mixed in MultiLc0Loader.
        lc7_path = prefix + ".lc7.npy"
        self.lc7 = np.load(lc7_path, mmap_mode="r") if (aux7 and os.path.exists(lc7_path)) else None
        # V11 history: game & ply indices for reconstructing past hist_k-1 boards and repetition count
        self.game_arr = self.ply_arr = None
        if self.hist_k > 1:
            if os.path.exists(lc7_path):
                l7m = self.lc7 if self.lc7 is not None else np.load(lc7_path, mmap_mode="r")
                self.game_arr = l7m["game"]
                self.ply_arr = l7m["ply"]
            elif os.path.exists(prefix + ".game.npy"):
                self.game_arr = np.load(prefix + ".game.npy", mmap_mode="r")
        # qmin (0 = off): on t1_pack packs, a per-move Q target only for moves that hold at least
        # this share of the root visits (0.0375 ~ 30 of BT4's 800 nodes); a single-visit Q is noise
        self.qmin = float(qmin)
        # packs from data/t1_pack.py: per-move Q of every searched move (qall, expected score * 65535)
        # where qmask is set. Without them, Q targets cover the best and played moves only
        self.qall = self.qmask_all = None
        if os.path.exists(prefix + ".qmask.npy"):
            self.qall = np.load(prefix + ".qall.npy", mmap_mode="r")
            self.qmask_all = np.load(prefix + ".qmask.npy", mmap_mode="r")
        # V10 B4 (2026-11-11): a data/b4_pack.py pack carries OUT.rank.npy (one SF-preferred / v6-preferred move pair per
        # position) -> batch keys rkg / rkb / rkm for train.py's margin loss; such rows keep their policy and per-move Q
        # anchors but have no value or moves-left target
        self.rkpairs = np.load(prefix + ".rank.npy", mmap_mode="r") if os.path.exists(prefix + ".rank.npy") else None
        # V13 p4: history-only book rows have visits == 0; sample only playable rows while preserving full history indexing!
        self.sub = None
        if os.path.exists(lc7_path):
            l7_v = (self.lc7 if self.lc7 is not None else np.load(lc7_path, mmap_mode="r"))["visits"]
            if (l7_v == 0).any():
                self.sub = np.nonzero(l7_v > 0)[0]
        super().__init__(prefix, batch_size, device, **kw)
        if self.game_arr is not None:
            assert len(self.game_arr) == len(self.arrs[0]), f"Lc0Loader {prefix}: game_arr len {len(self.game_arr)} != boards len {len(self.arrs[0])}"

    def _gather_item(self, idx):
        boards, row, mv, _ = gather(self.arrs, idx)
        offsets = self.arrs[1]
        lo, hi = np.asarray(offsets[idx]), np.asarray(offsets[idx + 1])
        cnt = (hi - lo).astype(np.int64)
        flat = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
        pol = torch.from_numpy(self.pol[flat].astype(np.int32))
        lc = self.lc0[idx]
        lkeys = ("root_q", "best_q", "played_q", "result_q", "plies_left") + ((("best_d", "result_d") if self.best_q else ("root_d", "result_d")) if self.wdl else ())
        f = {k: torch.from_numpy(np.ascontiguousarray(lc[k]).astype(np.float32)) for k in lkeys}
        codes = torch.from_numpy(np.stack([lc["best_code"], lc["played_code"]], 1).astype(np.int32))
        if self.qall is not None:
            f["qall"] = torch.from_numpy(self.qall[flat].astype(np.float32))
            f["qmask_all"] = torch.from_numpy(self.qmask_all[flat].astype(np.float32))
        if self.lc7 is not None:                  # aux7
            l7 = self.lc7[idx]
            f["q_st"] = torch.from_numpy(np.ascontiguousarray(l7["q_st"]).astype(np.float32))
            f["d_st"] = torch.from_numpy(np.ascontiguousarray(l7["d_st"]).astype(np.float32))
            f["opp_code"] = torch.from_numpy(np.ascontiguousarray(l7["opp_code"]).astype(np.int64))
        if self.hist_k > 1:
            hb, rep = _gather_hist_rep(self.arrs[0], idx, self.hist_k, self.game_arr, self.ply_arr)
            f["hist_boards"] = hb
            f["rep"] = rep
        if self.rkpairs is not None:              # B4 (not self.rank: the DDP rank)
            rk = self.rkpairs[idx]
            f["rk_good"] = torch.from_numpy(np.ascontiguousarray(rk["good_code"]).astype(np.int64))
            f["rk_bad"] = torch.from_numpy(np.ascontiguousarray(rk["bad_code"]).astype(np.int64))
        return (boards, row, mv, pol, codes, f)

    def _producer(self):
        while not self._stop:
            perm = np.random.default_rng(self.epoch).permutation(self.n)[self.rank::self.world]
            for b in range(self.skip, self.per_epoch):
                if self._stop:
                    return
                sel = perm[b * self.B:(b + 1) * self.B]
                idx = np.sort(self.sub[sel] if self.sub is not None else sel)
                out = self._gather_item(idx)
                if torch.cuda.is_available():
                    out = (*(t.pin_memory() for t in out[:5]), {k: v.pin_memory() for k, v in out[5].items()})
                self.q.put(out)
            self.skip = 0
            self.epoch += 1

    def __next__(self):
        return _decode_lc0_item(self.q.get(), self.device, self.w_root, self.qmin, self.policy_only,
                                self.wdl, self.err, self.hist_k, best_q=self.best_q, val_q_only=self.val_q_only,
                                pol_temp=self.pol_temp)


class MultiLc0Loader:
    """V11: proportional mixture of multiple Lc0 packs (comma-separated prefixes) into one batch of size batch_size."""

    def __init__(self, prefixes, batch_size, device, **kw):
        ps = [p.strip() for p in (prefixes.split(",") if isinstance(prefixes, str) else prefixes) if p.strip()]
        assert ps, "MultiLc0Loader: empty prefix list"
        sizes = [len(np.load(p + ".boards.npy", mmap_mode="r")) for p in ps]
        tot = sum(sizes)
        bs = [max(1, int(round(batch_size * s / tot))) for s in sizes]
        diff = batch_size - sum(bs)
        order = sorted(range(len(bs)), key=lambda i: -sizes[i])
        k = 0
        while diff != 0:
            i = order[k % len(order)]
            if diff > 0:
                bs[i] += 1; diff -= 1
            elif bs[i] > 1:
                bs[i] -= 1; diff += 1
            k += 1
        self.loaders = [Lc0Loader(p, b, device, **kw) for p, b in zip(ps, bs)]
        self.n = tot
        self.B = batch_size
        self.per_epoch = min(l.per_epoch for l in self.loaders)
        self.epoch = self.loaders[0].epoch
        self.skip = self.loaders[0].skip

    def __iter__(self):
        return self

    def __next__(self):
        parts = [next(l) for l in self.loaders]
        return parts[0] if len(parts) == 1 else targets.cat(parts)

    def close(self):
        for l in self.loaders:
            l.close()


def lc0_fixed_batches(prefix, batch_size, k, w_root=0.75, aux7=False, wdl=False, err=False, hist_k=0, best_q=False, rank=0, world=1):
    """V11: first k fixed validation batches from an Lc0 pack (CPU tuples), decoded on device via decode_lc0_val()."""
    arrs = load_packed(prefix)
    pol_arr = np.load(prefix + ".pol.npy", mmap_mode="r")
    lc0_arr = np.load(prefix + ".lc0.npy", mmap_mode="r")
    lc7_path = prefix + ".lc7.npy"
    lc7_arr = np.load(lc7_path, mmap_mode="r") if (aux7 and os.path.exists(lc7_path)) else None
    game_arr = ply_arr = None
    if hist_k > 1:
        if os.path.exists(lc7_path):
            l7m = lc7_arr if lc7_arr is not None else np.load(lc7_path, mmap_mode="r")
            game_arr, ply_arr = l7m["game"], l7m["ply"]
        elif os.path.exists(prefix + ".game.npy"):
            game_arr = np.load(prefix + ".game.npy", mmap_mode="r")
    perm = np.random.default_rng(0).permutation(len(arrs[0]))[rank::world]
    batches = []
    lkeys = ("root_q", "best_q", "played_q", "result_q", "plies_left") + ((("best_d", "result_d") if best_q else ("root_d", "result_d")) if wdl else ())
    for s in range(k):
        idx = np.sort(perm[s * batch_size:(s + 1) * batch_size])
        boards, row, mv, _ = gather(arrs, idx)
        offsets = arrs[1]
        lo, hi = np.asarray(offsets[idx]), np.asarray(offsets[idx + 1])
        cnt = (hi - lo).astype(np.int64)
        flat = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
        pol = torch.from_numpy(pol_arr[flat].astype(np.int32))
        lc = lc0_arr[idx]
        f = {kk: torch.from_numpy(np.ascontiguousarray(lc[kk]).astype(np.float32)) for kk in lkeys}
        codes = torch.from_numpy(np.stack([lc["best_code"], lc["played_code"]], 1).astype(np.int32))
        if lc7_arr is not None:
            l7 = lc7_arr[idx]
            f["q_st"] = torch.from_numpy(np.ascontiguousarray(l7["q_st"]).astype(np.float32))
            f["opp_code"] = torch.from_numpy(np.ascontiguousarray(l7["opp_code"]).astype(np.int64))
        if hist_k > 1:
            hb, rep = _gather_hist_rep(arrs[0], idx, hist_k, game_arr, ply_arr)
            f["hist_boards"] = hb
            f["rep"] = rep
        batches.append((boards, row, mv, pol, codes, f))
    return batches


def decode_lc0_val(item, device, w_root=0.75, wdl=False, err=False, hist_k=0, best_q=False):
    return _decode_lc0_item(item, device, w_root, 0.0, False, wdl, err, hist_k, best_q=best_q)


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
      wdl_src "none" (default) or "bt4" (V10 B3, 2026-11-07): BT4's win / draw / loss probabilities for the side to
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


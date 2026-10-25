
"""
Memory-mapped datasets for Cassini v3 supervised training.

ChessDataset returns a dict per position:
    input_ids     (L,)  long   - board encoding
    policy_moves  (K,)  long   - soft-policy move ids (-1 = pad)
    policy_probs  (K,)  float  - soft-policy probabilities
    best_move     ()    long   - top move id (action-value target index)
    wdl           (3,)  float  - side-to-move [W,D,L]
    value         ()    float  - wdl[0]-wdl[2] in [-1,1]
    strategy      (T,)  float  - multi-hot strategy themes
    phase         ()    long   - 0/1/2

Everything is mmap-backed so 10M+ positions never load into RAM at once.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from encoding import ACTION_SPACE


class ChessDataset(Dataset):
    def __init__(self, data_dir: str, augment: bool = False):
        self.data_dir = data_dir
        self.augment = augment  # reserved; symmetry aug lives in self-play

        self.inputs = np.load(os.path.join(data_dir, "inputs.npy"), mmap_mode="r")
        self.policy_moves = np.load(os.path.join(data_dir, "policy_moves.npy"), mmap_mode="r")
        self.policy_probs = np.load(os.path.join(data_dir, "policy_probs.npy"), mmap_mode="r")
        self.wdl = np.load(os.path.join(data_dir, "wdl.npy"), mmap_mode="r")
        self.best_moves = np.load(os.path.join(data_dir, "best_moves.npy"), mmap_mode="r")
        self.phases = np.load(os.path.join(data_dir, "phases.npy"), mmap_mode="r")
        strat_path = os.path.join(data_dir, "strategy_labels.npy")
        self.strategy = np.load(strat_path, mmap_mode="r") if os.path.exists(strat_path) else None

        meta_path = os.path.join(data_dir, "metadata.json")
        self.metadata = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        self.num_positions = int(self.metadata.get("num_positions", len(self.inputs)))
        self.action_space = int(self.metadata.get("action_space", ACTION_SPACE))
        print(f"ChessDataset: {self.num_positions:,} positions from {data_dir}")

    def __len__(self):
        return self.num_positions

    def __getitem__(self, idx):
        item = {
            "input_ids": torch.as_tensor(np.asarray(self.inputs[idx]).copy(), dtype=torch.long),
            "policy_moves": torch.as_tensor(self.policy_moves[idx].astype(np.int64)),
            "policy_probs": torch.as_tensor(self.policy_probs[idx].copy(), dtype=torch.float32),
            "best_move": torch.tensor(int(self.best_moves[idx]), dtype=torch.long),
            "wdl": torch.as_tensor(self.wdl[idx].copy(), dtype=torch.float32),
            "phase": torch.tensor(int(self.phases[idx]), dtype=torch.long),
        }
        item["value"] = (item["wdl"][0] - item["wdl"][2]).clamp(-1, 1)
        if self.strategy is not None:
            item["strategy"] = torch.as_tensor(self.strategy[idx].copy(), dtype=torch.float32)
        return item


def build_dense_policy(policy_moves, policy_probs, action_space):
    """(B,K) ids + (B,K) probs -> dense (B, action_space) soft-policy target."""
    B = policy_moves.shape[0]
    dense = torch.zeros(B, action_space, device=policy_moves.device)
    valid = policy_moves >= 0
    safe_ids = policy_moves.clamp(min=0)
    dense.scatter_add_(1, safe_ids, policy_probs * valid.float())
    return dense


class PVLineDataset(Dataset):
    """Search-Mamba training: (board_encoding, move_sequence, quality) from PVs."""

    def __init__(self, data_dir: str, max_pv_length: int = 8):
        from encoding import encoder
        self.encoder = encoder
        self.max_pv_length = max_pv_length
        self.inputs = np.load(os.path.join(data_dir, "inputs.npy"), mmap_mode="r")
        self.centipawns = np.load(os.path.join(data_dir, "centipawns.npy"), mmap_mode="r")
        with open(os.path.join(data_dir, "pv_lines.json")) as f:
            self.pv_lines = json.load(f)
        self.valid = [i for i, pv in enumerate(self.pv_lines) if len(pv) >= 2]
        print(f"PVLineDataset: {len(self.valid):,} valid PV lines")

    def __len__(self):
        return len(self.valid)

    def __getitem__(self, idx):
        i = self.valid[idx]
        board_enc = torch.as_tensor(self.inputs[i], dtype=torch.long)
        pv = self.pv_lines[i][: self.max_pv_length]
        ids = []
        for uci in pv:
            mid = self.encoder.encode_move(uci)
            ids.append(mid if mid is not None else 0)
        while len(ids) < self.max_pv_length:
            ids.append(0)
        move_seq = torch.tensor(ids, dtype=torch.long)
        cp = float(self.centipawns[i])
        quality = torch.tensor(1.0 / (1.0 + np.exp(-cp / 200)), dtype=torch.float32)
        return board_enc, move_seq, quality


class DynamicsDataset(Dataset):
    """Trains the Search Mamba as a value-equivalent recurrent dynamics model.

    Per sample (a Stockfish PV line m1..mK from FEN B0):
        board_enc   (SEQ_LEN,)        encoding of B0 (primed once)
        move_tokens (T,)              [tok(m1)..tok(mK)] (0 = PAD)
        value_tgt   (T,)              (-1)^(i+1) * value(B0); the trainer's default
                                      'eval' mode ignores these and labels with the
                                      frozen Eval
        next_move   (T,)              continuation target m_{i+2} at step i
        inter_enc   (T, SEQ_LEN)      encodings of B1..BK (consistency + value labels)
        vmask       (T,)              1 where a real move exists
        cmask       (T,)              1 where a continuation target exists
        term_val    (T,)              exact terminal value where the line ended the game
        term_mask   (T,)              1 at a terminal step (use term_val, not the Eval)

    Off-PV deviation: with probability `deviate_p` the PV tail from a random ply on
    is replaced with random legal moves. The on-PV target (-1)^i * v0 alone never
    teaches the value head to track value changes off the PV, which is where MARS
    rollouts go. Continuation targets are masked from the deviation point on, so
    random moves never train the policy head.

    Intermediate boards are encoded from stackless copies: training roots carry no
    move-history tokens, and history tokens perturb the Eval.
    """

    def __init__(self, data_dir: str, max_pv: int = 8, seq_len: int = 160,
                 deviate_p: float = 0.5, dev_vweight: float = 4.0,
                 refute_p: float = 0.0, policy_from_data: bool = True,
                 full_line_vweight: bool = False):
        import chess
        from encoding import encoder
        self.chess = chess
        self.encoder = encoder
        self.max_pv = max_pv
        self.seq_len = seq_len
        self.deviate_p = deviate_p
        # refute_p: when the random deviation move hangs a piece (static-exchange
        # gain >= 3), with this probability the next move is the winning capture
        # instead of a second random move, and that transition gets a policy
        # target. Teaches refutations and adds uncompensated material deficits,
        # which clean PV data lacks. 0 = off.
        self.refute_p = float(refute_p)
        # policy_from_data=False zeroes all policy targets. Self-play lines are
        # MARS's own moves, so training the policy on them would reinforce its
        # mistakes; the frozen teacher relabels the value at every node instead.
        self.policy_from_data = bool(policy_from_data)
        # full_line_vweight: every real step carries dev_vweight. Self-play lines
        # are on-policy end to end, with no on-PV/off-PV split.
        self.full_line_vweight = bool(full_line_vweight)
        # Value-loss weight for post-deviation steps. On-PV steps conserve value,
        # so most of their supervision is satisfied by echoing the root; the
        # value-dynamics signal is almost all in the post-deviation steps.
        self.dev_vweight = dev_vweight
        self.cps = np.load(os.path.join(data_dir, "centipawns.npy"), mmap_mode="r")
        with open(os.path.join(data_dir, "pv_lines.json")) as f:
            self.pv_lines = json.load(f)
        with open(os.path.join(data_dir, "start_fens.json")) as f:
            self.fens = json.load(f)
        self.valid = [i for i, pv in enumerate(self.pv_lines)
                      if len(pv) >= 2 and i < len(self.fens)]
        # Optional per-line arrays (self-play dirs only). z_white: game outcome;
        # pol_moves/pol_probs: the search's visit distribution per step;
        # qvalue/qmask: quiescence-resolved value labels. Indexed by raw line id
        # and step-aligned to the window, so they require deviate_p == 0.
        def _opt(name):
            p = os.path.join(data_dir, name)
            return np.load(p, mmap_mode="r") if os.path.exists(p) else None
        self.z_white = _opt("z_white.npy")
        self.pol_moves = _opt("pol_moves.npy")
        self.pol_probs = _opt("pol_probs.npy")
        self.qvalue = _opt("qvalue.npy")
        self.qmask = _opt("qmask.npy")
        self.pol_k = int(self.pol_moves.shape[2]) if self.pol_moves is not None else 8
        omega = [n for n, a in (("z", self.z_white), ("pol", self.pol_moves),
                                ("q", self.qvalue)) if a is not None]
        if omega and deviate_p > 0:
            raise ValueError("Omega arrays require deviate_p=0 (step alignment)")
        print(f"DynamicsDataset: {len(self.valid):,} PV lines "
              f"(deviate_p={deviate_p}"
              + (f", omega={'+'.join(omega)}" if omega else "") + ")")

    def __len__(self):
        return len(self.valid)

    @staticmethod
    def _cp_to_value(cp):
        import math
        p = 1.0 / (1.0 + math.exp(-cp / 350.0))
        return max(-1.0, min(1.0, 2.0 * p - 1.0))

    def _enc(self, board):
        # stackless, to match the history-free training roots and inference
        b = board.copy(stack=False) if board.move_stack else board
        return self.encoder.encode_board_padded(b, self.seq_len)

    _SEE_VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 99}   # P N B R Q K

    def _refutation(self, board):
        """Winning capture of the piece the last move just placed, or None.

        Same static-exchange rule as fidelity_study.find_blunder_cases: gain =
        victim - (cheapest attacker if defended else 0), and gain >= 3. Returns the
        capture by the cheapest attacker, ties broken by uci."""
        if not board.move_stack:
            return None
        sq = board.peek().to_square
        p = board.piece_at(sq)
        if p is None or p.piece_type == self.chess.KING:
            return None
        caps = [r for r in board.legal_moves
                if r.to_square == sq and board.is_capture(r)]
        if not caps:
            return None
        v = self._SEE_VAL[p.piece_type]
        defended = bool(board.attackers(not board.turn, sq))
        cheapest = min(self._SEE_VAL[board.piece_at(r.from_square).piece_type]
                       for r in caps)
        if v - (cheapest if defended else 0) < 3:
            return None
        return min(caps, key=lambda r: (
            self._SEE_VAL[board.piece_at(r.from_square).piece_type], r.uci()))

    def __getitem__(self, k):
        import random as _random
        idx = self.valid[k]
        board = self.chess.Board(self.fens[idx])
        pv = self.pv_lines[idx][: self.max_pv]
        v0 = self._cp_to_value(float(self.cps[idx]))
        T = self.max_pv

        move_tokens = np.zeros(T, dtype=np.int64)
        value_tgt = np.zeros(T, dtype=np.float32)
        next_move = np.zeros(T, dtype=np.int64)
        inter_enc = np.zeros((T, self.seq_len), dtype=np.int64)
        vmask = np.zeros(T, dtype=np.float32)
        cmask = np.zeros(T, dtype=np.float32)
        term_val = np.zeros(T, dtype=np.float32)
        term_mask = np.zeros(T, dtype=np.float32)
        vweight = np.ones(T, dtype=np.float32)   # post-deviation steps upweighted
        # Raw material balance in pawns, side-to-move frame, at each node. The
        # trainer subtracts tanh(mat/S) from the value target so the head learns
        # only the positional residual.
        mat_pawns = np.zeros(T, dtype=np.float32)
        # zeros for base data
        z_step = np.zeros(T, dtype=np.float32)
        z_w = float(self.z_white[idx]) if self.z_white is not None else 0.0
        has_z = 1.0 if self.z_white is not None else 0.0

        board_enc = self._enc(board)

        # Resolve the legal PV prefix (moves as objects, without mutating `board`).
        pv_moves = []
        probe = board.copy()
        for uci in pv:
            try:
                mv = self.chess.Move.from_uci(uci)
                if mv not in probe.legal_moves:
                    break
            except Exception:
                break
            pv_moves.append(mv)
            probe.push(mv)
        n_pv = len(pv_moves)

        # DataLoader workers do not reseed python's `random`, so every worker would
        # draw the same stream; torch.initial_seed() differs per worker and epoch.
        rng = _random.Random(torch.initial_seed() + k)
        dev = None  # index of the first random (off-PV) move
        if self.deviate_p > 0 and n_pv >= 2 and rng.random() < self.deviate_p:
            dev = rng.randint(1, n_pv - 1)

        applied = []
        refuted = False
        for i in range(T):
            if dev is not None and i >= dev:
                # Stop 2 plies after the deviation: the useful signal is the
                # immediate consequence of the off-PV move. Deeper random-vs-random
                # tails are noise that teaches the value head to hedge.
                if i >= dev + 2:
                    break
                mv = None
                # If the deviation hung a piece, play the winning capture. Its
                # policy target is set after the loop.
                if (i == dev + 1 and self.refute_p > 0
                        and rng.random() < self.refute_p):
                    mv = self._refutation(board)
                    refuted = mv is not None
                if mv is None:
                    legal = list(board.legal_moves)
                    if not legal:
                        break
                    mv = rng.choice(legal)
            elif i < n_pv:
                mv = pv_moves[i]
            else:
                break
            mid = self.encoder.encode_move(mv)
            board.push(mv)
            applied.append(mv)
            move_tokens[i] = mid if mid is not None else 0
            value_tgt[i] = ((-1.0) ** (i + 1)) * v0
            inter_enc[i] = self._enc(board)
            vmask[i] = 1.0
            # Material balance (pawns) for the side to move after the push, with
            # the same weights as mars_search._MAT_VAL so train and inference agree.
            stm = board.turn
            mat_pawns[i] = float(sum(
                v * (len(board.pieces(pt, stm)) - len(board.pieces(pt, not stm)))
                for pt, v in ((1, 1), (2, 3), (3, 3), (4, 5), (5, 9))))
            # game outcome in this node's side-to-move frame
            z_step[i] = z_w if stm == self.chess.WHITE else -z_w
            if dev is not None and i >= dev:
                vweight[i] = self.dev_vweight
            o = board.outcome(claim_draw=True)
            if o is not None:               # exact terminal value beats any net label
                term_mask[i] = 1.0
                term_val[i] = (0.0 if o.winner is None
                               else (1.0 if o.winner == board.turn else -1.0))
                break
        real = len(applied)

        # Continuation targets only while the next move is still on the PV.
        pv_valid = dev if dev is not None else n_pv
        for i in range(real - 1):
            if i + 1 < pv_valid:
                nm = self.encoder.encode_move(applied[i + 1])
                next_move[i] = nm if nm is not None else 0
                cmask[i] = 1.0 if nm is not None else 0.0
        # The forced refutation is a correct policy target from the post-hang
        # state. The random deviation move itself (next_move[dev-1]) stays masked.
        if refuted and real >= dev + 2:
            nm = self.encoder.encode_move(applied[dev + 1])
            if nm is not None:
                next_move[dev] = nm
                cmask[dev] = 1.0
        # Root target: the primed state must predict the first PV move. MARS
        # picks a move from every anchor's primed state, so this cannot be left
        # untrained.
        root_move, root_cmask = 0, 0.0
        if applied:                              # applied[0] is always PV (dev >= 1)
            rm = self.encoder.encode_move(applied[0])
            if rm is not None:
                root_move, root_cmask = int(rm), 1.0

        # Self-play lines supervise value only: zero every policy target, per-step
        # and root. Kept after the root block so nothing re-enables it.
        if not self.policy_from_data:
            cmask[:] = 0.0
            next_move[:] = 0
            root_move, root_cmask = 0, 0.0
        if self.full_line_vweight:
            vweight[vmask > 0] = self.dev_vweight

        # Search-policy targets and quiescence labels, step-aligned. Zeros/-1 for
        # base data so a ConcatDataset mix collates uniformly.
        K = self.pol_k
        pol_m = np.full((T, K), -1, dtype=np.int64)
        pol_p = np.zeros((T, K), dtype=np.float32)
        q_val = np.zeros(T, dtype=np.float32)
        q_msk = np.zeros(T, dtype=np.float32)
        if self.pol_moves is not None:
            pol_m[:real] = self.pol_moves[idx][:real].astype(np.int64)
            pol_p[:real] = self.pol_probs[idx][:real]
        if self.qvalue is not None:
            q_val[:real] = self.qvalue[idx][:real]
            q_msk[:real] = self.qmask[idx][:real].astype(np.float32)
            q_msk[vmask == 0] = 0.0

        return {
            "board_enc": torch.from_numpy(board_enc),
            "move_tokens": torch.from_numpy(move_tokens),
            "value_tgt": torch.from_numpy(value_tgt),
            "next_move": torch.from_numpy(next_move),
            "inter_enc": torch.from_numpy(inter_enc),
            "vmask": torch.from_numpy(vmask),
            "cmask": torch.from_numpy(cmask),
            "term_val": torch.from_numpy(term_val),
            "term_mask": torch.from_numpy(term_mask),
            "vweight": torch.from_numpy(vweight),
            "mat_pawns": torch.from_numpy(mat_pawns),
            "z_step": torch.from_numpy(z_step),
            "has_z": torch.tensor(has_z, dtype=torch.float32),
            "pol_moves": torch.from_numpy(pol_m),
            "pol_probs": torch.from_numpy(pol_p),
            "q_val": torch.from_numpy(q_val),
            "q_mask": torch.from_numpy(q_msk),
            "root_move": torch.tensor(root_move, dtype=torch.long),
            "root_cmask": torch.tensor(root_cmask, dtype=torch.float32),
            # First off-PV step, or -1 for a pure-PV line. The n-step value
            # bootstrap uses it so an on-PV node never inherits a downstream random
            # blunder. Batches without it fall back to the first step with
            # vweight > 1.
            "dev_idx": torch.tensor(dev if dev is not None else -1, dtype=torch.long),
        }


class ResumableShuffleSampler(torch.utils.data.Sampler):
    """Deterministic per-epoch shuffle with a resume cursor.

    The order is a function of (base_seed + epoch) and iteration starts at
    `start_sample`, so a process restarted from a checkpoint continues the same
    permutation and every position is seen once per epoch per rank. A plain
    shuffle=True loader would draw a new order on each restart.

    Also shards for DDP (equal rank slices of the permutation) in place of
    DistributedSampler: call set_state() instead of set_epoch().
    """

    def __init__(self, n, base_seed=4321, world=1, rank=0):
        self.n, self.base_seed = n, base_seed
        self.world, self.rank = max(1, world), rank
        self.epoch = 0
        self.start_sample = 0     # samples already consumed this epoch (per rank)

    def set_state(self, epoch, start_sample):
        self.epoch = int(epoch)
        self.start_sample = int(start_sample)

    def _shard_len(self):
        return self.n // self.world

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.base_seed + self.epoch)
        perm = torch.randperm(self.n, generator=g)
        if self.world > 1:
            per = self._shard_len()
            perm = perm[self.rank * per:(self.rank + 1) * per]
        return iter(perm[self.start_sample:].tolist())

    def __len__(self):
        return max(0, self._shard_len() - self.start_sample)


def create_dataloaders(data_dir: str, batch_size: int = 64, num_workers: int = 4,
                       val_split: float = 0.02, augment: bool = False,
                       distributed: bool = False, resumable: bool = True,
                       shuffle_seed: int = 4321):
    full = ChessDataset(data_dir, augment=augment)
    total = len(full)
    val_size = max(1, int(total * val_split))
    train_size = total - val_size
    # Seeded split: otherwise each resume reshuffles which positions are
    # validation and leaks them into training. Also identical across DDP ranks.
    train_set, val_set = torch.utils.data.random_split(
        full, [train_size, val_size],
        generator=torch.Generator().manual_seed(1234))

    pin = torch.cuda.is_available()
    if resumable:
        # world/rank from the torchrun env (1/0 when single-process); covers DDP too
        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        sampler = ResumableShuffleSampler(len(train_set), base_seed=shuffle_seed,
                                          world=world, rank=rank)
        train_loader = DataLoader(
            train_set, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=pin, drop_last=True,
            persistent_workers=num_workers > 0)
    elif distributed:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(train_set, shuffle=True, drop_last=True)
        train_loader = DataLoader(
            train_set, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=pin, drop_last=True,
            persistent_workers=num_workers > 0)
    else:
        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=pin, drop_last=True, persistent_workers=num_workers > 0)
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=pin, persistent_workers=num_workers > 0)
    print(f"Train: {train_size:,} | Val: {val_size:,} | "
          f"batches {len(train_loader):,}/{len(val_loader):,}"
          + (f" | DDP shard" if distributed else ""))
    return train_loader, val_loader

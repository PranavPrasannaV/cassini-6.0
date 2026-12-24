"""Checks lc0_v6.py against real Lc0 V6 chunks, independently through python-chess.

usage: python test_lc0_v6.py [SAMPLE_DIR]   (default: $LC0_SAMPLE, else the scratch sample)

  1. every record decodes; input_format distribution
  2. reconstructed positions are legal (python-chess status), except skipped Chess960 ones
  3. legal-mapping: the policy slots >= 0, mapped to our move codes, are exactly
     python-chess's legal moves of the reconstructed board (per-position and per-move rates)
  4. board keys: decode()'s vectorised key == board_key(record_to_board(r).fen()), which
     cross-checks en passant (legal-move set vs history planes), castling and rule50
  5. game chain: position i + played move == position i+1 (key equality), first record of a
     standard game == the start position, plies_left decreasing by one
  6. convert() a pack, reload with loader.load_packed/gather/decode and check every legal
     move lands on python-chess's canonical index; pol sums; win all zero
  7. convert throughput, positions/s on one core
"""
import glob
import os
import sys
import tempfile
import time
from collections import Counter

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))           # gm/ for loader, model
import lc0_v6  # noqa: E402
from chessbench_map import board_key  # noqa: E402

DEFAULT = os.environ.get("LC0_SAMPLE_DIR", "lc0sample")


def canon_index(mv, black):
    fr, to = (mv.from_square ^ 56, mv.to_square ^ 56) if black else (mv.from_square, mv.to_square)
    if mv.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        ff, tf = fr & 7, to & 7
        return 4096 + ((ff * 3 + (tf - ff + 1)) * 3 +
                       {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}[mv.promotion])
    return fr * 64 + to


def main(sample):
    chunks = sorted(glob.glob(os.path.join(sample, "*.gz")))
    assert chunks, f"no chunks in {sample}"
    fmt = Counter()
    n = n_frc = n_invalid_other = n_illegal_pos = 0
    pos_checked = pos_mismatch = 0
    mv_entries = mv_entries_illegal = mv_missing = 0
    key_checked = key_mismatch = 0
    ep_positions = 0
    chain_pairs = chain_ok = 0
    plies_pairs = plies_ok = 0
    starts = starts_ok = 0
    castle_moves = knight_promos = under_promos = 0
    played_ok = played_n = best_ok = best_n = 0
    plies_left = []
    examples = []
    for path in chunks:
        recs = lc0_v6.read_chunk(path)
        fmt.update(recs["input_format"].tolist())
        d = lc0_v6.decode(recs)
        n += len(recs)
        n_frc += int(d["frc"].sum())
        n_invalid_other += int((~d["valid"] & ~d["frc"]).sum())
        plies_left.append(recs["plies_left"])
        played = lc0_v6.slot_to_code(recs, recs["played_idx"], d["canon"])
        best = lc0_v6.slot_to_code(recs, recs["best_idx"], d["canon"])
        boards = [lc0_v6.record_to_board(recs[i]) for i in range(len(recs))]
        for i, b in enumerate(boards):
            if not d["valid"][i]:
                continue
            if b.status() != chess.STATUS_VALID:
                n_illegal_pos += 1
                continue
            m = d["rec"] == i
            ours = {lc0_v6.code_to_uci(c) for c in d["code"][m]}
            legal = {mv.uci() for mv in b.legal_moves}
            pos_checked += 1
            mv_entries += len(ours)
            mv_entries_illegal += len(ours - legal)
            mv_missing += len(legal - ours)
            if ours != legal:
                pos_mismatch += 1
                if len(examples) < 5:
                    examples.append((b.fen(), sorted(ours - legal), sorted(legal - ours)))
            for mv in b.legal_moves:
                castle_moves += b.is_castling(mv)
                knight_promos += mv.promotion == chess.KNIGHT
                under_promos += mv.promotion in (chess.BISHOP, chess.ROOK)
            ep_positions += b.has_legal_en_passant()
            key_checked += 1
            key_mismatch += board_key(b.fen()) != bytes(d["keys"][i])
            played_n += 1; played_ok += lc0_v6.code_to_uci(played[i]) in legal
            best_n += 1; best_ok += lc0_v6.code_to_uci(best[i]) in legal
        # game chain
        if d["valid"][0] and not d["frc"][0]:
            starts += 1
            starts_ok += boards[0].board_fen() == chess.STARTING_BOARD_FEN
        for i in range(len(recs) - 1):
            plies_pairs += 1
            plies_ok += abs(recs["plies_left"][i] - recs["plies_left"][i + 1] - 1) < 1e-3
            if not (d["valid"][i] and d["valid"][i + 1]):
                continue
            b = boards[i].copy(stack=False)
            mv = chess.Move.from_uci(lc0_v6.code_to_uci(played[i]))
            chain_pairs += 1
            if mv in b.legal_moves:
                b.push(mv)
                chain_ok += board_key(b.fen()) == bytes(d["keys"][i + 1])

    valid_total = pos_checked
    print(f"chunks {len(chunks)}  records {n}  input_format {dict(fmt)}")
    print(f"skipped: chess960-castling {n_frc} ({n_frc/n:.2%})  other invalid {n_invalid_other}"
          f"  python-chess-illegal {n_illegal_pos}")
    print(f"legal-mapping: positions {pos_checked}, mismatched {pos_mismatch} "
          f"({pos_mismatch/max(pos_checked,1):.4%}); moves {mv_entries}, policy-not-legal "
          f"{mv_entries_illegal}, legal-not-in-policy {mv_missing}")
    print(f"  exercised: castling moves {castle_moves}, knight promos {knight_promos}, "
          f"B/R promos {under_promos}, positions with legal ep {ep_positions}")
    print(f"board keys == board_key(fen): {key_checked - key_mismatch}/{key_checked}")
    print(f"played_idx legal {played_ok}/{played_n}, best_idx legal {best_ok}/{best_n}")
    print(f"chain: next == pos + played {chain_ok}/{chain_pairs} "
          f"({chain_ok/max(chain_pairs,1):.4%}); plies_left -1 per ply {plies_ok}/{plies_pairs};"
          f" standard games starting at the initial position {starts_ok}/{starts}")
    print(f"mean plies_left {np.concatenate(plies_left).mean():.1f}")
    for e in examples:
        print("  mismatch example", e)
    assert fmt.keys() <= set(lc0_v6.SUPPORTED_FORMATS)
    assert n_illegal_pos == 0 and pos_mismatch == 0 and key_mismatch == 0
    assert played_ok == played_n and best_ok == best_n
    assert chain_ok == chain_pairs
    assert valid_total > 0.5 * n

    # pack round trip through loader.decode
    import torch
    from loader import load_packed, gather, decode as ldecode
    out = os.path.join(tempfile.mkdtemp(), "lc0test")
    t0 = time.time()
    st = lc0_v6.convert(chunks, out)
    dt = time.time() - t0
    print(f"convert: {st}  -> {st['positions']/dt:,.0f} positions/s (one core, incl. gunzip)")
    assert st["positions"] == valid_total
    arrs = load_packed(out)
    pol = np.load(out + ".pol.npy", mmap_mode="r")
    lc = np.load(out + ".lc0.npy")
    P = len(arrs[0])
    assert arrs[1][-1] == len(arrs[2]) == len(pol) and len(lc) == P
    assert not np.asarray(arrs[3]).any(), "win must be all zero"
    sums = np.add.reduceat(pol.astype(np.int64), arrs[1][:-1]) / 65535.0
    print(f"pol sum per position: min {sums.min():.4f} mean {sums.mean():.4f} max {sums.max():.4f}")
    assert abs(sums.mean() - 1) < 0.01
    W = (1 + lc["root_q"] - lc["root_d"]) / 2
    assert (W > -1e-4).all() and (W < 1 + 1e-4).all()
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(P, size=min(256, P), replace=False))
    boards, row, mv, win = gather(arrs, idx)
    pieces, glob_, ep_sq, _, legal = ldecode(boards, row, mv, win)
    fen_of = {}
    for path in chunks:                       # rebuild the python-chess boards by key
        recs = lc0_v6.read_chunk(path)
        d = lc0_v6.decode(recs)
        for i in np.nonzero(d["valid"])[0]:
            fen_of.setdefault(bytes(d["keys"][i]), lc0_v6.record_to_board(recs[i]))
    bad = 0
    for j, p in enumerate(idx):
        b = fen_of[bytes(np.asarray(arrs[0][p]))]
        exp = torch.zeros(legal.shape[1], dtype=torch.bool)
        for m in b.legal_moves:
            exp[canon_index(m, b.turn == chess.BLACK)] = True
        bad += not torch.equal(exp, legal[j].cpu())
        played = chess.Move.from_uci(lc0_v6.code_to_uci(lc[p]["played_code"]))
        assert played in b.legal_moves
    print(f"loader.decode round trip: {len(idx) - bad}/{len(idx)} positions with legal mask == "
          f"python-chess canonical indices")
    assert bad == 0
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LC0_SAMPLE", DEFAULT))

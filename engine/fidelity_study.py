"""
MARS dynamics-fidelity study: as a SearchMamba rollout deepens without re-anchoring, how far does its value
drift from the truth (the frozen Eval Mamba on the actual board)? This bounds k_anchor: MARS can go k plies
between re-anchors only while the drift stays small out to depth k.

Per depth t = 1..D (default 8), over N sampled positions:
  drift_padded[t]   |v_SM(t) - v_true(t)|, cache primed as in training (board encoding right-padded to 160)
  drift_marspad[t]  same rollout, cache primed with batch-max padding (~76 tokens, no 160 pad)
  drift_null[t]     |(-1)^t * v_true(0) - v_true(t)|, the "root value, alternating sign" null predictor;
                    the dynamics model has to beat it to be worth anything
  sign_agree[t]     fraction with sign(v_SM) == sign(v_true), over positions with |v_true| > 0.15
  top1_legal[t]     how often the SM continuation head's top-5 contains a legal move

Rollout moves are greedy over the continuation head's top-k, checked with board.is_legal, falling back to the
full legal list. v_true is the Eval wdl (W-L, side to move), or the exact value at a terminal position.
Runs on CPU in a few minutes.

Usage (from engine/):
    python fidelity_study.py --n 128 --depth 8
    python fidelity_study.py --eval ../trained_a100/chess_mamba_best.pt \
        --eval-config ../trained_a100/chess_mamba_config.json \
        --search ../trained_a100/search_mamba.pt --n 128 --out fidelity.json
"""

import os
import sys
import json
import time
import argparse
import random

import numpy as np
import torch
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from encoding import encoder
from self_play import load_model
from search_mamba import SearchMamba
from mars_search import _mat_diff


def _mat_term(sm, boards):
    """tanh(material_pawns / S) per board, side-to-move frame.

    A material-decomposition SearchMamba (mat_scale > 0) predicts only the positional residual, so its full
    value is residual + this term, as in mars_search. Zeros for other models."""
    S = float(getattr(sm, "mat_scale", 0.0) or 0.0)
    if S <= 0:
        return np.zeros(len(boards))
    return np.array([np.tanh(_mat_diff(b, b.turn) / S) for b in boards])

def batch_pad(encs, pad_to=None):
    """List of variable-length encodings -> (B, L) long tensor, 0-padded."""
    L = pad_to or max(len(e) for e in encs)
    arr = np.zeros((len(encs), L), dtype=np.int64)
    for i, e in enumerate(encs):
        arr[i, :len(e)] = e
    return torch.from_numpy(arr)


@torch.no_grad()
def eval_values(eval_model, boards, sub=32):
    """Ground-truth side-to-move values: Eval wdl (W-L) on the actual boards.

    Boards are encoded without history (copy(stack=False)): the Eval was trained on history-free
    encodings and history tokens shift its value."""
    encs = [encoder.encode_board(b.copy(stack=False)) for b in boards]
    x = batch_pad(encs)
    vals = []
    for s in range(0, x.shape[0], sub):
        wdl = eval_model(x[s:s + sub], return_dict=True)["wdl"].numpy()
        vals.extend(float(w[0] - w[2]) for w in wdl)
    return np.array(vals)


@torch.no_grad()
def prime_batched(sm, x, sub=32):
    """SearchMamba prime over a (B, L) batch, chunked (CPU-friendly)."""
    hs, layers = [], None
    for s in range(0, x.shape[0], sub):
        h, c = sm.prime_board(x[s:s + sub])
        hs.append(h)
        if layers is None:
            layers = [[ch, cd] for (ch, cd) in c]
        else:
            for L, (ch, cd) in enumerate(c):
                layers[L][0] = torch.cat([layers[L][0], ch], 0)
                layers[L][1] = torch.cat([layers[L][1], cd], 0)
    return torch.cat(hs, 0), [(a, b) for a, b in layers]


def pick_move(board, logits_np, top_k=5):
    """Greedy move from the top-k continuation logits, checked with is_legal; falls back to the best-scoring
    legal move. Returns (move, used_topk)."""
    k = min(top_k, len(logits_np))
    top = np.argpartition(logits_np, -k)[-k:]
    top = top[np.argsort(logits_np[top])[::-1]]
    for mid in top:
        mv = encoder.decode_move(int(mid))
        if mv is not None and board.is_legal(mv):
            return mv, True
    legal = list(board.legal_moves)
    if not legal:
        return None, False
    best, best_lg = None, -1e30
    for mv in legal:
        mid = encoder.encode_move(mv)
        if mid is not None and int(mid) < len(logits_np) and logits_np[int(mid)] > best_lg:
            best, best_lg = mv, logits_np[int(mid)]
    return (best or legal[0]), False


def terminal_value(board):
    o = board.outcome(claim_draw=True)
    if o is None:
        return None
    if o.winner is None:
        return 0.0
    return 1.0 if o.winner == board.turn else -1.0


# Refutation probe: a piece hung to a one-move capture (4.Bg5?? Qxg5) or a mate-in-one allowed
# (10...f6?? 11.Qh5#). Both need the continuation head to find the opponent's forcing reply, which the
# top-5-legal metric does not measure, so these cases are built from real positions and tested directly.

PIECE_VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
             chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 99}


def find_blunder_cases(fens, n_cases, rng, max_scan=4000):
    """Sample (root_board, blunder_move, refutations, kind) from real FENs.
    'hang': the move leaves the moved piece capturable at a static-exchange
            win >= 3; refutations = the winning captures.
    'mate': the move allows mate-in-one; refutations = the mating moves."""
    cases = []
    idxs = list(range(len(fens)))
    rng.shuffle(idxs)
    for i in idxs[:max_scan]:
        if len(cases) >= n_cases:
            break
        b = chess.Board(fens[i])
        if b.outcome(claim_draw=True) is not None:
            continue
        moves = list(b.legal_moves)
        rng.shuffle(moves)
        for m in moves:
            b.push(m)
            kind, refs = None, []
            for r in b.legal_moves:                    # mating moves give check
                if not b.gives_check(r):
                    continue
                b.push(r)
                mate = b.is_checkmate()
                b.pop()
                if mate:
                    refs.append(r)
            if refs:
                kind = "mate"
            else:
                sq = m.to_square
                p = b.piece_at(sq)
                if p is not None and p.piece_type != chess.KING:
                    caps = [r for r in b.legal_moves
                            if r.to_square == sq and b.is_capture(r)]
                    if caps:
                        v = PIECE_VAL[p.piece_type]
                        defended = bool(b.attackers(not b.turn, sq))
                        cheapest = min(PIECE_VAL[b.piece_at(r.from_square).piece_type]
                                       for r in caps)
                        gain = v - (cheapest if defended else 0)
                        if gain >= 3:
                            kind, refs = "hang", caps
            b.pop()
            if kind is not None:
                cases.append((b.copy(stack=False), m, refs, kind))
                break
    return cases


@torch.no_grad()
def hang_probe(sm, eval_model, fens, n_cases=64, seq_len=160, seed=1, topk=5):
    """Prime the SM on each case's root, step the blunder move, and check
    whether the continuation head's top-1/top-k contains the refutation.
    For hang cases, also step the refutation and compare the SM's value
    against the Eval truth (did the imagined state register the capture?)."""
    rng = random.Random(seed)
    cases = find_blunder_cases(fens, n_cases, rng)
    cases = [c for c in cases if encoder.encode_move(c[1]) is not None]
    if not cases:
        print("  (no probe cases found in the sampled FENs)")
        return None
    enc = batch_pad([encoder.encode_board(b) for (b, _, _, _) in cases],
                    pad_to=seq_len)
    _, cache = prime_batched(sm, enc)
    toks = torch.tensor([int(encoder.encode_move(m)) for (_, m, _, _) in cases],
                        dtype=torch.long)
    h, cache = sm.backbone.step(token_id=toks, cache=cache)
    cont = sm.continuation_head(h).float().numpy()

    hits = {"hang": [0, 0, 0], "mate": [0, 0, 0]}      # [n, top1, topk]
    for (b, m, refs, kind), row in zip(cases, cont):
        ref_ids = {int(encoder.encode_move(r)) for r in refs
                   if encoder.encode_move(r) is not None}
        order = np.argsort(row)[::-1]
        hits[kind][0] += 1
        hits[kind][1] += int(int(order[0]) in ref_ids)
        hits[kind][2] += int(bool(ref_ids & set(int(x) for x in order[:topk])))

    # value check (hang cases): step the refutation, SM value vs Eval truth
    hang_idx = [i for i, c in enumerate(cases) if c[3] == "hang"
                and encoder.encode_move(c[2][0]) is not None]
    out = {k: {"n": v[0], "top1": v[1] / max(1, v[0]), "topk": v[2] / max(1, v[0])}
           for k, v in hits.items()}
    if hang_idx:
        sub_cache = [(ch[hang_idx], cd[hang_idx]) for (ch, cd) in cache]
        rtoks = torch.tensor([int(encoder.encode_move(cases[i][2][0]))
                              for i in hang_idx], dtype=torch.long)
        h2, _ = sm.backbone.step(token_id=rtoks, cache=sub_cache)
        v_sm = sm.value_from_hidden(h2).float().numpy().reshape(-1)
        # Decode the same hidden state through consistency_proj and the frozen Eval wdl_head. If this reads
        # sharp while value_from_hidden is damped, the material information is in the state and the value
        # readout is at fault; if both are damped, the training target is.
        feats2 = sm.consistency_proj(h2)
        wf2 = torch.softmax(eval_model.wdl_head(feats2).float(), -1).numpy()
        v_consist = (wf2[:, 0] - wf2[:, 2]).reshape(-1)
        after = []
        for i in hang_idx:
            b2 = cases[i][0].copy()
            b2.push(cases[i][1]); b2.push(cases[i][2][0])
            after.append(b2)
        v_true = eval_values(eval_model, after)
        # material-decomposition model: add the material term back to the residual, as mars_search does
        v_res_mean = float(v_sm.mean())
        v_sm = np.clip(v_sm + _mat_term(sm, after), -1.0, 1.0)
        sign_ok = float((np.sign(v_sm) == np.sign(v_true)).mean())
        sign_consist = float((np.sign(v_consist) == np.sign(v_true)).mean())
        out["value_after_refutation"] = {"sm_mean": float(v_sm.mean()),
                                         "true_mean": float(v_true.mean()),
                                         "sign_agree": sign_ok,
                                         "residual_mean": v_res_mean,
                                         "consist_path_mean": float(v_consist.mean()),
                                         "consist_path_sign": sign_consist}
    h_, m_ = out["hang"], out["mate"]
    print(f"  hang cases n={h_['n']}: refutation top-1 {h_['top1']:.0%} | "
          f"top-{topk} {h_['topk']:.0%}")
    print(f"  mate cases n={m_['n']}: mating move top-1 {m_['top1']:.0%} | "
          f"top-{topk} {m_['topk']:.0%}")
    if "value_after_refutation" in out:
        va = out["value_after_refutation"]
        print(f"  SM value AFTER the refutation capture: mean {va['sm_mean']:+.3f} "
              f"vs true {va['true_mean']:+.3f} | sign agree {va['sign_agree']:.0%}")
        if getattr(sm, "mat_scale", 0.0) and sm.mat_scale > 0:
            print(f"  [MAT-DECOMP S={sm.mat_scale:g}] residual head {va['residual_mean']:+.3f}"
                  f" + exact material = full {va['sm_mean']:+.3f} (target band -0.30..-0.45)")
        print(f"  [B-2B PROBE] consist-path value wdl_head(consist_feats): "
              f"mean {va['consist_path_mean']:+.3f} | sign agree {va['consist_path_sign']:.0%}")
        print("     -> consist sharp + value_head damped = build B-2B (route value "
              "thru trunk).\n     -> both damped = build quiescence-grounded TARGETS "
              "instead (readout is fine).")
        print("  read: these are the shakedown failure modes. tournament-ready "
              "wants top-5 >= ~80%\n  and value sign >= ~85%; root grounding "
              "(mars_search root_ground) covers the gap at ply 1.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="../trained_a100/chess_mamba_best.pt")
    ap.add_argument("--eval-config", default="../trained_a100/chess_mamba_config.json")
    ap.add_argument("--search", default="../trained_a100/search_mamba.pt")
    ap.add_argument("--data", default="data/training", help="dir with start_fens.json")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=160, help="train-time pad length")
    ap.add_argument("--hang-n", type=int, default=64,
                    help="hanging-piece/mate-in-1 refutation probe cases (0 = skip)")
    ap.add_argument("--out", default="fidelity_results.json")
    ap.add_argument("--pv", action="store_true",
                    help="teacher-forced rollout: follow the true PV moves from "
                         "pv_lines.json (the training distribution) instead of "
                         "the SearchMamba continuation head, to tell a weak dynamics "
                         "state apart from a policy that wandered off-distribution")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    print("Loading Eval Mamba ...")
    eval_model, ecfg = load_model(args.eval, config_path=args.eval_config, device="cpu")
    eval_model.eval()
    print(f"  eval: d={ecfg.d_model} L={ecfg.n_layer} "
          f"({sum(p.numel() for p in eval_model.parameters()):,} params)")

    print("Loading Search Mamba ...")
    sm = SearchMamba.from_pretrained(args.search, device="cpu").eval()
    print(f"  search: d={sm.config.d_model} L={sm.config.n_layer} "
          f"({sum(p.numel() for p in sm.parameters()):,} params)")

    print("Sampling positions from start_fens.json (takes ~20s to load) ...")
    with open(os.path.join(args.data, "start_fens.json")) as f:
        fens = json.load(f)
    pv_lines = None
    if args.pv:
        print("  (--pv) loading pv_lines.json for teacher-forced rollouts "
              "(large file, be patient) ...")
        with open(os.path.join(args.data, "pv_lines.json")) as f:
            pv_lines = json.load(f)
    idxs = random.sample(range(len(fens)), min(args.n * 3, len(fens)))
    boards, board_pvs = [], []
    for i in idxs:
        b = chess.Board(fens[i])
        if terminal_value(b) is None and b.legal_moves.count() > 0:
            if pv_lines is not None:
                # need a legal PV at least `depth` plies long from this position
                pv, probe, ok = pv_lines[i], b.copy(), []
                for uci in pv[:args.depth]:
                    try:
                        mv = chess.Move.from_uci(uci)
                    except Exception:
                        break
                    if not probe.is_legal(mv):
                        break
                    ok.append(mv)
                    probe.push(mv)
                if len(ok) < args.depth:
                    continue
                board_pvs.append(ok)
            boards.append(b)
        if len(boards) >= args.n:
            break
    N, D = len(boards), args.depth
    print(f"  {N} positions, rollout depth {D}"
          + (" | TEACHER-FORCED (true PV moves)" if args.pv else ""))

    v_root = eval_values(eval_model, boards)

    # (a) train-time priming: right-padded to seq_len
    enc_pad = batch_pad([encoder.encode_board(b) for b in boards], pad_to=args.seq_len)
    # (b) batch-max padding (~76 tokens), no 160 pad
    enc_mars = batch_pad([encoder.encode_board(b) for b in boards])
    t0 = time.time()
    h_pad, cache_pad = prime_batched(sm, enc_pad)
    h_mars, cache_mars = prime_batched(sm, enc_mars)
    cont = sm.continuation_head(h_pad)          # moves are picked from the train-time cache
    print(f"  primed both conventions in {time.time()-t0:.1f}s")

    alive = np.ones(N, dtype=bool)
    results = {"depth": [], "n_alive": [],
               "drift_padded_mean": [], "drift_padded_med": [], "drift_padded_p90": [],
               "drift_marspad_mean": [], "drift_null_mean": [],
               "sign_agree": [], "top1_legal": []}

    for t in range(1, D + 1):
        cont_np = cont.float().numpy()
        tokens = np.zeros(N, dtype=np.int64)
        used_topk = 0
        n_sel = 0
        for i in range(N):
            if not alive[i]:
                continue
            if args.pv:
                # teacher-forced: play the PV move; topk_hit reports whether the SM head agreed with it
                mv = board_pvs[i][t - 1]
                k = min(args.topk, cont_np.shape[1])
                top = np.argpartition(cont_np[i], -k)[-k:]
                mid0 = encoder.encode_move(mv)
                topk_hit = mid0 is not None and int(mid0) in set(int(x) for x in top)
            else:
                mv, topk_hit = pick_move(boards[i], cont_np[i], args.topk)
            if mv is None:                      # no legal moves; terminals are normally dropped below
                alive[i] = False
                continue
            used_topk += int(topk_hit); n_sel += 1
            mid = encoder.encode_move(mv)
            tokens[i] = int(mid) if mid is not None else 0
            boards[i].push(mv)

        # step both caches through the same tokens
        tok_t = torch.from_numpy(tokens)
        h_pad, cache_pad = sm.backbone.step(token_id=tok_t, cache=cache_pad)
        h_mars, cache_mars = sm.backbone.step(token_id=tok_t, cache=cache_mars)
        v_sm_pad = sm.value_from_hidden(h_pad).float().numpy()
        v_sm_mars = sm.value_from_hidden(h_mars).float().numpy()
        # material-decomposition model: compare the full value (residual + material), as at inference
        mc = _mat_term(sm, boards)
        v_sm_pad = np.clip(v_sm_pad + mc, -1.0, 1.0)
        v_sm_mars = np.clip(v_sm_mars + mc, -1.0, 1.0)
        cont = sm.continuation_head(h_pad)

        # ground truth on the actual boards, exact at terminals
        v_true = np.zeros(N)
        idx_alive = [i for i in range(N) if alive[i]]
        term = {}
        for i in idx_alive:
            tv = terminal_value(boards[i])
            if tv is not None:
                term[i] = tv
        need_eval = [i for i in idx_alive if i not in term]
        if need_eval:
            ve = eval_values(eval_model, [boards[i] for i in need_eval])
            for j, i in enumerate(need_eval):
                v_true[i] = ve[j]
        for i, tv in term.items():
            v_true[i] = tv

        ia = np.array(idx_alive, dtype=int)
        d_pad = np.abs(v_sm_pad[ia] - v_true[ia])
        d_mars = np.abs(v_sm_mars[ia] - v_true[ia])
        v_null = ((-1.0) ** t) * v_root[ia]
        d_null = np.abs(v_null - v_true[ia])
        meaningful = np.abs(v_true[ia]) > 0.15
        sign_ok = (np.sign(v_sm_pad[ia]) == np.sign(v_true[ia]))[meaningful]
        # Parity probe: read the SM value as root-perspective and flip it to side-to-move by ply parity. If
        # this beats the raw metrics, the value head learned a fixed-perspective value: a sign convention to
        # fix, not a capability gap.
        v_corr = ((-1.0) ** t) * v_sm_pad[ia]
        d_corr = np.abs(v_corr - v_true[ia])
        sign_corr = (np.sign(v_corr) == np.sign(v_true[ia]))[meaningful]

        results["depth"].append(t)
        results["n_alive"].append(len(ia))
        results["drift_padded_mean"].append(float(d_pad.mean()))
        results["drift_padded_med"].append(float(np.median(d_pad)))
        results["drift_padded_p90"].append(float(np.percentile(d_pad, 90)))
        results["drift_marspad_mean"].append(float(d_mars.mean()))
        results["drift_null_mean"].append(float(d_null.mean()))
        results["sign_agree"].append(float(sign_ok.mean()) if sign_ok.size else float("nan"))
        results["top1_legal"].append(used_topk / max(1, n_sel))
        results.setdefault("drift_parity_mean", []).append(float(d_corr.mean()))
        results.setdefault("sign_parity", []).append(
            float(sign_corr.mean()) if sign_corr.size else float("nan"))

        # drop terminal positions from deeper plies
        for i in term:
            alive[i] = False

        print(f"  depth {t}: n={len(ia):3d} | drift(train-pad) mean {d_pad.mean():.3f} "
              f"med {np.median(d_pad):.3f} p90 {np.percentile(d_pad, 90):.3f} | "
              f"MARS-pad {d_mars.mean():.3f} | null {d_null.mean():.3f} | "
              f"sign {results['sign_agree'][-1]:.0%} | "
              f"PARITY drift {d_corr.mean():.3f} sign {results['sign_parity'][-1]:.0%} | "
              f"{'pv-agree' if args.pv else 'top5-legal'} {results['top1_legal'][-1]:.0%}")

    print("\n" + "=" * 72)
    print("FIDELITY VERDICT")
    print("=" * 72)
    dm = results["drift_padded_mean"]
    dn = results["drift_null_mean"]
    for thr in (0.10, 0.15, 0.20):
        H = 0
        for t, d in zip(results["depth"], dm):
            if d <= thr:
                H = t
            else:
                break
        print(f"  usable horizon at mean-drift <= {thr:.2f}:  {H} plies")
    beats_null = sum(1 for a, b in zip(dm, dn) if a < b)
    print(f"  dynamics beat the null (sign-flip) predictor at {beats_null}/{len(dm)} depths")
    dp = results["drift_parity_mean"]
    beats_null_par = sum(1 for a, b in zip(dp, dn) if a < b)
    print(f"  PARITY-FLIPPED dynamics beat the null at {beats_null_par}/{len(dp)} depths "
          f"(mean sign {np.nanmean(results['sign_parity']):.0%} vs raw "
          f"{np.nanmean(results['sign_agree']):.0%})")
    if beats_null_par >= max(3, beats_null + 2):
        print("  >> PARITY DIAGNOSIS: the value head tracks values in a FIXED "
              "(root) perspective.\n"
              "     Fix = one sign convention (flip odd plies at readout or in "
              "labels), NOT more training.")
    gap = np.mean(np.array(results['drift_marspad_mean']) - np.array(dm))
    print(f"  PAD-mismatch cost (unpadded-prime minus train-pad drift, mean): {gap:+.3f}"
          f"  -> {'160-pad priming matters (mars_search.py already uses it: SM_PRIME_LEN=160)' if gap > 0.02 else 'negligible; either convention OK'}")
    print("  read: horizon >= 8 -> k_anchor=8 fully supported;"
          " 4-7 -> use k_anchor=horizon; <= 2 -> dynamics too weak, train more.")

    if args.hang_n > 0:
        print("\n" + "=" * 72)
        print("HANGING-PIECE / MATE-IN-ONE REFUTATION PROBE")
        print("=" * 72)
        probe = hang_probe(sm, eval_model, fens, n_cases=args.hang_n,
                           seq_len=args.seq_len, seed=args.seed + 1, topk=args.topk)
        if probe is not None:
            results["hang_probe"] = probe

    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "n_positions": N, "results": results}, f, indent=2)
    print(f"\n  curves saved to {args.out}")


if __name__ == "__main__":
    main()

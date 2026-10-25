"""
Self-play generator: MARS plays itself, and the games become DynamicsDataset
lines relabelled by the frozen teacher (DAgger with a fixed expert).

The Stockfish-PV corpus lacks the positions where MARS itself goes wrong in
games; self-play produces them. With value_labels="eval" the trainer labels
every node with the frozen evaluator's value, so the states are on-policy while
the labels stay fixed and the loop has no moving target.

  - Resumable: one append-only games.jsonl, fsync'd per game. A restart counts
    finished games and continues; a crash mid-write leaves one bad last line,
    which the merge skips.
  - Bare-king filter: the frozen evaluator's value is inverted in the bare-king
    regime (it scores KQvK as lost for the side with the queen), so the merge
    drops every window whose boards enter _bare_regime.
  - Diversity: balanced-book starts, Dirichlet root noise and visit-proportional
    sampling for the first temp_moves.
  - Play settings follow the match configuration with det_gumbel off (for
    exploration) and fewer sims (default 128) for throughput.

Usage:
    python3 -u gen_selfplay_dyn.py --games 1000            # generate (resumable)
    python3 -u gen_selfplay_dyn.py --merge-only            # emit dataset files
Generation merges automatically when the target is reached.
"""

import os
import sys
import json
import time
import argparse
import random

import numpy as np
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def play_one(mars, start_fen, rng, max_plies=200, temp_moves=20, dist_k=8):
    """One MARS-vs-MARS game from start_fen.

    Returns (moves_uci, result_str, dists), where dists[ply] is the search's
    top-dist_k (uci, visits) at that ply, used as a policy target.
    """
    board = chess.Board(start_fen)
    moves, dists = [], []
    for ply in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        res = mars.run_search(board)
        if res["best"] is None:
            break
        edges = res["edges"]
        ms = list(edges.keys())
        visits = np.array([edges[m][0] for m in ms], dtype=np.float64)
        top = np.argsort(-visits)[:dist_k]
        dists.append([[ms[i].uci(), float(visits[i])] for i in top
                      if visits[i] > 0])
        if ply < temp_moves and visits.sum() > 0:
            # visit-proportional sampling in the opening, as in self_play.play_game_mars
            mv = ms[int(rng.choices(range(len(ms)),
                                    weights=(visits / visits.sum()))[0])]
        else:
            mv = res["best"]
        board.push(mv)
        moves.append(mv.uci())
    o = board.outcome(claim_draw=True)
    result = "1/2-1/2" if (o is None or o.winner is None) else \
        ("1-0" if o.winner == chess.WHITE else "0-1")
    return moves, result, dists


def generate(args):
    import torch
    from self_play import load_model, load_search
    from mars_search import MARS
    from tournament import BALANCED_OPENINGS

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "games.jsonl")

    done = 0
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    json.loads(line)
                    done += 1
                except Exception:
                    pass                       # torn last line from a crash
    print(f"[gen] {done}/{args.games} games already on disk", flush=True)
    if done >= args.games:
        return

    torch.set_grad_enabled(False)
    eval_model, _ = load_model(args.eval, config_path=args.eval_config,
                               device=args.device)
    eval_model.eval()
    sm = load_search(args.search, device=args.device)
    print(f"[gen] models loaded | search mat_scale="
          f"{getattr(sm, 'mat_scale', 0.0)}", flush=True)

    mars = MARS(eval_model, sm,
                sim_budget=args.sims, k_anchor=8, depth_cap=12,
                batched=True, quiescence=False, compile_step=args.compile_step,
                adaptive_sims=False, use_tablebase=False,
                add_root_noise=True,               # exploration, not match play
                root_ground=0.5, root_ground_veto=0.25, eval_cache=True,
                draw_contempt=0.05, win_mat_gate=2,
                av_qinit=True, lcb_c=1.0, det_gumbel=False,
                q_scale=args.q_scale)

    rng = random.Random(args.seed + done)
    t0 = time.time()
    with open(log_path, "a") as f:
        for g in range(done, args.games):
            fen = BALANCED_OPENINGS[g % len(BALANCED_OPENINGS)]
            moves, result, dists = play_one(mars, fen, rng,
                                            max_plies=args.max_plies,
                                            temp_moves=args.temp_moves)
            f.write(json.dumps({"start_fen": fen, "moves": moves,
                                "result": result, "dists": dists}) + "\n")
            f.flush()
            os.fsync(f.fileno())               # a preemption never loses a game
            dt = (time.time() - t0) / max(1, g - done + 1)
            print(f"[gen] game {g + 1}/{args.games} | {len(moves)} plies | "
                  f"{result} | {dt:.0f}s/game | "
                  f"ETA {dt * (args.games - g - 1) / 3600:.1f}h", flush=True)


def merge(args):
    """games.jsonl -> start_fens.json / pv_lines.json / centipawns.npy, plus
    z_white.npy, pol_moves.npy and pol_probs.npy.

    Emits one line per game ply: (FEN at ply t, the next <= window moves).
    Windows that touch the bare-king regime are dropped (see the module docstring).

    Alignment, as in DynamicsDataset: dataset step i is the position after
    window move i, and the continuation head there predicts move i+1, so pol[i]
    is the game's recorded search distribution at ply t+i+1; -1 means no target
    (window end, or records without dists). z_white is the game result from
    White's view; the dataset derives each step's side-to-move sign at load time.
    """
    from mars_search import _bare_regime
    from encoding import encoder

    K = 8
    log_path = os.path.join(args.out, "games.jsonl")
    fens, pvs, zs, pms, pps = [], [], [], [], []
    games = bad = dropped = 0
    with open(log_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                bad += 1
                continue
            games += 1
            board = chess.Board(rec["start_fen"])
            mvs = [chess.Move.from_uci(u) for u in rec["moves"]]
            z_w = {"1-0": 1.0, "0-1": -1.0}.get(rec.get("result"), 0.0)
            dists = rec.get("dists") or []
            # encode each ply's recorded distribution once
            enc_d = []
            for d in dists:
                row_m = np.full(K, -1, dtype=np.int32)
                row_p = np.zeros(K, dtype=np.float32)
                j = 0
                tot = sum(v for _, v in d) or 1.0
                for u, v in d[:K]:
                    try:
                        mid = encoder.encode_move(chess.Move.from_uci(u))
                    except Exception:
                        mid = None
                    if mid is not None:
                        row_m[j] = int(mid); row_p[j] = v / tot; j += 1
                enc_d.append((row_m, row_p))
            # boards_bare[t]: the position before move t is in the bare-king regime
            boards_bare = []
            probe = board.copy()
            for mv in mvs:
                boards_bare.append(_bare_regime(probe))
                probe.push(mv)
            boards_bare.append(_bare_regime(probe))
            probe = board.copy()
            for t in range(len(mvs)):
                window = rec["moves"][t: t + args.window]
                if len(window) >= 2 and not any(
                        boards_bare[t: t + len(window) + 1]):
                    fens.append(probe.fen())
                    pvs.append(window)
                    zs.append(z_w)
                    pm = np.full((args.window, K), -1, dtype=np.int32)
                    pp = np.zeros((args.window, K), dtype=np.float32)
                    for i in range(len(window)):
                        src = t + i + 1              # distribution before move i+1
                        if src < len(enc_d):
                            pm[i], pp[i] = enc_d[src]
                    pms.append(pm); pps.append(pp)
                else:
                    dropped += 1
                probe.push(mvs[t])
    json.dump(fens, open(os.path.join(args.out, "start_fens.json"), "w"))
    json.dump(pvs, open(os.path.join(args.out, "pv_lines.json"), "w"))
    # centipawns are read only by value_labels="pv"; eval mode relabels every
    # node from the frozen teacher, so zeros just keep the file layout
    np.save(os.path.join(args.out, "centipawns.npy"),
            np.zeros(len(fens), dtype=np.float32))
    np.save(os.path.join(args.out, "z_white.npy"),
            np.array(zs, dtype=np.float32))
    np.save(os.path.join(args.out, "pol_moves.npy"),
            np.stack(pms) if pms else np.zeros((0, args.window, K), np.int32))
    np.save(os.path.join(args.out, "pol_probs.npy"),
            np.stack(pps) if pps else np.zeros((0, args.window, K), np.float32))
    with_pol = sum(1 for pm in pms if (pm >= 0).any())
    print(f"[merge] {games} games ({bad} torn lines skipped) -> "
          f"{len(fens):,} lines | {dropped:,} windows dropped "
          f"(short or bare-regime poison) | {with_pol:,} lines carry "
          f"search-policy targets | z_white/pol arrays written", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="chess_mamba.pt")
    ap.add_argument("--eval-config", default="chess_mamba_config.json")
    ap.add_argument("--search", default="search_mamba.pt")
    ap.add_argument("--out", default=os.path.expanduser("~/selfplay_dyn"))
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--sims", type=int, default=128)
    ap.add_argument("--q-scale", type=float, default=2.0)
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--temp-moves", type=int, default=20)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--compile-step", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--merge-only", action="store_true",
                    help="skip generation; just (re)build the dataset files")
    args = ap.parse_args()
    for a in ("eval", "eval_config", "search", "out"):
        setattr(args, a, os.path.expanduser(getattr(args, a)))

    if not args.merge_only:
        generate(args)
    merge(args)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()

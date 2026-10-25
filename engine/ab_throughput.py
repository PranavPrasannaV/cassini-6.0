"""
Throughput comparison of MARS and MCTS at tournament settings.

MARS expands a node with one SearchMamba step instead of a full Eval forward, so at equal wall-clock it should
visit more nodes. This runs both engines with the same Eval net on the same seeded positions, measures wall
time and node/eval counts per move, and reports the nodes-per-second ratio. No games are played.

Usage (from engine/):
    python ab_throughput.py                       # defaults: ../trained_a100
    python ab_throughput.py --positions 16 --mars-sims 64 --mcts-sims 128
    python ab_throughput.py --mars-sequential     # also time MARS batch-1 path
"""

import argparse
import random
import statistics
import sys
import os
import time

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from self_play import load_model
from search_mamba import SearchMamba
from mars_search import MARS
from batched_mcts import BatchedMCTS

try:
    import triton  # noqa: F401
    HAS_TRITON = torch.cuda.is_available()
except ImportError:
    HAS_TRITON = False

# TF32 matmuls, as in training (train.py sets the same flags); applies to both engines.
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def sample_positions(n, seed=7):
    """Seeded random playouts from startpos: legal, non-terminal positions at plies 4..40."""
    rng = random.Random(seed)
    out = []
    ply_targets = [4, 8, 12, 16, 20, 24, 30, 36, 40]
    while len(out) < n:
        board = chess.Board()
        target = ply_targets[len(out) % len(ply_targets)]
        ok = True
        for _ in range(target):
            moves = list(board.legal_moves)
            if not moves or board.outcome(claim_draw=True) is not None:
                ok = False
                break
            board.push(rng.choice(moves))
        if ok and board.outcome(claim_draw=True) is None and board.legal_moves.count():
            out.append(board)
    return out


def bench_engine(name, fn, boards, stats_fn, warmup=1):
    """Time fn(board) per board. stats_fn() returns per-move counters and is read after each call.

    Returns a list of (seconds, counters)."""
    for b in boards[:warmup]:
        fn(b.copy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    rows = []
    for b in boards:
        t0 = time.perf_counter()
        fn(b.copy())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        rows.append((time.perf_counter() - t0, stats_fn()))
    return rows


def med(xs):
    return statistics.median(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="../trained_a100/chess_mamba.pt")
    ap.add_argument("--eval-config", default="../trained_a100/chess_mamba_config.json")
    ap.add_argument("--search", default="../trained_a100/search_mamba.pt")
    ap.add_argument("--positions", type=int, default=12)
    ap.add_argument("--mars-sims", type=int, default=64)
    ap.add_argument("--mcts-sims", type=int, default=128)
    ap.add_argument("--mcts-batch", type=int, default=16)
    ap.add_argument("--k-anchor", type=int, default=4)
    ap.add_argument("--mars-sequential", action="store_true",
                    help="also time MARS's batch-1 path (the batched path is always timed)")
    ap.add_argument("--no-quiescence", action="store_true",
                    help="disable MARS leaf/anchor quiescence (same leaf "
                         "treatment as the MCTS baseline)")
    ap.add_argument("--compile-step", action="store_true",
                    help="capture the SearchMamba step as CUDA graphs (reduce-overhead mode); "
                         "experimental")
    ap.add_argument("--no-fast", action="store_true",
                    help="disable the Numba (fastchess) rollout path")
    ap.add_argument("--root-ground", type=float, default=0.5,
                    help="blend weight for real-Eval root-candidate grounding "
                         "(0 = off; nonzero adds ~2 chunked Eval calls/move)")
    ap.add_argument("--no-eval-cache", action="store_true",
                    help="disable the cross-move Eval memoization cache")
    ap.add_argument("--unc-weight", type=float, default=0.0,
                    help="weight of uncertainty-weighted rollout backups (0=off)")
    ap.add_argument("--completed-q", action="store_true",
                    help="Gumbel completed-Q: a root candidate with few visits leans on its ground "
                         "value, moving toward its rollout mean as visits grow")
    ap.add_argument("--minimax-leaf", type=int, default=0,
                    help="N-ply alpha-beta search over forcing moves at each leaf (0=off)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    # tolerate un-expanded '~' (e.g. paths passed through a quoted shell var)
    for a in ("eval", "eval_config", "search"):
        setattr(args, a, os.path.expanduser(getattr(args, a)))

    torch.set_grad_enabled(False)
    print(f"device={args.device} | triton={'yes' if HAS_TRITON else 'no'}")

    eval_model, ecfg = load_model(args.eval, config_path=args.eval_config,
                                  device=args.device)
    eval_model.eval()
    sm = SearchMamba.from_pretrained(args.search, device=args.device).eval()
    # the saved triton flag describes the training machine, not this one
    for cfg in (ecfg, getattr(sm, "config", None)):
        if cfg is not None:
            cfg.use_triton_scan = HAS_TRITON
    print(f"eval {sum(p.numel() for p in eval_model.parameters()):,}p | "
          f"search {sum(p.numel() for p in sm.parameters()):,}p")

    boards = sample_positions(args.positions, seed=args.seed)
    print(f"{len(boards)} positions (plies 4-40, seeded)\n")

    results = {}

    mcts = BatchedMCTS(eval_model, num_simulations=args.mcts_sims,
                       batch_size=args.mcts_batch, use_tablebase=False,
                       adaptive_sims=False, add_root_noise=False)

    def run_mcts(b):
        mcts.eval_count = 0
        mcts.run_search(b)

    rows = bench_engine("mcts", run_mcts, boards,
                        lambda: {"evals": mcts.eval_count})
    t = med([r[0] for r in rows]); ev = med([r[1]["evals"] for r in rows])
    results["mcts"] = {"t": t, "evals": ev, "nodes": args.mcts_sims}
    print(f"MCTS   ({args.mcts_sims} sims, batch {args.mcts_batch}): "
          f"{t*1000:7.0f} ms/move | {ev:6.0f} evals/move | "
          f"{ev/t:8.1f} evals/s | {args.mcts_sims/t:8.1f} nodes/s")

    # batched MARS is the tournament path
    def make_mars(batched):
        return MARS(eval_model, sm, sim_budget=args.mars_sims,
                    k_anchor=args.k_anchor, batched=batched,
                    use_tablebase=False, adaptive_sims=False,
                    add_root_noise=False,
                    quiescence=not args.no_quiescence,
                    compile_step=args.compile_step,
                    fast_rollouts=not args.no_fast,
                    root_ground=args.root_ground,
                    eval_cache=not args.no_eval_cache,
                    unc_weight=args.unc_weight,
                    completed_q=args.completed_q,
                    minimax_leaf=args.minimax_leaf)

    variants = [("mars-batched", True)] + ([("mars-seq", False)]
                                           if args.mars_sequential else [])
    for label, batched in variants:
        mars = make_mars(batched)

        def run_mars(b, m=mars):
            m.run_search(b)

        rows = bench_engine(label, run_mars, boards,
                            lambda m=mars: dict(m.stats))
        t = med([r[0] for r in rows])
        sm_steps = med([r[1]["sm_steps"] for r in rows])
        evals = med([r[1]["eval_positions"] for r in rows])
        anchors = med([r[1]["anchors"] for r in rows])
        results[label] = {"t": t, "sm_steps": sm_steps, "evals": evals}
        print(f"{label:22s}: {t*1000:7.0f} ms/move | {sm_steps:6.0f} SM steps + "
              f"{evals:4.0f} evals ({anchors:.0f} anchors)/move | "
              f"{sm_steps/t:8.1f} SM steps/s | {evals/t:8.1f} evals/s")

    m, c = results["mars-batched"], results["mcts"]
    node_ratio = (m["sm_steps"] / m["t"]) / (c["nodes"] / c["t"])
    eval_ratio = (c["evals"] / c["t"]) / max(m["evals"] / m["t"], 1e-9)
    print("\n" + "=" * 64)
    print("NODE ECONOMY (the paper's premise, measured)")
    print("=" * 64)
    print(f"  nodes/s ratio  (MARS SM-steps : MCTS sims)   = {node_ratio:5.2f}x")
    print(f"  Eval-call economy (MCTS evals/s : MARS's)    = {eval_ratio:5.2f}x")
    print(f"  at MCTS's {c['t']*1000:.0f} ms/move budget, MARS explores "
          f"~{(m['sm_steps']/m['t'])*c['t']:.0f} nodes vs MCTS's {c['nodes']:.0f}")
    verdict = ("PREMISE STRONG — clear node advantage" if node_ratio >= 2 else
               "PREMISE POSITIVE — tournament-viable (more nodes at equal time)"
               if node_ratio >= 1.1 else
               "PREMISE NOT MATERIALIZING — fix engine throughput first")
    print(f"  verdict: {verdict}")


if __name__ == "__main__":
    main()


"""
Tournament / Elo testing harness.

Plays Cassini (MCTS-primary MoveSelector) against an opponent and reports the
score and an Elo-difference estimate. Opponents:
    - stockfish  - a UCI Stockfish binary capped by depth / movetime / Skill Level
    - self       - another Cassini checkpoint (regression vs a previous net)
    - random     - sanity baseline

Uses python-chess directly, with no CuteChess dependency.

Usage:
    python tournament.py --model chess_mamba.pt --opponent stockfish \
        --stockfish /usr/games/stockfish --sf-depth 6 --games 20 --sims 400
"""

import os
import math
import argparse
import random
import chess
import chess.pgn
import torch

# TF32 matmuls, as in training (train.py); applies to every engine in this process.
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

from self_play import load_model
from move_selector import MoveSelector
from search_mamba import SearchMamba
from geometric import GeometricNavigator, load_advantage_vectors


def elo_diff(score, n):
    """Elo difference from a fractional score (0..1) over n games."""
    s = min(max(score, 1e-4), 1 - 1e-4)
    return -400.0 * math.log10(1.0 / s - 1.0)


def _san_line(moves, opening_len=0):
    """SAN movetext for a move list; marks where the random opening ends with '|'."""
    b = chess.Board(); out = []
    for i, m in enumerate(moves):
        if b.turn == chess.WHITE:
            out.append(f"{b.fullmove_number}.")
        out.append(b.san(m)); b.push(m)
        if i + 1 == opening_len and opening_len:
            out.append("|")          # everything before '|' is the forced opening
    return " ".join(out)


def _to_pgn(moves, white_name, black_name, result_str, start_fen=None, opening_len=0):
    g = chess.pgn.Game()
    if start_fen and start_fen != chess.STARTING_FEN:
        g.setup(chess.Board(start_fen))          # book game: record the start FEN
    g.headers["White"] = white_name
    g.headers["Black"] = black_name
    g.headers["Result"] = result_str
    if opening_len:
        g.headers["FEN_after_opening"] = "(first %d plies = forced random opening)" % opening_len
    node = g
    for m in moves:
        node = node.add_variation(m)
    return str(g)


def random_opening(plies, rng):
    """A short random legal opening (move list), played twice with colors swapped.

    Random N-ply openings often start one side in a near-lost or out-of-distribution
    position (e.g. 1.h4 g5 2.Rh2 f6), so measurements use the balanced book below;
    this is the --no-book fallback."""
    b = chess.Board()
    moves = []
    for _ in range(plies):
        lm = list(b.legal_moves)
        if not lm:
            break
        m = lm[rng.randrange(len(lm))]
        b.push(m); moves.append(m)
        if b.is_game_over():
            break
    return moves


# Balanced opening book: 20 standard tabiyas, each within +0.10..+0.69 for White
# at Stockfish depth 18 (the normal first-move edge, which cancels within a
# color-swapped pair). Keeps games balanced and in distribution for the learned eval.
BALANCED_OPENINGS = [
    "r1bqkb1r/1ppp1ppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 5",    # Ruy Lopez
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 1 5", # Italian
    "rnbqkb1r/ppp2ppp/3p4/8/4n3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 5",          # Petrov
    "r1bqkb1r/pppp1ppp/2n2n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",         # Scotch
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",       # Najdorf
    "r1bqkbnr/pp1p1ppp/2n1p3/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",         # Taimanov
    "r1bqkb1r/pp1p1ppp/2n2n2/4p3/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",     # Sveshnikov
    "rnbqk1nr/ppp2ppp/4p3/3p4/1b1PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4",      # French Winawer
    "rn1qkbnr/pp2pppp/2p5/5b2/3PN3/8/PPP2PPP/R1BQKBNR w KQkq - 1 5",          # Caro-Kann
    "rnbqk2r/ppp1bppp/4pn2/3p2B1/2PP4/2N5/PP2PPPP/R2QKBNR w KQkq - 4 5",      # QGD
    "rnbqkb1r/pp2pppp/2p2n2/8/2pP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 5",      # Slav
    "rnbqkb1r/ppp2ppp/4pn2/8/2pP4/4PN2/PP3PPP/RNBQKB1R w KQkq - 0 5",         # QGA
    "rnbq1rk1/pppp1ppp/4pn2/8/1bPP4/2N1P3/PP3PPP/R1BQKBNR w KQ - 1 5",        # Nimzo-Indian
    "rn1qkb1r/p1pp1ppp/bp2pn2/8/2PP4/5NP1/PP2PP1P/RNBQKB1R w KQkq - 1 5",     # Queen's Indian
    "rnbqk2r/ppp1ppbp/3p1np1/8/2PPP3/2N5/PP3PPP/R1BQKBNR w KQkq - 0 5",       # King's Indian
    "rnbqkb1r/ppp1pp1p/6p1/3n4/3P4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 5",        # Grunfeld
    "rnbqk2r/ppp1bppp/4pn2/3p4/2PP4/6P1/PP2PPBP/RNBQK1NR w KQkq - 2 5",       # Catalan
    "r1bqkb1r/ppp2ppp/2n2n2/3pp3/2P5/2N2NP1/PP1PPP1P/R1BQKB1R w KQkq - 0 5",  # English 4 Knights
    "rn1qkb1r/pp2pppp/2p2n2/3p1b2/2P5/5NP1/PP1PPPBP/RNBQK2R w KQkq - 3 5",    # Reti
    "rnbqk2r/ppp2ppp/3bpn2/3p4/3P1B2/4PN2/PPP2PPP/RN1QKB1R w KQkq - 2 5",     # London
]


def load_book(path):
    """Load an opening book: .epd (one position/line) or .pgn (each game's final
    position). Returns a list of start FENs."""
    fens = []
    if path.lower().endswith(".pgn"):
        import chess.pgn
        with open(path) as f:
            while (game := chess.pgn.read_game(f)) is not None:
                fens.append(game.end().board().fen())
    else:                                   # .epd / .fen: one position per line
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                b = chess.Board()
                b.set_epd(line)
                fens.append(b.fen())
    return fens


def _san_from(start_fen, moves):
    """SAN movetext for `moves` played from `start_fen` (or startpos if None)."""
    b = chess.Board(start_fen) if start_fen else chess.Board()
    out = []
    for m in moves:
        if b.turn == chess.WHITE:
            out.append(f"{b.fullmove_number}.")
        out.append(b.san(m)); b.push(m)
    return " ".join(out)


def build_selector(model_path, device, sims, search_path=None, adv_path=None,
                   backend="mcts", mars_kwargs=None, ab_kwargs=None):
    model, _ = load_model(model_path, device=device)
    search_model = None
    if search_path and os.path.exists(search_path):
        search_model = SearchMamba.from_pretrained(search_path, device=device)
        search_model.to(device).eval()
    navigator = None
    if adv_path and os.path.exists(adv_path):
        navigator = GeometricNavigator(load_advantage_vectors(adv_path, device)).to(device)
    mk = {"sim_budget": sims}
    mk.update(mars_kwargs or {})
    return MoveSelector(model, search_model, navigator, backend=backend,
                        num_simulations=sims, adaptive_sims=False, add_root_noise=False,
                        mars_kwargs=mk, ab_kwargs=ab_kwargs)


class StockfishOpponent:
    def __init__(self, path, depth=6, movetime=None, skill=None, uci_elo=None):
        import chess.engine
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        # uci_elo: Stockfish's own calibrated limited-strength mode (~1320-3190),
        # an absolute anchor. When set it overrides depth/skill, so
        # uci_elo + elo_diff(score) estimates Mamba's rating.
        if uci_elo is not None:
            try:
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": int(uci_elo)})
                self.limit = chess.engine.Limit(time=0.1)   # let it use its strength cap
                print(f"  [stockfish] UCI_LimitStrength ON, UCI_Elo={int(uci_elo)}, 0.1s/move")
                return
            except Exception as e:
                # the fallback below is an uncapped depth search, far stronger than any
                # requested Elo, so make it visible that this is not a rated anchor
                print(f"  [stockfish] WARNING UCI_Elo {uci_elo} REJECTED ({e}); "
                      f"falling back to depth/skill limits - this is NOT a rated anchor")
        if skill is not None:
            try:
                self.engine.configure({"Skill Level": skill})
                print(f"  [stockfish] Skill Level={skill}")
            except Exception as e:
                print(f"  [stockfish] WARNING Skill Level {skill} rejected ({e})")
        self.limit = chess.engine.Limit(
            depth=depth if movetime is None else None,
            time=(movetime / 1000.0) if movetime else None)
        print(f"  [stockfish] limit: depth={depth if movetime is None else None} "
              f"movetime={movetime}")

    def move(self, board):
        return self.engine.play(board, self.limit).move

    def close(self):
        self.engine.quit()


def _games_in_pgn(path):
    """How many complete games a PGN already holds, to resume an interrupted match
    (without --resume-pgn the PGN is opened with "w" and overwritten)."""
    if not path or not os.path.exists(path):
        return 0
    n = 0
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("[Result "):
                n += 1
    return n


def play_match(selector, opponent, games=20, opening_plies=4, book=None, max_plies=400,
               seed=0, print_moves=True, pgn_path=None, resume=False):
    """Play `games` games, each opening/position twice with colors swapped so
    opening and color bias cancel. `book` = list of start FENs; if None, random
    N-ply openings. Mamba plays at temperature 0.

    Returns (score_fraction, W/D/L)."""
    score = 0.0
    results = {"win": 0, "draw": 0, "loss": 0}
    rng = random.Random(seed)
    n_pairs = (games + 1) // 2
    g = 0
    done_already = _games_in_pgn(pgn_path) if resume else 0
    if done_already:
        print(f"  [resume] {done_already} games already in {pgn_path}; "
              f"replaying the book to that point and continuing")
    pgn_f = open(pgn_path, "a" if done_already else "w") if pgn_path else None
    for p in range(n_pairs):
        if book:
            start_fen = book[p % len(book)]      # deterministic: walk the book by index
            opening = []
        else:
            start_fen = None
            opening = random_opening(opening_plies, rng)
        for mamba_is_white in (True, False):     # same position, both colors
            if g >= games:
                break
            if g < done_already:
                g += 1
                continue
            board = chess.Board(start_fen) if start_fen else chess.Board()
            for m in opening:
                board.push(m)
            while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
                mamba_turn = (board.turn == chess.WHITE) == mamba_is_white
                mv = selector.select_move(board) if mamba_turn else opponent.move(board)
                if mv is None or mv not in board.legal_moves:
                    mv = rng.choice(list(board.legal_moves))
                board.push(mv)
            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                score += 0.5; results["draw"] += 1; res_str = "1/2-1/2"
            elif (outcome.winner == chess.WHITE) == mamba_is_white:
                score += 1.0; results["win"] += 1
                res_str = "1-0" if mamba_is_white else "0-1"
            else:
                results["loss"] += 1
                res_str = "0-1" if mamba_is_white else "1-0"
            g += 1
            moves = list(board.move_stack)
            # outcome from Mamba's POV for the human-readable tag
            tag = ("WIN " if (outcome and outcome.winner is not None and
                              (outcome.winner == chess.WHITE) == mamba_is_white)
                   else "DRAW" if (outcome is None or outcome.winner is None) else "LOSS")
            term = (outcome.termination.name if outcome else "MAXPLIES")
            print(f"  game {g}/{games} | mamba={'W' if mamba_is_white else 'B'} | "
                  f"{tag} ({term}) | score {score:.1f} | "
                  f"W/D/L {results['win']}/{results['draw']}/{results['loss']}")
            if print_moves:
                if start_fen:
                    print("      [" + start_fen + "]")
                print("      " + _san_from(start_fen, moves))
            if pgn_f:
                wn = "Mamba" if mamba_is_white else "Stockfish"
                bn = "Stockfish" if mamba_is_white else "Mamba"
                pgn_f.write(_to_pgn(moves, wn, bn, res_str, start_fen=start_fen,
                                    opening_len=len(opening)) + "\n\n")
                pgn_f.flush()
    if pgn_f:
        pgn_f.close()
        print(f"\n  [pgn] all games written to {pgn_path}")
    played = games - done_already
    frac = score / played if played > 0 else 0.0
    print(f"\nScore {score}/{games} ({frac:.1%}) | Elo diff vs opponent ~ "
          f"{elo_diff(frac, games):+.0f}")
    return frac, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="chess_mamba.pt")
    ap.add_argument("--search", default="search_mamba.pt")
    ap.add_argument("--adv", default="advantage_vectors.pt")
    ap.add_argument("--opponent", choices=["stockfish", "self", "random"], default="stockfish")
    ap.add_argument("--opponent-model", default=None, help="for --opponent self")
    ap.add_argument("--backend", choices=["mars", "mcts", "alphabeta"], default="mcts")
    ap.add_argument("--opponent-backend", choices=["mars", "mcts", "alphabeta"], default="mcts",
                    help="search backend of the opponent with --opponent self (e.g. MARS vs MCTS, same net)")
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--sf-depth", type=int, default=6)
    ap.add_argument("--sf-movetime", type=int, default=None)
    ap.add_argument("--sf-skill", type=int, default=None)
    ap.add_argument("--opp-elo", type=int, default=None,
                    help="play Stockfish with UCI_LimitStrength at this Elo (about 1320-3190); "
                         "the engine's implied Elo is opp-elo plus the match Elo difference. "
                         "Overrides --sf-depth/--sf-skill.")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--opening-plies", type=int, default=4,
                    help="random opening length in plies (used only with --no-book)")
    ap.add_argument("--book", default=None,
                    help="opening book file (.epd/.pgn); default: the built-in 20 "
                         "balanced FENs, which avoid lost or out-of-distribution starts")
    ap.add_argument("--no-book", action="store_true",
                    help="use random --opening-plies openings instead of the balanced book "
                         "(not recommended for measurement)")
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--mars-sims", type=int, default=None,
                    help="MARS simulation budget per move, if different from --sims "
                         "(e.g. for equal-wall-clock matches; ab_throughput.py "
                         "measures the speed ratio)")
    ap.add_argument("--k-anchor", type=int, default=8)
    ap.add_argument("--no-quiescence", action="store_true",
                    help="disable MARS leaf quiescence")
    ap.add_argument("--compile-step", action="store_true",
                    help="run the SearchMamba step under CUDA graphs (torch.compile reduce-overhead)")
    ap.add_argument("--no-fast", action="store_true",
                    help="disable the Numba fast-rollout path")
    ap.add_argument("--root-ground", type=float, default=0.5,
                    help="blend weight of root-candidate grounding: the real Eval value "
                         "of each candidate's child, mixed into its rollout Q (0 = off)")
    ap.add_argument("--root-veto", type=float, default=0.25,
                    help="hard veto: drop candidates grounding this far below "
                         "the best before any rollouts (0 = blend only)")
    ap.add_argument("--no-eval-cache", action="store_true",
                    help="disable the cross-move Eval memoization cache "
                         "(on by default; it amortizes the fixed grounding cost)")
    ap.add_argument("--unc-weight", type=float, default=0.0,
                    help="uncertainty-weighted rollout backups: each leaf backs up with weight "
                         "1 - w*uncertainty (0 = off; try 0.5)")
    ap.add_argument("--completed-q", action="store_true",
                    help="Gumbel completed-Q: low-visit candidates lean on their ground value, "
                         "shifting to the rollout mean as visits grow")
    ap.add_argument("--minimax-leaf", type=int, default=0,
                    help="N-ply alpha-beta over forcing moves at rollout leaves "
                         "(0 = off; try 2); slower, as it runs unbatched")
    ap.add_argument("--draw-contempt", type=float, default=0.0,
                    help="penalty on draw-completing moves when not losing, so equal "
                         "positions are played on (0 = off; try 0.05)")
    ap.add_argument("--win-mat-gate", type=int, default=2,
                    help="material lead (pawns) that triggers draw "
                         "avoidance even if the eval underrates it (0 = off)")
    ap.add_argument("--ab-ms", type=int, default=1112,
                    help="alpha-beta wall-clock budget per move in ms. The default "
                         "approximates the MCTS backend's time per move, so the two "
                         "compare at equal time rather than equal nodes or depth.")
    ap.add_argument("--ab-max-depth", type=int, default=64,
                    help="alpha-beta iterative-deepening ceiling (time is the "
                         "real limit; this only caps runaway iterations)")
    ap.add_argument("--ab-no-quiescence", action="store_true",
                    help="disable alpha-beta leaf quiescence (not recommended: "
                         "MARS and MCTS both quiesce, so the comparison becomes unfair)")
    ap.add_argument("--tt-reuse", action="store_true",
                    help="keep the transposition table across moves to warm-start "
                         "rollout values (cleared after irreversible moves and at "
                         "a size cap)")
    ap.add_argument("--soft-depth", type=int, default=0,
                    help="asymmetric rollout depth: quiet lines are leaf-evaluated at "
                         "this ply, forcing lines (check, or a capture on the previous "
                         "ply) run to --depth-cap (0 = off; try 8)")
    ap.add_argument("--depth-cap", type=int, default=12,
                    help="hard rollout depth cap in plies (try 16 with "
                         "--soft-depth 8)")
    ap.add_argument("--q-scale", type=float, default=4.0,
                    help="weight of the value Q in move scoring (score = policy + "
                         "q_scale*Q). The default 4.0 suits damped values of about 0.1; "
                         "a material-decomposition model (train.py --mat-scale) gives "
                         "values about 5x larger, so use about 0.8-1.5 with it")
    ap.add_argument("--batched-det-gumbel", action="store_true",
                    help="zero the root Gumbel noise in the batched search path "
                         "(--det-gumbel affects only the sequential path)")
    ap.add_argument("--av-qinit", action="store_true",
                    help="seed each candidate's Q from the action_value head")
    ap.add_argument("--lcb-c", type=float, default=0.0,
                    help="risk-averse LCB selection: subtract c*std/sqrt(n) of a candidate's "
                         "rollout values (0 = off; try 1.0)")
    ap.add_argument("--det-gumbel", action="store_true",
                    help="deterministic candidate selection without root Gumbel "
                         "noise in the sequential search path (recommended for matches)")
    ap.add_argument("--no-moves", action="store_true",
                    help="suppress the per-game SAN movetext (printed by default)")
    ap.add_argument("--opponent-search", default=None,
                    help="search checkpoint for the opponent side (defaults to --search). "
                         "Use it with --opponent self to play two Search Mamba checkpoints "
                         "against each other.")
    ap.add_argument("--resume-pgn", action="store_true",
                    help="continue a match whose PGN already has games in it, instead "
                         "of overwriting it, so an interrupted run keeps the games it "
                         "had already played")
    ap.add_argument("--save-pgn", default="tournament_games.pgn",
                    help="write all games to this PGN file (load into Lichess to analyze)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # init explicitly so every run prints whether Syzygy loaded
    try:
        from tablebase import init_tablebase
        init_tablebase()
    except Exception as e:
        print(f"[tablebase] unavailable: {e}")

    # The balanced book (default) avoids lost or out-of-distribution starts;
    # each book position is played with both colors.
    if args.no_book:
        book = None
        print("[book] random N-ply openings (measurement not recommended)")
    elif args.book:
        book = load_book(args.book)
        print(f"[book] loaded {len(book)} positions from {args.book}")
    else:
        book = BALANCED_OPENINGS
        print(f"[book] built-in balanced book: {len(book)} positions")

    mars_kwargs = {"sim_budget": args.mars_sims or args.sims,
                   "k_anchor": args.k_anchor, "batched": True,
                   "quiescence": not args.no_quiescence,
                   "compile_step": args.compile_step,
                   "fast_rollouts": not args.no_fast,
                   "root_ground": args.root_ground,
                   "root_ground_veto": args.root_veto,
                   "eval_cache": not args.no_eval_cache,
                   "unc_weight": args.unc_weight,
                   "completed_q": args.completed_q,
                   "minimax_leaf": args.minimax_leaf,
                   "draw_contempt": args.draw_contempt,
                   "win_mat_gate": args.win_mat_gate,
                   "av_qinit": args.av_qinit,
                   "lcb_c": args.lcb_c,
                   "det_gumbel": args.det_gumbel,
                   "q_scale": args.q_scale,
                   "batched_det_gumbel": args.batched_det_gumbel,
                   "tt_reuse": args.tt_reuse,
                   "soft_depth": args.soft_depth,
                   "depth_cap": args.depth_cap}

    ab_kwargs = {"time_budget_ms": args.ab_ms,
                 "max_depth": args.ab_max_depth,
                 "quiescence": not args.ab_no_quiescence}

    selector = build_selector(args.model, device, args.sims, args.search, args.adv,
                              backend=args.backend, mars_kwargs=mars_kwargs,
                              ab_kwargs=ab_kwargs)

    if args.opponent == "stockfish":
        opp = StockfishOpponent(args.stockfish, args.sf_depth, args.sf_movetime,
                                args.sf_skill, uci_elo=args.opp_elo)
    elif args.opponent == "self":
        # the opponent may use its own search checkpoint, for head-to-heads
        # between two Search Mamba checkpoints
        opp_search = args.opponent_search or args.search
        if args.opponent_search:
            print(f"  [ladder] opponent search model: {args.opponent_search}")
        opp_sel = build_selector(args.opponent_model or args.model, device, args.sims,
                                 opp_search, args.adv, backend=args.opponent_backend,
                                 mars_kwargs=mars_kwargs, ab_kwargs=ab_kwargs)
        opp = type("S", (), {"move": lambda self, b: opp_sel.select_move(b),
                             "close": lambda self: None})()
    else:
        opp = type("R", (), {"move": lambda self, b: random.choice(list(b.legal_moves)),
                             "close": lambda self: None})()

    try:
        frac, _ = play_match(selector, opp, games=args.games,
                             opening_plies=args.opening_plies, book=book,
                             print_moves=not args.no_moves, pgn_path=args.save_pgn,
                             resume=args.resume_pgn)
        if args.opponent == "stockfish" and args.opp_elo is not None:
            est = args.opp_elo + elo_diff(frac, args.games)
            print(f"\n>>> Estimated Mamba Elo ~ {est:.0f}  "
                  f"(anchor: Stockfish UCI_Elo {args.opp_elo}, {args.games} games)")
            print("    (rough first read — widen with more games / multiple anchors)")
    finally:
        opp.close()


if __name__ == "__main__":
    main()


"""Syzygy tablebase probing: exact WDL, DTZ and best move for positions with up to 7 pieces."""

import os
import chess
import chess.syzygy

_tablebase = None
_max_men = 0        # largest piece count covered by the files actually on disk

def init_tablebase(path: str = None):
    """Open the Syzygy tables in `path` (.rtbw/.rtbz files); if None, try a few common locations."""
    global _tablebase
    
    if path is None:
        candidates = [
            "./syzygy",
            "../syzygy",
            os.path.expanduser("~/syzygy"),
            "C:/syzygy",
            "/usr/share/chess/syzygy"
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                path = candidate
                break
    
    global _max_men
    if path and os.path.exists(path):
        try:
            _tablebase = chess.syzygy.open_tablebase(path)
            # cap probing at the piece count the files on disk cover ("KRBvK.rtbw" -> 4 men),
            # so positions with more pieces are not probed against tables that don't exist
            wdl = [f for f in os.listdir(path) if f.endswith(".rtbw")]
            dtz = [f for f in os.listdir(path) if f.endswith(".rtbz")]
            _max_men = max((len(f.split(".")[0]) - 1 for f in wdl), default=0)
            print(f"Syzygy tablebase loaded from: {path} "
                  f"({len(wdl)} WDL / {len(dtz)} DTZ files, up to {_max_men} men"
                  + ("; WARNING: no DTZ files - best-move probing degraded"
                     if not dtz else "") + ")")
            return True
        except Exception as e:
            print(f"Failed to load Syzygy tablebase: {e}")
            _tablebase = None
    else:
        print("No Syzygy tablebase found. Endgame probing disabled.")
        _tablebase = None
    
    return False

def is_tablebase_available() -> bool:
    """True if a tablebase is loaded."""
    return _tablebase is not None

def can_probe(board: chess.Board) -> bool:
    """True if the position has few enough pieces (kings included) for the loaded tables."""
    if not is_tablebase_available():
        return False

    piece_count = len(board.piece_map())
    return piece_count <= min(7, _max_men or 7)

def probe_wdl(board: chess.Board) -> int | None:
    """Probe the Win/Draw/Loss result for the side to move.

    Returns:
        2 = Win
        1 = Cursed Win (win but 50-move rule draw)
        0 = Draw
        -1 = Blessed Loss (losing but 50-move rule draw)
        -2 = Loss
        None = Cannot probe
    """
    if not can_probe(board):
        return None
    
    try:
        return _tablebase.probe_wdl(board)
    except chess.syzygy.MissingTableError:
        return None

def probe_dtz(board: chess.Board) -> int | None:
    """Probe the distance to zeroing (plies to the next capture or pawn move, or mate).

    Returns:
        Positive = Win in N plies
        0 = Draw
        Negative = Loss in N plies
        None = Cannot probe
    """
    if not can_probe(board):
        return None
    
    try:
        return _tablebase.probe_dtz(board)
    except chess.syzygy.MissingTableError:
        return None

def get_tablebase_move(board: chess.Board) -> chess.Move | None:
    """Best tablebase move: the fastest progress in a win, a draw otherwise, else the slowest loss.

    Returns None if the position cannot be probed.
    """
    if not can_probe(board):
        return None

    # Picking the smallest child DTZ alone can cycle: in KPvK every king move "keeps the win", so the
    # king can shuffle into a threefold. Among winning moves prefer (1) not repeating a position from
    # the game (the board carries its move stack), (2) zeroing moves (captures, pawn moves),
    # (3) the smallest child DTZ. Then draws, then the slowest loss.
    wins, draws, losses, wdl_wins = [], [], [], []
    for i, move in enumerate(board.legal_moves):
        zero = (board.is_capture(move)
                or board.piece_type_at(move.from_square) == chess.PAWN)
        board.push(move)
        try:
            if board.is_checkmate():
                return move
            rep = board.is_repetition(2)    # child already seen in this game
            try:
                wdl_child = _tablebase.probe_wdl(board)   # opponent perspective
            except Exception:
                wdl_child = None
            if wdl_child is not None and wdl_child <= -1:
                wdl_wins.append((rep, not zero, i, move))
            try:
                dtz = -_tablebase.probe_dtz(board)        # our perspective
            except Exception:
                dtz = None
            if dtz is None:
                continue
            if dtz > 0:
                wins.append((rep, not zero, dtz, i, move))
            elif dtz == 0:
                draws.append((rep, i, move))
            else:
                losses.append((dtz, i, move))             # most negative = slowest
        finally:
            board.pop()

    if wins:
        return min(wins)[4]
    if wdl_wins:
        # DTZ probes failed but WDL still says which moves keep the win
        return min(wdl_wins)[3]
    if draws:
        return min(draws)[2]
    if losses:
        return min(losses)[2]
    return None

def get_tablebase_wdl_probs(board: chess.Board) -> list | None:
    """Tablebase WDL as [P(win), P(draw), P(loss)]; cursed wins and blessed losses count as wins and losses.

    Returns:
        [1.0, 0.0, 0.0] for Win
        [0.0, 1.0, 0.0] for Draw
        [0.0, 0.0, 1.0] for Loss
        None if cannot probe
    """
    wdl = probe_wdl(board)
    
    if wdl is None:
        return None
    
    if wdl >= 1:  # Win or Cursed Win
        return [1.0, 0.0, 0.0]
    elif wdl == 0:  # Draw
        return [0.0, 1.0, 0.0]
    else:  # Loss or Blessed Loss
        return [0.0, 0.0, 1.0]

"""Pick hard positions from Cassini's games against Stockfish, for Stockfish to label.

    python c4_positions.py --pgn DIR [DIR ...] --reserved gm/infra/reserved_openings.json --out POS.json [--per-game 8]
        [--exclude LIST.json ...]

Reads games of Cassini (PGN player name not starting with "sf" / "devre") against Stockfish. Dropped: games whose 16
book plies are one of the reserved openings (8moves_v3 1-100, reserved_openings.json, held out for evaluation
matches), duplicates (same moves), and with --exclude, games starting in an opening from further lists of the same
format (e.g. infra/measure_openings.json = 8moves_v3 101-350, the openings used for measurement matches). Per game,
up to PER_GAME positions after the book (ply >= 17) with >= 7 men, not finished, are sampled without replacement
with weight
  1 + 2 [Stockfish's and Cassini's evals of the position differ by > 1 pawn]  (each engine's last reported eval,
      from its PGN comment, turned to the side to move's view: Cassini's mistakes that Stockfish saw)
    + 2 [the position is in a lost game's loss window: the 24 plies before Stockfish's eval for Cassini first falls
      below -1.5]
Seeded, so every labelling node gets the same list. Output: [{fen, game, ply, src, weight, ours_white, result, plies}]
(plies = the game's length, c4_pack.py's moves-left target).
"""
import argparse, glob, json, os, random, re

import chess
import chess.pgn

EV = re.compile(r"^\s*([+-]?(?:\d+\.\d+|M\d+|\d+))/\d+")


def ev(comment):
    """fastchess move comment '+0.35/20 1.234s' (or '-M5/30 ...') -> pawns for the mover, mates as +-20."""
    m = EV.match(comment or "")
    if not m:
        return None
    s = m.group(1)
    if "M" in s:
        return 20.0 if not s.startswith("-") else -20.0
    return float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", nargs="+", required=True)
    ap.add_argument("--reserved", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-game", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    reserved = {tuple(x) for x in json.load(open(a.reserved))["openings"]}
    assert len(reserved) == 100, len(reserved)
    rng = random.Random(a.seed)
    files = sorted(f for d in a.pgn for f in glob.glob(os.path.join(d, "*.pgn")))
    seen, out = set(), []
    st = dict(games=0, reserved=0, dup=0, no_sf=0, kept_games=0)
    excl = {tuple(x) for f in a.exclude for x in json.load(open(f))["openings"]}
    assert not (excl & reserved)
    if a.exclude:
        st["excluded"] = 0
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as fh:
            while True:
                g = chess.pgn.read_game(fh)
                if g is None:
                    break
                st["games"] += 1
                w, bl = g.headers.get("White", ""), g.headers.get("Black", "")
                is_sf = lambda n: n.startswith("sf") or n.startswith("devre")
                if is_sf(w) == is_sf(bl):
                    st["no_sf"] += 1
                    continue
                ours_white = not is_sf(w)
                nodes = list(g.mainline())
                moves = tuple(n.move.uci() for n in nodes)
                if moves in seen:
                    st["dup"] += 1
                    continue
                seen.add(moves)
                if moves[:16] in reserved:
                    st["reserved"] += 1
                    continue
                if moves[:16] in excl:
                    st["excluded"] += 1
                    continue
                res = g.headers.get("Result", "*")
                ours = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(res)
                if ours is not None and not ours_white:
                    ours = 1.0 - ours
                # evals after each ply, white's view: each engine's own move comment
                b = g.board()
                last_ours = last_sf = None
                rows = []
                drop_at = None
                for ply, n in enumerate(nodes):
                    white_moved = b.turn == chess.WHITE
                    e = ev(n.comment)
                    if e is not None:
                        ew = e if white_moved else -e
                        if white_moved == ours_white:
                            last_ours = ew
                        else:
                            last_sf = ew
                            sf_ours = ew if ours_white else -ew
                            if drop_at is None and sf_ours < -1.5:
                                drop_at = ply
                    b.push(n.move)
                    p = ply + 1                          # position after ply+1 moves
                    if p >= 17 and not b.is_game_over(claim_draw=False) and chess.popcount(b.occupied) >= 7:
                        dis = (last_ours is not None and last_sf is not None and abs(last_ours - last_sf) > 1.0)
                        rows.append([p, b.fen(), dis])
                if not rows:
                    continue
                st["kept_games"] += 1
                lost = ours == 0.0
                wts = [1 + 2 * dis + 2 * (lost and drop_at is not None and drop_at - 24 <= p <= drop_at) for p, _, dis in rows]
                pick = set()
                idx = list(range(len(rows)))
                for _ in range(min(a.per_game, len(rows))):
                    tot = sum(wts[i] for i in idx if i not in pick)
                    r = rng.random() * tot
                    for i in idx:
                        if i in pick:
                            continue
                        r -= wts[i]
                        if r <= 0:
                            pick.add(i)
                            break
                for i in sorted(pick):
                    p, fen, _ = rows[i]
                    out.append({"fen": fen, "game": len(seen) - 1, "ply": p, "src": os.path.basename(path),
                                "weight": wts[i], "ours_white": ours_white, "result": ours, "plies": len(nodes)})
    json.dump(out, open(a.out, "w"))
    st["positions"] = len(out)
    st["weighted"] = sum(x["weight"] > 1 for x in out)
    print("C4 POSITIONS", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()

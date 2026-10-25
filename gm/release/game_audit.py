"""Audit a fastchess PGN of release test games: result for NAME, terminations (time forfeits, illegal moves,
crashes / disconnects), and the per-move nodes / nps fastchess recorded.

    python game_audit.py games.pgn fastchess.log NAME > games.json
"""
import json, re, sys

import chess.pgn


def main():
    pgn, log, name = sys.argv[1:4]
    out = {"games": 0, "w": 0, "d": 0, "l": 0, "terminations": {}, "our_time_losses": 0, "our_illegal": 0,
           "our_moves": 0, "nps_median": None, "secs_per_move_median": None}
    nps, secs = [], []
    with open(pgn, encoding="utf-8", errors="replace") as fh:
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            out["games"] += 1
            white = name in g.headers.get("White", "")
            r = g.headers.get("Result", "*")
            score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(r)
            if score is not None:
                s = score if white else 1.0 - score
                out["w" if s == 1.0 else "l" if s == 0.0 else "d"] += 1
            term = g.headers.get("Termination", "") or "normal"
            out["terminations"][term] = out["terminations"].get(term, 0) + 1
            lost = score is not None and (score if white else 1.0 - score) == 0.0
            if lost and "time" in term.lower():
                out["our_time_losses"] += 1
            if lost and "illegal" in term.lower():
                out["our_illegal"] += 1
            node, ply = g, 0
            fen = g.headers.get("FEN")              # FRC games start from a FEN (its side to move moves first)
            first_white = fen is None or fen.split()[1] == "w"
            while node.variations:
                node = node.variations[0]
                ours = ((ply % 2 == 0) == first_white) == white
                c = node.comment or ""
                m = re.search(r"nps=(\d+)", c)
                t = re.search(r"/\d+ ([\d.]+)s", c)
                if ours and c.strip() != "book":
                    out["our_moves"] += 1
                    if m:
                        nps.append(int(m.group(1)))
                    if t:
                        secs.append(float(t.group(1)))
                ply += 1
    med = lambda x: sorted(x)[len(x) // 2] if x else None
    out["nps_median"], out["secs_per_move_median"] = med(nps), med(secs)
    txt = open(log, encoding="utf-8", errors="replace").read()
    out["log_flags"] = {k: len(re.findall(k, txt, re.I)) for k in ("disconnect", "crash", "illegal", "loses on time",
                                                                    "timeout", "stall", "warning", "error")}
    n = out["w"] + out["d"] + out["l"]
    out["score"] = round((out["w"] + 0.5 * out["d"]) / n, 4) if n else None
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

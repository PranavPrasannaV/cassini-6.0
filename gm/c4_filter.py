"""Drop labelled C4 positions that the measurement openings can reach.

    python c4_filter.py --pgn DIR [DIR ...] --exclude LIST.json [LIST.json ...] --sfl SFL.jsonl [SFL.jsonl ...]
        --out-dir OUT --src TAG --dst TAG

The C4 list (c4pos_c4a.json) was built without --exclude, so its games include Stockfish replays and other games on
the measurement openings (infra/measure_openings.json, 8moves_v3 openings 101-350, used by the Stockfish replays and
test matches); a net trained on it would have seen Stockfish's moves in the lines those matches replay.
The list keeps no game opening, so the filter works by board: every position (16 book plies on) of every game in the
PGN directories whose 16 book plies are in an --exclude list is "tainted" (data/chessbench_map.board_key: pieces, side,
castling, en passant), and a labelled line whose board is tainted is dropped (a transposition from a clean game is
dropped too, on purpose). Each SFL file sfl_SRC_pN.jsonl is written to OUT/sfl_DST_pN.jsonl, kept lines verbatim, so
`c4pack DST` packs the filtered labels unchanged (same "i" indices into the copied position list). Stats on stdout and
in OUT/c4filter_DST.json.
"""
import argparse, glob, json, os, sys

import chess
import chess.pgn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
from chessbench_map import board_key  # noqa: E402


def tainted_boards(dirs, excl, st):
    keys = set()
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "*.pgn")))
    st.update(files=len(files), games=0, excl_games=0)
    for path in files:
        with open(path, encoding="utf-8", errors="replace") as fh:
            while True:
                g = chess.pgn.read_game(fh)
                if g is None:
                    break
                st["games"] += 1
                nodes = list(g.mainline())
                if tuple(n.move.uci() for n in nodes[:16]) not in excl:
                    continue
                st["excl_games"] += 1
                b = g.board()
                for ply, n in enumerate(nodes):
                    b.push(n.move)
                    if ply + 1 >= 16:
                        keys.add(board_key(b.fen()))
    st["tainted_boards"] = len(keys)
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", nargs="+", required=True)
    ap.add_argument("--exclude", nargs="+", required=True)
    ap.add_argument("--sfl", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    excl = {tuple(x) for f in a.exclude for x in json.load(open(f))["openings"]}
    assert excl and all(len(x) == 16 for x in excl)
    st = {"src": a.src, "dst": a.dst, "exclude": [os.path.basename(f) for f in a.exclude], "openings": len(excl)}
    keys = tainted_boards(a.pgn, excl, st)
    st.update(lines=0, kept=0, dropped=0, parts=0)
    for path in sorted(a.sfl):
        name = os.path.basename(path)
        assert name.startswith(f"sfl_{a.src}_p") and name.endswith(".jsonl"), name
        out = os.path.join(a.out_dir, f"sfl_{a.dst}_p" + name[len(f"sfl_{a.src}_p"):])
        with open(path, encoding="utf-8") as fi, open(out, "w", encoding="utf-8", newline="\n") as fo:
            for line in fi:
                st["lines"] += 1
                try:
                    fen = json.loads(line)["fen"]
                except (ValueError, KeyError):
                    fo.write(line); st["kept"] += 1; continue      # c4_pack.py counts it as skipped
                if board_key(fen) in keys:
                    st["dropped"] += 1
                else:
                    fo.write(line); st["kept"] += 1
        st["parts"] += 1
    json.dump(st, open(os.path.join(a.out_dir, f"c4filter_{a.dst}.json"), "w"), indent=1)
    print("C4 FILTER", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()

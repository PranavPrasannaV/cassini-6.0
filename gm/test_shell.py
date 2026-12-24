"""V10 A1 v0 Q-head reply shell checks (CPU, small random model).

    python test_shell.py

1. the shell's values equal a brute-force recomputation: every checked reply's grandchild evaluated directly from its
   board (python-chess terminal rules, then the evaluator on a fresh key), ignoring the tree. Exact (the tree stores the
   same evaluator's Q).
2. a flag extends the search: with a tiny threshold, flagged moves report ext_why "shell" and extra visits; with
   shell_mult 0 nothing is extended.
3. the veto: a vetoed move differs from the most visited root move, is legal, and its search Q is within shell_veto.
(Shell off == the frozen source is test_convert.py check 1.)
"""
import os, random, sys

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import mars_tree  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import FENS, models  # noqa: E402


def brute(e, tree, board):
    """Independent shell values for the same candidates and replies as e._shell_eval."""
    codes_r, nv, wv = tree.root_stats()
    nv = np.asarray(nv, np.float64)
    q = np.asarray(wv, np.float64) / np.maximum(nv, 1e-9)
    order = [int(i) for i in np.argsort(-nv, kind="stable")[:e.shell_k] if nv[i] > 0]
    par, code, expd, term = tree.links()
    par, code, expd = np.asarray(par), np.asarray(code), np.asarray(expd)
    term = np.frombuffer(term, np.uint8) if isinstance(term, (bytes, bytearray)) else np.asarray(term)
    kid = {int(code[k]): int(k) for k in np.nonzero(par == 0)[0]}
    out = []
    for i in order:
        c = kid.get(int(codes_r[i]))
        if c is None or term[c] or not expd[c]:
            out.append((i, float(q[i]), float(q[i])))
            continue
        rc, _, rq0, rn, rw = (np.asarray(x) for x in tree.node_edges(c))
        pick = [int(x) for x in np.argsort(-rq0, kind="stable")[:e.shell_m]]
        if rn.max() > 0 and int(np.argmax(rn)) not in pick:
            pick.append(int(np.argmax(rn)))
        vals = []
        for p in pick:
            b = board.copy(stack=False)
            b.push(chess.Move.from_uci(mars_tree._uci(int(codes_r[i]))))
            b.push(chess.Move.from_uci(mars_tree._uci(int(rc[p]))))
            if b.is_checkmate():
                vals.append(-1.0); continue
            if b.is_stalemate() or b.is_insufficient_material():
                vals.append(0.0); continue
            t = mars_tree.gmcore.Tree(b.fen(), None)
            lg = np.asarray(t.root_legal(), np.int64)
            k = np.frombuffer(t.root_key(), np.uint8).reshape(1, 35).copy()
            _, qv, _, _ = e._anchor_q0(k, lg, np.array([len(lg)]), np.array([b.is_check()], np.uint8))
            vals.append(float(np.max(qv)))
        out.append((i, float(q[i]), min(vals)))
    return out


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    base = dict(syzygy=None, batch=64, graphs=False)

    # 1. shell values == brute force (no extension, no veto: shell_mult 0)
    n_checked = 0
    for f in FENS:
        b = chess.Board(f)
        e = PuctRS(teacher, dev, **base, shell=0.05, shell_mult=0.0)
        _, info = e.search(b.copy(), sims=600)
        if "nodes" not in info:                 # mate in one / single move / tablebase: no tree
            continue
        e._shell_board = b.copy()
        sh = e._shell_eval(e.last_tree)
        if sh is None:
            continue
        bf = brute(e, e.last_tree, b)
        got = [(c[0], c[1], c[2]) for c in sh["cands"]]
        assert [x[0] for x in got] == [x[0] for x in bf], (got, bf)
        for (i, q1, s1), (_, q2, s2) in zip(got, bf):
            assert abs(q1 - q2) < 1e-9 and abs(s1 - s2) < 1e-5, (f, i, s1, s2)
        n_checked += len(got)
    assert n_checked >= 6, n_checked
    print(f"1. shell values == brute force on {n_checked} candidate moves")

    # 2a. the flag rule on synthetic candidates (root index, search Q, shell value, reply)
    e = PuctRS(teacher, dev, **base, shell=0.1)
    f, gap, alts = e._shell_flag({"cands": [(0, 0.20, 0.05, 1), (1, 0.18, 0.15, 2), (2, 0.10, 0.12, 3)]})
    assert f and abs(gap - 0.15) < 1e-12 and [c[0] for c in alts] == [1, 2]       # best shell first
    f, gap, alts = e._shell_flag({"cands": [(0, 0.20, 0.05, 1), (1, 0.18, 0.02, 2)]})
    assert not f and alts == []                     # every alternative is flagged too: no flag
    f, _, _ = e._shell_flag({"cands": [(0, 0.20, 0.12, 1), (1, 0.18, 0.15, 2)]})
    assert not f                                    # gap 0.08 < 0.1
    print("2a. flag rule: gap >= delta with an unflagged alternative; alternatives sorted by shell")

    # 2. flags extend; shell_mult 0 never does (a random net has no real refutations: the flag is forced, the real
    #    shell values are still computed and reported)
    def forced(eng):
        real = eng._shell_flag
        eng._shell_flag = lambda sh: (True, real(sh)[1], sorted(sh["cands"][1:], key=lambda c: -c[2]))
        return eng
    def game(eng, plies, sims, seed):
        rng = random.Random(seed)
        b, out = chess.Board(), []
        for _ in range(plies):
            if b.is_game_over():
                break
            mv, info = eng.search(b.copy(), sims=sims)
            assert mv in b.legal_moves
            out.append((mv, dict(info), eng))
            b.push(mv)
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        return out
    r = game(forced(PuctRS(teacher, dev, **base, shell=0.1, shell_mult=1.0)), 10, 300, seed=3)
    fl = [x[1].get("shell", {}).get("flag", 0) for x in r]
    ex = [("shell" in x[1].get("ext_why", "")) for x in r]
    assert any(fl), fl
    assert all((not f) or (w and r[k][1].get("ext_sims", 0) > 0) for k, (f, w) in enumerate(zip(fl, ex))), (fl, ex)
    r0 = game(forced(PuctRS(teacher, dev, **base, shell=0.1, shell_mult=0.0)), 10, 300, seed=3)
    assert not any("ext_why" in x[1] for x in r0)
    print(f"2. flags {fl} -> extensions {[int(w) for w in ex]} (each flagged move extended); shell_mult 0: none")

    # 3. veto
    n_veto = 0
    for seed in (5, 6, 7):
        e = forced(PuctRS(teacher, dev, **base, shell=0.1, shell_mult=0.0, shell_veto=1.0))
        rng = random.Random(seed)
        b = chess.Board()
        for _ in range(8):
            if b.is_game_over():
                break
            mv, info = e.search(b.copy(), sims=300)
            assert mv in b.legal_moves
            codes_r, nv, wv = e.last_tree.root_stats()
            top = int(np.argmax(np.asarray(nv)))
            top_mv = chess.Move.from_uci(mars_tree._uci(int(codes_r[top])))
            if info.get("shell", {}).get("veto"):
                n_veto += 1
                assert mv != top_mv, "a veto must change the move"
                k = [mars_tree._uci(int(c)) for c in codes_r].index(mv.uci())
                qn = np.asarray(wv, np.float64) / np.maximum(np.asarray(nv, np.float64), 1e-9)
                assert qn[k] >= qn[top] - 1.0 - 1e-9 and abs(info["value"] - qn[k]) < 1e-6
            else:
                assert mv == top_mv
            b.push(mv)
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
    assert n_veto >= 1, "the veto never fired with a tiny threshold"
    print(f"3. veto fired {n_veto} times: each changed the move to a legal alternative, reported value = its Q")
    print("all shell checks passed")


if __name__ == "__main__":
    main()

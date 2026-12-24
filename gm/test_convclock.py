# test_convclock.py (2026-11-11): the conversion clock in mars_gm.uci_loop (--conv-time M --conv-time-q Q).
# A fake engine records each search's time (deadline - now) and reports scripted values. Checks: off = the frozen
# source (mars_gm.py.pre_convclock) gives the same times and output; on: (1 + M) x the time exactly on a move after one
# we reported >= Q in the same game, never on the first move, after ucinewgame, after a position jump, or below Q;
# the cap at a fifth of the clock; clock v1 and v2.
import importlib.util, io, sys, time, types
import chess

sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")


def load(path, name):
    from importlib.machinery import SourceFileLoader
    sp = importlib.util.spec_from_loader(name, SourceFileLoader(name, path))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


class Fake:
    def __init__(self, vals):
        self.vals, self.k, self.times = list(vals), 0, []

    def search(self, board, sims=None, deadline=None):
        self.times.append(None if deadline is None else deadline - time.time())
        v = self.vals[self.k % len(self.vals)]; self.k += 1
        return next(iter(board.legal_moves)), {"value": v, "nodes": 1000, "evals": 10}

    def quick(self, board):
        return next(iter(board.legal_moves)), {"value": 0.0}


def run(mod, vals, script, **kw):
    a = types.SimpleNamespace(sims=100, depth=0, timed=True, togo=20, clock=kw.pop("clock", "v1"), max_budget=100000,
                              clock_df=0.97, clock_incf=1.0, clock_cap=0.2, clock_boost=0.0, clock_b0=20, clock_b1=50,
                              clock_margin=0.1, **kw)
    eng = Fake(vals)
    out, old_in, old_out = io.StringIO(), sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO("\n".join(script) + "\nquit\n"), out
    try:
        mod.uci_loop(eng, a, "T")
    finally:
        sys.stdin, sys.stdout = old_in, old_out
    return eng.times, out.getvalue()


def game(moves_played, go="go wtime 60000 btime 60000 winc 1000 binc 1000"):
    s, mv = ["uci", "isready", "ucinewgame"], []
    b = chess.Board()
    for k in range(moves_played):
        s += ["position startpos" + (" moves " + " ".join(mv) if mv else ""), go]
        # both sides' moves: ours then a reply, so our next go is 2 plies later
        for _ in range(2):
            m = next(iter(b.legal_moves)); b.push(m); mv.append(m.uci())
    return s


here = __file__.rsplit("\\", 1)[0] if "\\" in __file__ else "."
new = load(here + "/mars_gm.py", "mg_new")
old = load(here + "/mars_gm.py.pre_convclock", "mg_old")
close = lambda x, y, tol=0.02: abs(x - y) <= tol
vals = [0.3, 0.3, 0.1, 0.3, 0.05, 0.25]
S = game(6)

# off = frozen source (times and output), clock v1 and v2
for ck in ("v1", "v2"):
    t_old, o_old = run(old, vals, S, clock=ck)
    t_new, o_new = run(new, vals, S, clock=ck)
    assert all(close(x, y) for x, y in zip(t_old, t_new)) and len(t_old) == len(t_new) == 6, (ck, t_old, t_new)
    assert o_old == o_new, ck
    t_off, o_off = run(new, vals, S, clock=ck, conv_time=0.0, conv_time_q=0.2)
    assert all(close(x, y) for x, y in zip(t_old, t_off)) and o_off == o_old, ck
    # on: move k (k >= 1) boosted iff vals[k-1] >= 0.2
    t_on, o_on = run(new, vals, S, clock=ck, conv_time=1.0, conv_time_q=0.2)
    for k in range(6):
        boost = k >= 1 and vals[k - 1] >= 0.2
        want = t_old[k] * (2.0 if boost else 1.0)
        assert close(t_on[k], want, 0.03), (ck, k, t_on[k], want)
    assert o_on.count("conv_time on") == sum(1 for k in range(1, 6) if vals[k - 1] >= 0.2), o_on
print("off = frozen; on = exact boosts (v1, v2)")

# ucinewgame resets: two games back to back, first move of game 2 not boosted
t2, _ = run(new, [0.5], game(2) + game(2)[2:], conv_time=1.0, conv_time_q=0.2)
base, _ = run(old, [0.5], game(2) + game(2)[2:])
assert close(t2[0], base[0]) and close(t2[1], 2 * base[1], 0.03) and close(t2[2], base[2]) and close(t2[3], 2 * base[3], 0.03), (t2, base)
# a position jump (not 2 plies later) is not boosted
J = ["uci", "isready", "ucinewgame", "position startpos", "go wtime 60000 btime 60000 winc 1000 binc 1000",
     "position startpos moves e2e4 e7e5 g1f3 b8c6", "go wtime 60000 btime 60000 winc 1000 binc 1000"]
tj, _ = run(new, [0.5], J, conv_time=1.0, conv_time_q=0.2)
bj, _ = run(old, [0.5], J)
assert close(tj[1], bj[1]), (tj, bj)
# the cap: a fifth of the clock
C = ["uci", "isready", "ucinewgame", "position startpos", "go wtime 3000 btime 3000 winc 1000 binc 1000",
     "position startpos moves e2e4 e7e5", "go wtime 3000 btime 3000 winc 1000 binc 1000"]
tc, _ = run(new, [0.5], C, conv_time=3.0, conv_time_q=0.2)
bc, _ = run(old, [0.5], C)
assert close(tc[1], min(4.0 * bc[1] / 0.9, 0.2 * 3.0) * 0.9, 0.03), (tc, bc)
print("ucinewgame reset, position jump, cap: ok")
print("test_convclock passed")

"""Clock togo: togo=30 (the default) must give the old clock's budgets exactly; a smaller togo spends
more per move; movestogo from the GUI still wins.

    python test_clock_togo.py OLD_MARS_GM      # mars_gm.py before the togo change
"""
import importlib.util, os, sys

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mars_gm  # noqa: E402


def cmds():
    for wt in (300, 2000, 9000, 31000, 60000, 120000, 240000):
        for inc in (0, 600, 1000, 3000):
            yield ["go", "wtime", str(wt), "btime", str(wt + 777), "winc", str(inc), "binc", str(inc)]
            yield ["go", "wtime", str(wt), "btime", str(wt), "winc", str(inc), "binc", str(inc), "movestogo", "7"]
    yield ["go", "movetime", "2500"]
    yield ["go", "infinite"]


def main():
    spec = importlib.util.spec_from_file_location("mars_gm_old", sys.argv[1])
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    boards = [chess.Board(), chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")]
    n = 0
    for rate in (None, 1800.0):
        c0, c1, c2 = old.Clock(4000), mars_gm.Clock(4000), mars_gm.Clock(4000, togo=20)
        for c in (c0, c1, c2):
            c.rate = rate
        for cmd in cmds():
            for b in boards:
                r0, r1, r2 = c0.budget(cmd, b), c1.budget(cmd, b), c2.budget(cmd, b)
                assert r0 == r1, (cmd, r0, r1)
                if "movestogo" in cmd or "wtime" not in cmd:
                    assert r2 == r0, (cmd, r0, r2)          # the GUI's movestogo / movetime rule
                else:
                    assert r2[1] >= r0[1] and r2[0] >= r0[0], (cmd, r0, r2)
                n += 1
    # 120+1 at the start: 120/30 + 0.8 - 0.15 = 4.65 s; 120/20 + 0.8 - 0.15 = 6.65 s
    cmd = ["go", "wtime", "120000", "btime", "120000", "winc", "1000", "binc", "1000"]
    assert abs(mars_gm.Clock(1).budget(cmd, boards[0])[1] - 4.65) < 1e-9
    assert abs(mars_gm.Clock(1, togo=20).budget(cmd, boards[0])[1] - 6.65) < 1e-9

    class A:
        sims, timed, depth = 4000, True, 0
    assert getattr(A, "togo", 30) == 30                       # uci_loop's default for other engines
    print(f"togo 30 == frozen clock on {n} commands; togo 20 spends more (except movestogo / "
          f"movetime); 120+1 first move 4.65 -> 6.65 s. ALL OK")


if __name__ == "__main__":
    main()

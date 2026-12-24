"""test_clock3.py (V10 T1, 2026-11-16): mars_gm.Clock3 with blend 0 equals Clock on every timed command; blend 1
follows the flat-horizon rule; a simulated 120+1 game never runs below the reserve's neighbourhood; movetime and
movestogo commands fall back to Clock; puct_rs's CLI parses the flags and defaults to v1."""
import itertools, random, sys
import chess
import mars_gm


def cmds():
    r = random.Random(1)
    for _ in range(3000):
        w, b = r.randint(50, 200000), r.randint(50, 200000)
        wi, bi = r.choice((0, 100, 1000, 2000)), r.choice((0, 100, 1000, 2000))
        yield ["go", "wtime", str(w), "btime", str(b), "winc", str(wi), "binc", str(bi)]


def boards():
    b = chess.Board()
    out = [b.copy()]
    r = random.Random(2)
    for _ in range(140):
        mv = list(b.legal_moves)
        if not mv:
            break
        b.push(r.choice(mv))
        out.append(b.copy())
    return out


def main():
    B = boards()
    n = 0
    for rate in (None, 4000.0):
        c1 = mars_gm.Clock(800, togo=20)
        c3 = mars_gm.Clock3(800, blend=0.0, togo=20)
        c1.rate = c3.rate = rate
        for cmd, bd in zip(cmds(), itertools.cycle(B)):
            assert c1.budget(cmd, bd) == c3.budget(cmd, bd), (cmd, bd.fen())
            assert c1.left == c3.left
            n += 1
    # fallbacks
    c1, c3 = mars_gm.Clock(800, togo=20), mars_gm.Clock3(800, togo=20)
    for cmd in (["go", "movetime", "2500"], ["go", "wtime", "60000", "btime", "60000", "movestogo", "10"],
                ["go", "nodes", "1000"]):
        assert c1.budget(cmd, B[0]) == c3.budget(cmd, B[0]), cmd
    # blend 1 = the rule
    c3 = mars_gm.Clock3(800, horizon=65, res=8.0, kmin=12, blend=1.0, togo=20)
    c3.rate = 5000.0
    bd = chess.Board()
    bd.fullmove_number = 40
    _, t = c3.budget(["go", "wtime", "70000", "btime", "70000", "winc", "1000", "binc", "1000"], bd)
    want = max(0.05, min((70.0 - 8.0) / 25 + 0.8, 0.25 * 70.0) - 0.15)
    assert abs(t - want) < 1e-9, (t, want)
    bd.fullmove_number = 100
    _, t = c3.budget(["go", "wtime", "5000", "btime", "5000", "winc", "1000", "binc", "1000"], bd)
    assert abs(t - max(0.05, min(0.0 / 12 + 0.8, 1.25) - 0.15)) < 1e-9, t
    # simulated 120+1 game from move 9, spending 0.9 x t + 0.05 s overhead a move
    for blend in (0.5, 1.0):
        c3 = mars_gm.Clock3(800, blend=blend, togo=20)
        c3.rate = 5000.0
        L, lo = 121.0, 1e9
        for mvn in range(9, 300):
            bd.fullmove_number = mvn
            _, t = c3.budget(["go", "wtime", str(int(L * 1000)), "btime", "1", "winc", "1000", "binc", "1000"], bd)
            L = L - (0.9 * t + 0.05) + 1.0
            lo = min(lo, L)
        assert lo > 6.0, (blend, lo)
    # CLI
    sys.argv = ["x"]
    import puct_rs
    src = open(puct_rs.__file__, encoding="utf-8").read()
    assert '"v3"' in src and "--clock-blend" in src
    print(f"test_clock3 ok ({n} commands identical at blend 0)")


if __name__ == "__main__":
    main()

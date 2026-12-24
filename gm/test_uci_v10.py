"""V10 UCI smoke test (CPU, small random model in place of the checkpoint): puct_rs.py's own main() and UCI loop play
timed moves with the shell (A1) and conversion mode (C1) on, and with every V10 option off; the shell's extension is
capped by the clock (ext_cap set).

    python test_uci_v10.py
"""
import io, os, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
import puct_rs  # noqa: E402
from test_marsT_v2 import models  # noqa: E402


def run(flags, cmds):
    teacher, _ = models()
    puct_rs.load = lambda path, device: teacher            # the random model stands in for --ckpt
    made = {}
    real = puct_rs.PuctRS

    class Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made["eng"] = self
    puct_rs.PuctRS = Spy
    sys.argv = ["puct_rs.py", "--ckpt", "x", "--device", "cpu", "--eager", "--timed"] + flags
    sys.stdin = io.StringIO("\n".join(cmds) + "\n")
    out = io.StringIO()
    old_out = sys.stdout
    sys.stdout = out
    try:
        puct_rs.main()
    finally:
        sys.stdout = old_out
        puct_rs.PuctRS = real
    return out.getvalue(), made.get("eng")


def main():
    cmds = ["uci", "isready", "ucinewgame",
            "position startpos", "go wtime 30000 btime 30000 winc 300 binc 300",
            "position startpos moves e2e4 e7e5", "go wtime 29000 btime 29500 winc 300 binc 300",
            "position startpos moves e2e4 e7e5 g1f3 b8c6", "go wtime 28000 btime 29000 winc 300 binc 300",
            "quit"]
    for name, flags in (("off", []),
                        ("shell+convert", ["--shell", "0.1", "--shell-veto", "0.03", "--convert", "0.05",
                                           "--conv-contempt", "0.15"])):
        txt, eng = run(flags, cmds)
        moves = [ln.split()[1] for ln in txt.splitlines() if ln.startswith("bestmove")]
        assert len(moves) == 3, txt[-2000:]
        if name == "off":
            assert eng.ext_cap is None and not eng.shell and not eng.convert
        else:
            assert eng.shell == 0.1 and eng.convert == 0.05 and eng.ext_cap is not None, eng.ext_cap
        print(f"{name}: 3 timed moves {moves}, ext_cap {'set' if eng.ext_cap else 'unset'}")
    print("UCI smoke OK")


if __name__ == "__main__":
    main()

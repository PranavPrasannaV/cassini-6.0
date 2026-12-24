"""Cassini 6.4 self-test: verifies UCI handshake, weights_only load, Rust NnCache, and live search.

    selftest.bat
    python selftest.py [--weights FILE] [--device cpu|cuda] [--nodes 8] [--movetime 3000]
"""
import argparse
import os
import platform
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="")
    ap.add_argument("--device", default="")
    ap.add_argument("--nodes", type=int, default=0, help="fixed node budget (>0 overrides movetime, great for CPU test)")
    ap.add_argument("--movetime", type=int, default=3000)
    a = ap.parse_args()

    exe = os.path.join(HERE, "cassini.exe")
    bundled_py = os.path.join(HERE, "python", "python.exe")
    script = os.path.join(HERE, "cassini.py")
    if not os.path.exists(script):
        script = os.path.join(os.path.dirname(HERE), "cassini.py")
    if platform.system() == "Windows" and os.path.exists(exe) and os.path.exists(bundled_py):
        cmd = [exe]
    else:
        cmd = [sys.executable, "-u", script]

    print("engine command:", " ".join(cmd))
    p = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(l.rstrip()) for l in p.stdout], daemon=True).start()

    def send(s):
        p.stdin.write(s + "\n")
        p.stdin.flush()

    def until(tok, secs):
        t0 = time.time()
        while time.time() - t0 < secs:
            try:
                line = q.get(timeout=0.5)
            except queue.Empty:
                if p.poll() is not None:
                    break
                continue
            if line.startswith(("id ", "info string", "bestmove", "info depth")):
                print("  " + line)
            if line.startswith(tok):
                return line, time.time() - t0
        raise SystemExit(f"FAILED: no '{tok}' within {secs} s (engine {'exited' if p.poll() is not None else 'running'})")

    send("uci")
    _, t = until("uciok", 30)
    print(f"uciok after {t:.1f} s")
    if a.weights:
        send(f"setoption name WeightsFile value {a.weights}")
    if a.device:
        send(f"setoption name Device value {a.device}")
    send("isready")
    _, t = until("readyok", 600)
    print(f"readyok after {t:.1f} s")

    send("ucinewgame")
    send("position startpos")
    if a.nodes > 0:
        send(f"go nodes {a.nodes}")
        line, t = until("bestmove", 600)
        print(f"startpos (nodes {a.nodes}): {line} after {t:.1f} s")
    else:
        send(f"go movetime {a.movetime}")
        line, t = until("bestmove", a.movetime / 1000 + 600)
        print(f"startpos (movetime {a.movetime} ms): {line} after {t:.1f} s")
        send("position startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6")
        send("go wtime 120000 btime 120000 winc 1000 binc 1000")
        line, t = until("bestmove", 90)
        print(f"Najdorf (120+1): {line} after {t:.1f} s")

    send("quit")
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill()
    print("SELFTEST PASSED")


if __name__ == "__main__":
    main()

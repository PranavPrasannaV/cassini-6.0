"""Cassini 6.4: the UCI entry of the released engine (v8p4c + v14f1 + cmkern_v7.ptx + core_rs v12).

Search preset: exact v14f1 / v11s10 configuration:
  - 191M all-attention transformer (v8p4c, 15 layers x d=1024, 32 heads, smolgen + line-of-sight bias,
    NLA + QK-Norm, 8-ply history + repetition embedding, WDL value head)
  - PrunedFastV7 forward (CM_FAST_V7): runs only trunk + policy + WDL head
  - Precompiled PTX fused kernels (cmkern_v7.ptx) on Windows CUDA inside CUDA graphs (zero Triton,
    zero C++ compiler needed on RTX 4080 / 30xx / 40xx / 50xx)
  - Rust tree core + Rust-resident 1M-entry NnCache (CM_RUST_CACHE=1)
  - Clock v2 (togo=7), smart stop (1.33), disagreement/drop extensions (0.05/0.08, mult 1.0),
    leaf=wdl, q0=fpu (0.33), smooth live dynamic draw contempt (0.00,0.25,-0.15,0.15),
    Stockfish repetition rule (rep=2), MCTS-Solver exact proven bounds (proven=True),
    opponent policy flattening (popp=1.5), in-tree 5-man Syzygy when SyzygyPath is set.

    python cassini.py            # speaks UCI on stdin / stdout
"""
import math
import os
import platform
import queue
import sys
import threading
import time
import traceback
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src", "gm") if os.path.isdir(os.path.join(HERE, "src", "gm")) else os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SRC, "data"))
sys.path.insert(0, SRC)

NAME, VERSION, AUTHOR = "Cassini", "6.4", "pranavprasannav"
WEIGHTS = os.path.join(HERE, "weights", "cassini-6.4.pt")

# Verified v14f1 / v11s10 search defaults (env overrides available for testing)
SIMS = int(os.environ.get("CM_SIMS", 4000))
BATCH = int(os.environ.get("CM_BATCH", 64))
CPUCT = float(os.environ.get("CM_CPUCT", 1.8))
TOGO = int(os.environ.get("CM_TOGO", 7))
SMART = float(os.environ.get("CM_SMART", 1.33))
EXT_DIS = float(os.environ.get("CM_EXT_DIS", 0.05))
EXT_DROP = float(os.environ.get("CM_EXT_DROP", 0.08))
EXT_MULT = float(os.environ.get("CM_EXT_MULT", 1.0))
NNCACHE = int(os.environ.get("CM_NNCACHE", 1000000))
SEL_MULT = float(os.environ.get("CM_SEL_MULT", 4.0))
TB_TREE = int(os.environ.get("CM_TB_TREE", 5))
FPU = float(os.environ.get("CM_FPU", 0.33))
PTEMP = float(os.environ.get("CM_PTEMP", 1.0))
CONTEMPT_DYN = os.environ.get("CM_CONTEMPT_DYN", "0.00,0.25,-0.15,0.15")
REP = int(os.environ.get("CM_REP", 2))
POPP = float(os.environ.get("CM_POPP", 1.5))
EARLY_READY = float(os.environ.get("CM_EARLY_READY", 5))

_out = threading.Lock()


def say(*lines):
    with _out:
        for s in lines:
            sys.stdout.write(s + "\n")
        sys.stdout.flush()


class Deadline:
    """Search deadline that also trips immediately on UCI stop."""

    def __init__(self, t):
        self.t, self.stop = float(t), threading.Event()

    def __bool__(self):
        return True

    def __lt__(self, now):
        return self.stop.is_set() or now > self.t

    def __gt__(self, now):
        return not self.stop.is_set() and self.t > now


def stdin_lines():
    """Read stdin line-by-line without blocking handle 0 on Windows pipes."""
    if platform.system() == "Windows":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.PeekNamedPipe.argtypes = [
            wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
            ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        k32.GetFileType.argtypes = [wintypes.HANDLE]
        h = wintypes.HANDLE(msvcrt.get_osfhandle(0))
        if k32.GetFileType(h) == 3:  # FILE_TYPE_PIPE
            avail, buf = wintypes.DWORD(), b""
            while k32.PeekNamedPipe(h, None, 0, None, ctypes.byref(avail), None):
                if not avail.value:
                    time.sleep(0.002)
                    continue
                buf += os.read(0, avail.value)
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield line.decode("utf-8", "replace")
            if buf:
                yield buf.decode("utf-8", "replace")
            return
    for raw in sys.stdin:
        yield raw


def has_triton():
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


def load_net(path, device):
    """Load release weights (tensors-only, weights_only=True) or a full checkpoint."""
    import torch
    from model import GMConfig, MambaGM

    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GMConfig(**{**ck["cfg"], "use_triton_scan": False, "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), sum(p.numel() for p in m.parameters())


class Engine:
    def __init__(self):
        self.opt = {
            "WeightsFile": WEIGHTS,
            "SyzygyPath": "",
            "Device": "auto",
            "MoveOverhead": 0,
            "CUDAGraphs": True,
            "Compile": False,
            "UCI_Chess960": False,
            "Precision": "auto",
            "FusedKernels": True,
            "ContemptMode": "dynamic",
        }
        self.eng = self.clock = None
        self.board = None
        self.searching = None
        self.last_cp = None
        self.q = queue.Queue()
        self.loading = False
        self.go_at = None

    def uci(self):
        say(
            f"id name {NAME} {VERSION}",
            f"id author {AUTHOR}",
            f"option name WeightsFile type string default {WEIGHTS}",
            "option name SyzygyPath type string default <empty>",
            "option name Device type string default auto",
            "option name MoveOverhead type spin default 0 min 0 max 5000",
            "option name CUDAGraphs type check default true",
            "option name Compile type check default false",
            "option name UCI_Chess960 type check default false",
            "option name Precision type combo default auto var auto var fp16acc var bf16 var fp16",
            "option name FusedKernels type check default true",
            "option name ContemptMode type combo default dynamic var dynamic var off",
            "uciok",
        )

    def setoption(self, words):
        try:
            i = words.index("name")
        except ValueError:
            return
        j = words.index("value") if "value" in words else len(words)
        name, val = " ".join(words[i + 1:j]), " ".join(words[j + 1:])
        key = next((k for k in self.opt if k.lower() == name.lower()), None)
        if key is None:
            return
        if self.eng is not None and key in (
            "WeightsFile", "Device", "CUDAGraphs", "Compile", "SyzygyPath",
            "Precision", "FusedKernels", "ContemptMode",
        ):
            say(f"info string {key} changes after start-up need an engine restart; ignored")
            return
        if isinstance(self.opt[key], bool):
            self.opt[key] = val.strip().lower() in ("true", "1", "on", "yes")
            if key == "UCI_Chess960":
                self.set960()
        elif isinstance(self.opt[key], int):
            try:
                self.opt[key] = max(0, min(5000, int(val)))
            except ValueError:
                pass
        elif key == "Precision":
            v = val.strip().lower()
            self.opt[key] = v if v in ("auto", "fp16acc", "bf16", "fp16") else "auto"
        elif key == "ContemptMode":
            v = val.strip().lower()
            self.opt[key] = v if v in ("dynamic", "off") else "dynamic"
        else:
            self.opt[key] = "" if val.strip() in ("", "<empty>") else val.strip()

    def start(self):
        if self.eng is not None:
            return
        import chess
        import torch

        dev = self.opt["Device"].strip().lower()
        if dev in ("", "auto"):
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(dev)

        compile_mode = "default" if (self.opt["Compile"] and device.type == "cuda" and has_triton()) else ""
        graphs = bool(self.opt["CUDAGraphs"]) and device.type == "cuda"
        use_ptx = bool(self.opt["FusedKernels"]) and device.type == "cuda" and not compile_mode

        if device.type == "cuda":
            cc = torch.cuda.get_device_capability(device)
            say(f"info string GPU {torch.cuda.get_device_name(device)} (compute capability {cc[0]}.{cc[1]})")
            prec = self.opt["Precision"]
            if prec not in ("fp16acc", "bf16", "fp16"):
                if cc >= (8, 0):
                    prec = "fp16acc" if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation") else "bf16"
                else:
                    prec = "fp16"
            if prec == "fp16acc" and not hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                say("info string WARNING: this torch lacks allow_fp16_accumulation; using fp16")
                prec = "fp16"
            if prec == "bf16" and cc < (8, 0):
                say("info string WARNING: bf16 on pre-Ampere GPUs is emulated and slow; Precision fp16 is faster")
            if use_ptx and prec in ("fp16acc", "bf16"):
                fast_mode = f"{prec}_ptx"
            else:
                fast_mode = prec
        else:
            prec = "fp32"
            fast_mode = "fp32"
            say("info string WARNING: no CUDA GPU in use; CPU fallback works for testing but is far too slow for real games")

        os.environ["CM_FAST_V7"] = fast_mode

        import mars_tree
        has_rcache = hasattr(mars_tree.gmcore, "NnCache")
        if has_rcache and not self.c960 and NNCACHE > 0:
            os.environ["CM_RUST_CACHE"] = "1"
        else:
            os.environ["CM_RUST_CACHE"] = "0"

        syz = self.opt["SyzygyPath"]
        syz_dir = next((p for p in syz.replace(";", os.pathsep).split(os.pathsep) if p and os.path.isdir(p)), None)
        t0 = time.time()
        model, npar = load_net(self.opt["WeightsFile"], device)

        tbt, tb_note = (TB_TREE if syz_dir else 0), ""
        if tbt:
            try:
                _, mp = mars_tree.gmcore.syzygy_open(syz_dir)
                tbt = min(tbt, int(mp))
                tb_note = f" (in-tree up to {tbt} pieces)" if tbt else " (root only: no tables found)"
            except Exception as e:
                say(f"info string Syzygy in-tree probes off ({type(e).__name__}: {e}); root probes only")
                tbt = 0

        from puct_rs import PuctRS
        from mars_gm import Clock2

        cdyn = CONTEMPT_DYN if self.opt["ContemptMode"] == "dynamic" else ""
        compile_buckets = (8, 16, 24, 32, 48, 64) if compile_mode else ()

        def _make_eng(use_graphs, use_compile):
            return PuctRS(
                model,
                device,
                sims=SIMS,
                batch=BATCH,
                cpuct=CPUCT,
                syzygy=syz_dir,
                graphs=use_graphs,
                leaf="wdl",
                reuse=True,
                smart=SMART,
                compile=use_compile,
                compile_buckets=compile_buckets if use_compile else (),
                ptemp=PTEMP,
                tb_tree=tbt,
                nncache=NNCACHE,
                ext_dis=EXT_DIS,
                ext_drop=EXT_DROP,
                ext_mult=EXT_MULT,
                q0="fpu",
                fpu=FPU,
                rep=REP,
                popp=POPP,
                proven=True,
                contempt_dyn=cdyn,
                hist_cache_k=0,
                sel_mult=SEL_MULT,
            )

        self.eng = _make_eng(graphs, compile_mode)
        if device.type == "cuda":
            try:
                self.eng.warmup()
            except Exception as e:
                if not graphs:
                    raise
                say(f"info string CUDA graph capture failed ({type(e).__name__}: {e}); retrying without graphs")
                self.eng = _make_eng(False, "")
                self.eng.warmup()
                graphs = False
        else:
            # Fast 1-eval warmup on CPU so self-tests do not hang for minutes
            self.eng.search(chess.Board(), sims=1)

        self.clock = Clock2(SIMS, togo=TOGO)
        self.set960()
        self.board = self.board or chess.Board(chess960=self.c960)
        ptx_active = bool(getattr(getattr(self.eng, "ev", None), "model", None) and getattr(self.eng.ev.model, "use_ptx", False))
        rc_active = getattr(self.eng, "_rcache", None) is not None
        say(
            f"info string {NAME} {VERSION}: {npar / 1e6:.1f}M params on {dev} ({fast_mode}), "
            f"graphs={graphs}, compile={bool(compile_mode)}, ptx={ptx_active}, rust_cache={rc_active}, "
            f"contempt={self.opt['ContemptMode']}, Syzygy={syz_dir or 'none'}{tb_note}, "
            f"ready in {time.time() - t0:.1f} s"
        )

    def start_bounded(self):
        lk, said = threading.Lock(), [False]

        def early():
            with lk:
                if said[0]:
                    return
                said[0] = True
            say(
                f"info string loading network (> {EARLY_READY:g} s): answering readyok early; "
                "first go will wait for load"
            )
            say("readyok")

        t = threading.Timer(EARLY_READY, early)
        t.daemon = True
        self.loading = True
        t.start()
        try:
            self.start()
        finally:
            t.cancel()
            self.loading = False
        with lk:
            late, said[0] = said[0], True
        if not late:
            say("readyok")

    @property
    def c960(self):
        return bool(self.opt["UCI_Chess960"])

    def set960(self):
        if self.eng is None:
            return
        import chess
        import mars_tree

        mars_tree.gmcore.set_chess960(self.c960)
        mars_tree.CHESS960 = self.c960
        self.eng._last = None
        self.eng._cache.clear()
        if getattr(self.eng, "_rcache", None) is not None:
            if self.c960:
                self.eng._rcache = None
            else:
                self.eng._rcache = mars_tree.gmcore.NnCache(self.eng.nncache)
        if self.board is not None and self.board.chess960 != self.c960:
            self.board = chess.Board(self.board.fen(), chess960=self.c960)

    def position(self, words):
        import chess

        if len(words) < 2:
            return
        if words[1] == "startpos":
            b, rest = chess.Board(chess960=self.c960), words[2:]
        else:
            end = words.index("moves") if "moves" in words else len(words)
            b, rest = chess.Board(" ".join(words[2:end]), chess960=self.c960), words[end:]
        if rest and rest[0] == "moves":
            for mv in rest[1:]:
                b.push_uci(mv)
        self.board = b

    def newgame(self):
        import chess

        self.board = chess.Board(chess960=self.c960)
        self.last_cp = None
        if self.eng is not None:
            self.eng._last = None

    def go(self, words):
        import chess

        self.start()
        board = self.board or chess.Board(chess960=self.c960)
        f = {words[i]: words[i + 1] for i in range(1, len(words) - 1)}
        t0 = time.time()
        t_go, self.go_at = self.go_at, None
        waited = t0 - t_go if (EARLY_READY > 0 and t_go is not None and t0 - t_go > 0.25) else 0.0
        timed = any(k in f for k in ("wtime", "btime", "movetime"))
        if timed and self.opt["MoveOverhead"]:
            ov = self.opt["MoveOverhead"]
            words = [w for w in words]
            for k in ("wtime", "btime", "movetime"):
                if k in f:
                    i = words.index(k)
                    words[i + 1] = str(max(1, int(words[i + 1]) - ov))
        dl, tmove, budget = None, None, SIMS
        if "infinite" in words or "ponder" in words:
            budget, dl = 10 ** 9, Deadline(float("inf"))
        elif "nodes" in f:
            budget, dl = max(1, int(f["nodes"])), Deadline(float("inf"))
        else:
            budget, tmove = self.clock.budget(words, board)
            if tmove is not None and tmove >= 0.25:
                dl = Deadline(max(t0 - waited + self.clock.df * tmove, t0 + 0.2 * self.clock.df * tmove))
                if waited:
                    say(f"info string waited {waited:.1f} s for network load; move clock includes wait")
            elif tmove is None:
                dl = Deadline(float("inf"))
        self.searching = dl
        try:
            if tmove is not None and tmove < 0.25:
                best, info = self.eng.quick(board)
            else:
                best, info = self.eng.search(board, sims=budget, deadline=dl)
        except Exception as e:
            say(f"info string search error ({type(e).__name__}: {e}); playing fallback move")
            traceback.print_exc(file=sys.stderr)
            best, info = None, {}
            try:
                best, info = self.eng.quick(board)
            except Exception:
                pass
            if best is None:
                ms = list(board.legal_moves)
                best = ms[0] if ms else None
        finally:
            self.searching = None
        if timed and "nodes" not in f and "infinite" not in words:
            self.clock.update(budget + info.get("ext_sims", 0), time.time() - t0)
        if "infinite" in words or "ponder" in words:
            while not dl.stop.is_set():
                time.sleep(0.01)
        self.report(board, best, info, time.time() - t0)

    def tables(self):
        return getattr(self.eng, "tb", None) or getattr(getattr(self.eng, "helper", None), "tb", None)

    def report(self, board, best, info, secs):
        if best is None:
            say("bestmove 0000")
            return
        v = info.get("value")
        tree = getattr(self.eng, "last_tree", None)
        if "nodes" in info and tree is not None:
            from mars_tree import _uci

            pv = [_uci(c) for c in tree.pv(32)]
            if not pv or pv[0] != best.uci():
                pv = [best.uci()]
            ev = int(info.get("evals", 0))
            line = [f"depth {len(pv)}", f"nodes {ev}", f"nps {int(ev / max(secs, 1e-3))}"]
        else:
            pv = [best.uci()]
            line = ["depth 1", "nodes 0"]
        if info.get("mate1"):
            line.append("score mate 1")
        elif v is not None:
            v = max(-1.0, min(1.0, float(v)))
            cp = int(round(400 * math.log10(max(1e-4, 1 + v) / max(1e-4, 1 - v))))
            line.append(f"score cp {cp}")
            self.last_cp = cp
        elif info.get("tablebase") and self.tables() is not None:
            try:
                b = board.copy(stack=False)
                b.push(best)
                wdl = -self.tables().probe_wdl(b)
                cp = 20000 if wdl == 2 else -20000 if wdl == -2 else 0
                line.append(f"score cp {cp}")
                self.last_cp = cp
            except Exception:
                pass
        elif info.get("single") and self.last_cp is not None:
            line.append(f"score cp {self.last_cp}")
        line += [f"time {int(1000 * secs)}", "pv " + " ".join(pv)]
        say("info " + " ".join(line), f"bestmove {best.uci()}")

    def reader(self):
        for raw in stdin_lines():
            s = raw.strip()
            if not s:
                continue
            w = s.split()
            if w[0] in ("stop", "quit", "ponderhit") and self.searching is not None:
                self.searching.stop.set()
            if w[0] == "isready" and (self.searching is not None or self.loading):
                say("readyok")
                continue
            if w[0] == "go":
                self.go_at = time.time()
            self.q.put(w)
            if w[0] == "quit":
                return
        self.q.put(["quit"])

    def run(self):
        threading.Thread(target=self.reader, daemon=True).start()
        try:
            while True:
                w = self.q.get()
                c = w[0]
                try:
                    if c == "uci":
                        self.uci()
                    elif c == "isready":
                        if self.eng is None and EARLY_READY > 0:
                            self.start_bounded()
                        else:
                            self.start()
                            say("readyok")
                    elif c == "setoption":
                        self.setoption(w)
                    elif c == "ucinewgame":
                        self.newgame()
                    elif c == "position":
                        self.position(w)
                    elif c == "go":
                        self.go(w)
                    elif c == "quit":
                        break
                except Exception as e:
                    say(f"info string error on '{' '.join(w)[:80]}': {type(e).__name__}: {e}")
                    traceback.print_exc(file=sys.stderr)
                    if c == "go":
                        say("bestmove 0000")
        finally:
            if self.eng is not None and hasattr(self.eng, "close"):
                try:
                    self.eng.close()
                except Exception:
                    pass


if __name__ == "__main__":
    if platform.system() == "Windows":
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    Engine().run()

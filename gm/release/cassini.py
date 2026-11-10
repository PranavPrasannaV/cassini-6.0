"""Cassini 6.3: the UCI entry of the released engine.

The search is gm/puct_rs.py with --timed --reuse --togo 20 --nncache 300000 (Clock v2, batch 64, cpuct 1.8, leaf q,
most-visited root move) and, new in 6.3, --contempt -0.15 --popp 1.5 and (with SyzygyPath set) --tb-tree 5, with
the v6 weights (EMA at step 1,200,000). This file adds the release plumbing:
  - uciok at once; the network loads at the first isready (after the GUI's setoption lines), not before uciok;
    a load longer than EARLY_READY s (6.2) answers readyok early and the first go waits for the load;
  - options WeightsFile, SyzygyPath, Device, MoveOverhead, CUDAGraphs, Compile, UCI_Chess960 (Chess960 / FRC
    castling: gmcore.set_chess960 + mars_tree.CHESS960; off = standard chess), Precision (auto = fp16acc, fp16 with
    fp16 GEMM accumulation, on compute capability >= 8.0 when this torch has the switch, else bf16 there; fp16 before
    Ampere: model.amp_dtype / CM_AMP_DTYPE), FusedKernels (6.1: CM_FUSE level 4, gm/cmkern.py's fused elementwise
    kernels, checked against the PyTorch ops at load and level 2 on any failure; false = level 2);
  - weights in a tensors-only file read with torch.load(weights_only=True) (no pickled code);
  - go nodes / go infinite / stop / isready during a search (a reader thread; the search gets a deadline object
    that also trips on stop, see Deadline);
  - info lines with depth (the principal variation's length), nps and pv;
  - a fallback move instead of a crash if anything inside a search raises.
torch.compile is off by default: Windows has no Triton, and compiling at isready takes minutes, past some GUIs'
start-up limits. The evaluator then runs eagerly inside CUDA graphs: the same search, outputs within bf16
rounding of the compiled ones (compile_check.py), at a lower node rate.

    python cassini.py            # speaks UCI on stdin / stdout
"""
import math, os, platform, queue, sys, threading, time, traceback, warnings

warnings.filterwarnings("ignore")       # keep stderr quiet: some GUIs treat engine stderr output as a failure

# evaluator environment, set before torch and the model load; the scan settings only reach Mamba layers (v6 is all
# attention), and CM_BF16W is turned off again on a CPU (no autocast there)
for _k, _v in (("CM_SCAN_INFER", "norot"), ("CM_SCAN_BD", "16"), ("CM_SCAN_WARPS", "1"), ("CM_SCAN_STAGES", "1"),
               ("CM_BF16W", "1"), ("CM_FUSE", "4")):
    os.environ.setdefault(_k, _v)

HERE = os.path.dirname(os.path.abspath(__file__))
# in a release package the sources sit in src/gm (and src/engine); in the repository this file is gm/release/
SRC = os.path.join(HERE, "src", "gm") if os.path.isdir(os.path.join(HERE, "src", "gm")) else os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SRC, "data"))
sys.path.insert(0, SRC)

NAME, VERSION, AUTHOR = "Cassini", "6.3", "pranavprasannav"
WEIGHTS = os.path.join(HERE, "weights", "cassini-v6-1200000.pt")
# search settings: puct_rs.py main() defaults plus the release flags
SIMS, BATCH, CPUCT, TOGO, MAX_BUDGET, NNCACHE = 4000, 64, 1.8, 20, 100000, 300000
# CM_BATCH (test hook): the search batch for the equal-time batch A/B (relbuild.sh stage batchab);
# unset = 64, the shipped setting
BATCH = int(os.environ.get("CM_BATCH", BATCH))
CPUCT = float(os.environ.get("CM_CPUCT", CPUCT))   # CM_CPUCT: the same kind of test hook; unset = 1.8, as shipped
# CM_CLOCK / CM_TOGO (test hooks): v2 = mars_gm.Clock2, the 6.2 clock (a timed move stops on time only, the full
# increment, deadline at .97 of the move's time); v1 = 6.1's mars_gm.Clock; TOGO = the moves the clock is spread over.
# Unset = v2, 20
CLOCK = os.environ.get("CM_CLOCK", "v2")
TOGO = int(os.environ.get("CM_TOGO", TOGO))
# 6.3 search settings (each also a test hook; CM_CONTEMPT=0 CM_POPP=1 CM_TB_TREE=0 = 6.2):
# CM_CONTEMPT: a draw inside the search tree is worth -c to Cassini and +c to the opponent (value units, -1..1);
#   unset = -0.15, so a draw counts slightly in Cassini's favour
# CM_POPP: the opponent's move priors become p^(1/popp), renormalised (> 1 = flatter: more of its replies get
#   searched); unset = 1.5
# CM_TB_TREE: with SyzygyPath set, Syzygy WDL probes inside the tree at new nodes with at most this many pieces
#   (and no castling rights, the 50-move counter just reset); unset = 5; 0 = probes at the root only (6.2)
CONTEMPT = float(os.environ.get("CM_CONTEMPT", -0.15))
POPP = float(os.environ.get("CM_POPP", 1.5))
TB_TREE = int(os.environ.get("CM_TB_TREE", 5))
# EARLY_READY (6.2): seconds the first isready waits for the network before answering readyok anyway (the load goes
# on; the first go waits for it). CM_EARLY_READY=0 = 6.1 (readyok only once loaded)
EARLY_READY = float(os.environ.get("CM_EARLY_READY", 5))

_out = threading.Lock()


def say(*lines):
    with _out:
        for s in lines:
            sys.stdout.write(s + "\n")
        sys.stdout.flush()


class Deadline:
    """A search deadline that also trips on stop. MarsTreeRS.search tests `deadline and time.time() > deadline`:
    float > Deadline falls back to Deadline.__lt__(float), so a timed search ends exactly as with the float
    t (same comparison) and any search ends at the next batch once stop is set (go infinite: t = inf)."""

    def __init__(self, t):
        self.t, self.stop = float(t), threading.Event()

    def __bool__(self):
        return True

    def __lt__(self, now):
        return self.stop.is_set() or now > self.t

    def __gt__(self, now):
        return not self.stop.is_set() and self.t > now


def stdin_lines():
    """stdin, line by line.

    On Windows with stdin a pipe (every GUI) it polls PeekNamedPipe and reads only bytes already there, so no read
    is ever pending: while one thread waits in ReadFile on the pipe, any other thread that touches handle 0 stalls
    until the GUI's next line (an import of numpy can block that way and hang the first isready)."""
    if platform.system() == "Windows":
        import ctypes, msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.PeekNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                                      ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k32.GetFileType.argtypes = [wintypes.HANDLE]
        h = wintypes.HANDLE(msvcrt.get_osfhandle(0))
        if k32.GetFileType(h) == 3:                     # FILE_TYPE_PIPE
            avail, buf = wintypes.DWORD(), b""
            while k32.PeekNamedPipe(h, None, 0, None, ctypes.byref(avail), None):   # fails once the GUI is gone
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
    """A release weights file ({"format", "cfg", "model"}: tensors and plain values only) or a training checkpoint."""
    import torch
    from model import MambaGM, GMConfig
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # a training checkpoint holds more than tensors; only ever from a path the user set
        ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GMConfig(**{**ck["cfg"], "use_triton_scan": device.type == "cuda" and has_triton(), "grad_checkpoint": False})
    m = MambaGM(cfg)
    m.load_state_dict(ck["model"])      # bf16 Linear tensors copy into the fp32 parameters exactly (bf16 -> fp32)
    return m.to(device).eval(), sum(p.numel() for p in m.parameters())


class Engine:
    def __init__(self):
        self.opt = {"WeightsFile": WEIGHTS, "SyzygyPath": "", "Device": "auto", "MoveOverhead": 0,
                    "CUDAGraphs": True, "Compile": False, "UCI_Chess960": False, "Precision": "auto",
                    "FusedKernels": True}
        self.eng = self.clock = None
        self.board = None
        self.searching = None           # the Deadline of the search in progress
        self.last_cp = None             # the last reported score (a forced move repeats it; ucinewgame clears it)
        self.q = queue.Queue()
        self.loading = False            # the network is loading (bounded readyok)
        self.go_at = None               # when the reader got the last go

    def uci(self):
        say(f"id name {NAME} {VERSION}", f"id author {AUTHOR}",
            f"option name WeightsFile type string default {WEIGHTS}",
            "option name SyzygyPath type string default <empty>",
            "option name Device type string default auto",
            "option name MoveOverhead type spin default 0 min 0 max 5000",
            "option name CUDAGraphs type check default true",
            "option name Compile type check default false",
            "option name UCI_Chess960 type check default false",
            "option name Precision type combo default auto var auto var bf16 var fp16 var fp16acc",
            "option name FusedKernels type check default true",
            "uciok")

    def setoption(self, words):
        # setoption name <id> [value <x>]; names and values may hold spaces (paths)
        try:
            i = words.index("name")
        except ValueError:
            return
        j = words.index("value") if "value" in words else len(words)
        name, val = " ".join(words[i + 1:j]), " ".join(words[j + 1:])
        key = next((k for k in self.opt if k.lower() == name.lower()), None)
        if key is None:
            return                          # unknown options (Hash, Threads, Ponder, ...) are ignored
        if self.eng is not None and key in ("WeightsFile", "Device", "CUDAGraphs", "Compile", "SyzygyPath", "Precision",
                                            "FusedKernels"):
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
            self.opt[key] = v if v in ("auto", "bf16", "fp16", "fp16acc") else "auto"
        else:
            self.opt[key] = "" if val.strip() in ("", "<empty>") else val.strip()

    def start(self):
        if self.eng is not None:
            return
        if not self.opt["FusedKernels"]:
            os.environ["CM_FUSE"] = "2"     # before the first import of model (it reads CM_FUSE once)
        import chess
        import torch
        from mars_gm import Clock
        dev = self.opt["Device"].strip().lower()
        if dev in ("", "auto"):
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(dev)
        if device.type == "cuda":
            cc = torch.cuda.get_device_capability(device)
            say(f"info string GPU {torch.cuda.get_device_name(device)} (compute capability {cc[0]}.{cc[1]})")
            prec = self.opt["Precision"]
            if prec not in ("bf16", "fp16", "fp16acc"):
                # Ampere and later: fp16 with fp16 GEMM accumulation (closer to fp32 than bf16 on the release weights;
                # GeForce cards run it at twice the fp32-accumulate rate), bf16 if this torch lacks the switch;
                # before Ampere: fp16 (no bf16 tensor cores)
                if cc >= (8, 0):
                    prec = "fp16acc" if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation") else "bf16"
                else:
                    prec = "fp16"
            if prec == "fp16acc":
                # fp16 with cuBLAS fp16 accumulation (opt-in): GeForce cards run fp16-accumulate GEMMs at twice the
                # fp32-accumulate rate; needs torch >= 2.7
                if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                    torch.backends.cuda.matmul.allow_fp16_accumulation = True
                else:
                    say("info string WARNING: this torch has no fp16 accumulation; running Precision fp16")
                    prec = "fp16"
            os.environ["CM_AMP_DTYPE"] = prec   # read by model.amp_dtype: the weight cast and every autocast
            if prec == "bf16" and cc < (8, 0):
                say("info string WARNING: bf16 on a GPU before Ampere is emulated and slow; Precision fp16 is faster")
        else:
            prec = "fp32"
            os.environ["CM_BF16W"] = "0"    # no autocast on a CPU: keep every weight fp32
            say("info string WARNING: no CUDA GPU in use; the CPU path works but is far too slow for real games")
        syz = self.opt["SyzygyPath"]
        # Syzygy paths: the first existing directory of a ;/: separated list (python-chess opens one directory)
        syz_dir = next((p for p in syz.replace(";", os.pathsep).split(os.pathsep) if p and os.path.isdir(p)), None)
        t0 = time.time()
        model, npar = load_net(self.opt["WeightsFile"], device)
        from puct_rs import PuctRS
        # in-tree Syzygy (6.3): only with a tables directory; any failure to open it leaves probes at the root only
        tbt, tb_note = (TB_TREE if syz_dir else 0), ""
        if tbt:
            try:
                import mars_tree
                _, mp = mars_tree.gmcore.syzygy_open(syz_dir)
                tbt = min(tbt, int(mp))
                tb_note = f" (in the tree up to {tbt} pieces)" if tbt else " (root only: no tables found)"
            except Exception as e:
                say(f"info string Syzygy probes in the tree off ({type(e).__name__}: {e}); root probes only")
                tbt = 0
        compile_mode = "default" if (self.opt["Compile"] and device.type == "cuda" and has_triton()) else ""
        graphs = bool(self.opt["CUDAGraphs"]) and device.type == "cuda"
        self.eng = PuctRS(model, device, sims=SIMS, batch=BATCH, cpuct=CPUCT, syzygy=syz_dir, graphs=graphs,
                          reuse=True, compile=compile_mode, compile_buckets=(BATCH,), leaf="q", nncache=NNCACHE,
                          contempt=CONTEMPT, popp=POPP, tb_tree=tbt)
        try:
            self.eng.warmup()
        except Exception as e:
            if not graphs:
                raise
            say(f"info string CUDA graph capture failed ({type(e).__name__}: {e}); running without graphs")
            self.eng = PuctRS(model, device, sims=SIMS, batch=BATCH, cpuct=CPUCT, syzygy=syz_dir, graphs=False,
                              reuse=True, compile="", compile_buckets=(BATCH,), leaf="q", nncache=NNCACHE,
                              contempt=CONTEMPT, popp=POPP, tb_tree=tbt)
            self.eng.warmup()
        if CLOCK == "v2":
            from mars_gm import Clock2
            self.clock = Clock2(SIMS, togo=TOGO)
        else:
            self.clock = Clock(SIMS, max_budget=MAX_BUDGET, togo=TOGO)
        self.set960()
        self.board = self.board or chess.Board(chess960=self.c960)
        import model as _M
        if device.type != "cuda" or _M.FUSE < 4:
            kern = f"level {_M.FUSE}"
        else:
            ok = bool(_M._cmkern) and any(v == "ok" for v in _M._cmkern.STATUS.values())
            kern = "on" if ok else "off (level 2)"
        say(f"info string {NAME} {VERSION}: {npar / 1e6:.1f}M parameters on {dev} ({prec}), graphs {graphs}, "
            f"compile {bool(compile_mode)}, fused kernels {kern}, Syzygy {syz_dir or 'none'}{tb_note}, "
            f"ready in {time.time() - t0:.1f} s")

    def start_bounded(self):
        """start() at the first isready, with readyok after at most EARLY_READY s: a timer answers if the load is
        still going (exactly one readyok either way; none if start() fails before the timer, as in 6.1)."""
        lk, said = threading.Lock(), [False]

        def early():
            with lk:
                if said[0]:
                    return
                said[0] = True
            say(f"info string the network is still loading after {EARLY_READY:g} s: readyok now, "
                "the first search starts once it is loaded")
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
        """UCI_Chess960 into the search (once it exists): gmcore's parse / move codes and mars_tree's flag, a fresh
        tree and evaluation cache (both hold positions coded in the other mode), and the board re-read."""
        if self.eng is None:
            return                              # start() applies it
        import chess
        import mars_tree
        mars_tree.gmcore.set_chess960(self.c960)
        mars_tree.CHESS960 = self.c960
        self.eng._last = None
        self.eng._cache.clear()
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
            self.eng._last = None            # tree reuse never spans games (mars_gm.uci_loop)

    def go(self, words):
        import chess
        self.start()
        board = self.board or chess.Board(chess960=self.c960)
        f = {words[i]: words[i + 1] for i in range(1, len(words) - 1)}
        t0 = time.time()
        # a go that waited for the network load: its move's time runs from when it arrived (floored below)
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
            # mars_gm.uci_loop's timed path: the clock's budget, df x the move's time
            budget, tmove = self.clock.budget(words, board)
            if tmove is not None and tmove >= 0.25:
                dl = Deadline(max(t0 - waited + self.clock.df * tmove, t0 + 0.2 * self.clock.df * tmove))
                if waited:
                    say(f"info string waited {waited:.1f} s for the network; this move's time counts the wait")
            elif tmove is None:
                dl = Deadline(float("inf"))
        self.searching = dl
        try:
            if tmove is not None and tmove < 0.25:
                best, info = self.eng.quick(board)     # root grounding alone would overrun
            else:
                best, info = self.eng.search(board, sims=budget, deadline=dl)
        except Exception as e:
            say(f"info string search error ({type(e).__name__}: {e}); playing a fallback move")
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
            while not dl.stop.is_set():          # UCI: no bestmove before stop in infinite / ponder mode
                time.sleep(0.01)
        self.report(board, best, info, time.time() - t0)

    def tables(self):
        # the python-chess Syzygy tables the root move came from: PuctRS keeps them on its MarsGM helper
        return getattr(self.eng, "tb", None) or getattr(getattr(self.eng, "helper", None), "tb", None)

    def report(self, board, best, info, secs):
        if best is None:
            say("bestmove 0000")
            return
        v = info.get("value")
        line = []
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
            line.append(f"score cp {cp}"); self.last_cp = cp
        elif info.get("tablebase") and self.tables() is not None:
            # a root move from the Syzygy tables: the table's verdict as the score (Stockfish's convention: 20000 = a
            # tablebase win), so GUIs and adjudication see it rather than no score
            try:
                b = board.copy(stack=False); b.push(best)
                wdl = -self.tables().probe_wdl(b)
                cp = 20000 if wdl == 2 else -20000 if wdl == -2 else 0
                line.append(f"score cp {cp}"); self.last_cp = cp
            except Exception:
                pass
        elif info.get("single") and self.last_cp is not None:
            line.append(f"score cp {self.last_cp}")     # the only legal move, played at once: the last score stands
        line += [f"time {int(1000 * secs)}", "pv " + " ".join(pv)]
        say("info " + " ".join(line), f"bestmove {best.uci()}")

    def reader(self):
        for raw in stdin_lines():
            s = raw.strip()
            if not s:
                continue
            w = s.split()
            if w[0] in ("stop", "quit", "ponderhit") and self.searching is not None:
                self.searching.stop.set()        # ends the search at its next batch
            if w[0] == "isready" and (self.searching is not None or self.loading):
                say("readyok")                   # UCI: answer at once, even mid-search or mid-load
                continue
            if w[0] == "go":
                self.go_at = time.time()
            self.q.put(w)
            if w[0] == "quit":
                return
        self.q.put(["quit"])

    def run(self):
        threading.Thread(target=self.reader, daemon=True).start()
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
                # stop / ponderhit with no search, debug, register: nothing to do
            except Exception as e:
                say(f"info string error on '{' '.join(w)[:80]}': {type(e).__name__}: {e}")
                traceback.print_exc(file=sys.stderr)
                if c == "go":
                    say("bestmove 0000")


if __name__ == "__main__":
    if platform.system() == "Windows":
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    Engine().run()

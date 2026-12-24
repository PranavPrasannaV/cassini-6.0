"""MARS on the MambaGM evaluator.

Same search as engine/mars_search.py's match path (_run_search_batched): Gumbel top-m root
candidates, root grounding with a hard veto, sequential halving over batched rollouts, a
per-move transposition cache, and the score g + logit + q_scale * blend(rollout Q, ground).
The evaluator differs, and so does what it makes cheap:

  * grounding: MambaGM's Q head scores every reply of a position in one forward, so ground(a)
    is a full 2-ply minimax value, 1 - 2 * max_r Q(child_a, r), for all candidates in one batch;
  * rollouts: every ply is a MambaGM evaluation (no world model), moves sampled from the
    policy head at temperature T, leaf value = best Q at the leaf (a 1-ply lookahead);
  * all values are win probabilities p in [0, 1] mapped to v = 2p - 1, side to move.

Rules (mate, stalemate, insufficient material, 50 moves, repetition) come from python-chess;
root positions with <= 5 men use Syzygy (WDL then DTZ) when a path is given.

    python mars_gm.py --ckpt CKPT [--sims 256 --depth 8 --syzygy /mnt/syzygy]   # UCI engine
"""
import argparse, math, os, statistics, sys, time

import chess
import chess.syzygy
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
from uci_gm import load, evaluate  # noqa: E402


class Evaluator:
    """Batched MambaGM evaluation with a per-search cache keyed on the position."""

    def __init__(self, model, device, chunk=512):
        self.model, self.device, self.chunk = model, device, chunk
        self.cache = {}
        self.calls = 0

    def clear(self):
        self.cache = {}

    @staticmethod
    def key(b):
        return (b.board_fen(), b.turn, b.castling_rights, b.ep_square if b.has_legal_en_passant() else None)

    def __call__(self, boards):
        """-> list of dicts {moves, prior (softmax over legal), q (win prob per move), v}."""
        out = [None] * len(boards)
        todo, keys = [], []
        for i, b in enumerate(boards):
            k = self.key(b)
            hit = self.cache.get(k)
            if hit is not None:
                out[i] = hit
            else:
                todo.append(i); keys.append(k)
        for s in range(0, len(todo), self.chunk):
            idx = todo[s:s + self.chunk]
            res = evaluate(self.model, [boards[i] for i in idx], self.device)
            self.calls += len(idx)
            for i, k, (ms, pol, q, v) in zip(idx, keys[s:s + self.chunk], res):
                prior = torch.softmax(pol, 0).numpy().astype(np.float64)
                e = {"moves": ms, "prior": prior, "q": q.numpy().astype(np.float64), "v": v}
                self.cache[k] = e
                out[i] = e
        return out


class Clock:
    """Turns UCI clock fields into a search budget. The engine's speed in budget units per
    second is measured on every move (exponential average), so equal time means equal time
    whatever a unit costs: rollouts for MARS-GM, evaluations for PUCT-GM."""

    # togo: the number of moves the clock is spread over when the GUI sends no movestogo
    df = 0.9                                   # a move's search ends at this share of its time (uci_loop)

    def __init__(self, default_budget, min_budget=1, max_budget=100000, togo=30):
        self.default, self.lo, self.hi, self.togo = default_budget, min_budget, max_budget, togo
        self.rate = None

    def budget(self, cmd, board):
        f = {cmd[i]: cmd[i + 1] for i in range(1, len(cmd) - 1) if cmd[i] in
             ("wtime", "btime", "winc", "binc", "movetime", "movestogo")}
        if "movetime" in f:
            t = int(f["movetime"]) / 1000.0
        elif "wtime" in f:
            us = "w" if board.turn == chess.WHITE else "b"
            left, inc = int(f[us + "time"]) / 1000.0, int(f.get(us + "inc", 0)) / 1000.0
            togo = int(f.get("movestogo", self.togo))
            self.left = left                   # read by ext_cap in uci_loop
            t = min(left / max(togo, 1) + 0.8 * inc, 0.25 * left)
            t = max(0.05, t - 0.15)          # margin for Python start-up and the UCI round trip
        else:
            return self.default, None
        if self.rate is None:
            # no speed measured yet: never spend the default budget when it could overrun
            return (self.default if t > 3.0 else max(1, int(self.default * t / 3.0))), t
        return int(max(self.lo, min(self.hi, self.rate * t))), t

    def update(self, used, seconds):
        if used and seconds > 0.02:
            r = used / seconds
            self.rate = r if self.rate is None else 0.7 * self.rate + 0.3 * r


class Clock3(Clock):
    """Clock v3 (2026-11-16, opt-in --clock v3; V10 T1): Clock's search (visit budget from the measured rate, stop at
    df = 0.9 of the move's time) with a flatter time curve. Clock spends left / togo, a fixed share of what is left,
    so it front-loads: in round D it spent ~5-6 s a move at moves 9-19 (no losing error there) and ~1.1-2.4 s at moves
    25-70, where the losing errors are (median move 40). v3 spreads (left - reserve) over the moves left to a horizon:
    t3 = (left - res) / max(kmin, horizon - fullmove) + 0.8 x inc; the move's time is (1 - blend) x Clock's + blend x
    t3, at most 0.25 x left, minus Clock's 0.15 s margin. blend 0 = Clock exactly."""

    def __init__(self, default_budget, horizon=65, res=8.0, kmin=12, blend=1.0, **kw):
        super().__init__(default_budget, **kw)
        self.horizon, self.res, self.kmin, self.blend = horizon, res, kmin, blend

    def budget(self, cmd, board):
        f = {cmd[i]: cmd[i + 1] for i in range(1, len(cmd) - 1) if cmd[i] in
             ("wtime", "btime", "winc", "binc", "movetime", "movestogo")}
        if "movetime" in f or "wtime" not in f or "movestogo" in f:
            return super().budget(cmd, board)
        us = "w" if board.turn == chess.WHITE else "b"
        left, inc = int(f[us + "time"]) / 1000.0, int(f.get(us + "inc", 0)) / 1000.0
        self.left = left                       # read by ext_cap in uci_loop
        t1 = left / max(self.togo, 1) + 0.8 * inc
        t3 = max(0.0, left - self.res) / max(self.kmin, self.horizon - board.fullmove_number) + 0.8 * inc
        t = min((1.0 - self.blend) * t1 + self.blend * t3, 0.25 * left)
        t = max(0.05, t - 0.15)
        if self.rate is None:
            return (self.default if t > 3.0 else max(1, int(self.default * t / 3.0))), t
        return int(max(self.lo, min(self.hi, self.rate * t))), t


class Clock2:
    """Clock v2 (opt-in, uci_loop --clock v2): a timed move stops on time only. The visit budget is unlimited, so there
    is no speed estimate (Clock charges the budget, not the visits done, so its rate creeps up), no 100k ceiling and no
    small default budget on the first move. The move's time is left / movestogo (or togo) + incf x increment, times
    (1 + boost) for full moves b0..b1 (the proportional rule takes the extra back from later moves), at most cap x
    left, minus margin; the search ends at df of it (Clock: 0.9). With incf 1 and df near 1 it spends the time Clock
    leaves unused."""

    def __init__(self, default_budget, df=0.97, incf=1.0, togo=20, cap=0.2, boost=0.0, b0=20, b1=50, margin=0.1):
        self.default, self.df, self.incf, self.togo, self.cap = default_budget, df, incf, togo, cap
        self.boost, self.b0, self.b1, self.margin = boost, b0, b1, margin
        self.rate = None

    def budget(self, cmd, board):
        f = {cmd[i]: cmd[i + 1] for i in range(1, len(cmd) - 1) if cmd[i] in
             ("wtime", "btime", "winc", "binc", "movetime", "movestogo")}
        if "movetime" in f:
            return 10 ** 9, max(0.05, int(f["movetime"]) / 1000.0 - self.margin)
        if "wtime" not in f:
            return self.default, None
        us = "w" if board.turn == chess.WHITE else "b"
        left, inc = int(f[us + "time"]) / 1000.0, int(f.get(us + "inc", 0)) / 1000.0
        togo = int(f.get("movestogo", self.togo))
        self.left = left                       # read by ext_cap in uci_loop
        t = left / max(togo, 1) + self.incf * inc
        if self.boost and self.b0 <= board.fullmove_number <= self.b1:
            t *= 1.0 + self.boost
        t = min(t, self.cap * left)
        return 10 ** 9, max(0.05, t - self.margin)

    def update(self, used, seconds):
        pass


def terminal_value(b):
    """Exact value for the side to move, or None if the game goes on."""
    if b.is_checkmate():
        return -1.0
    if (b.is_stalemate() or b.is_insufficient_material() or b.halfmove_clock >= 100
            or b.is_repetition(2)):
        return 0.0
    return None


class MarsGM:
    def __init__(self, model, device, sims=256, depth=8, m_root=16, rollout_temp=0.6,
                 root_ground=0.5, veto=0.25, q_scale=2.0, lcb_c=1.0, det_gumbel=False,
                 syzygy=None):
        self.ev = Evaluator(model, device)
        self.sims, self.depth, self.m_root = sims, depth, m_root
        self.temp, self.root_ground, self.veto = rollout_temp, root_ground, veto
        self.q_scale, self.lcb_c, self.det_gumbel = q_scale, lcb_c, det_gumbel
        self.tb = chess.syzygy.open_tablebase(syzygy) if syzygy and os.path.isdir(syzygy) else None
        self.rng = np.random.default_rng()

    def _tb_move(self, board):
        if self.tb is None or chess.popcount(board.occupied) > 5 or board.castling_rights:
            return None
        try:
            best, best_key = None, None
            for m in board.legal_moves:
                b = board.copy(stack=False); b.push(m)
                if b.is_checkmate():
                    return m
                wdl = -self.tb.probe_wdl(b)            # from the root mover's view
                dtz = self.tb.probe_dtz(b)
                zeroing = board.is_zeroing(m)
                # win: fastest (zeroing first, then smallest |dtz|); draw; loss: slowest
                key = (wdl, zeroing if wdl > 0 else 0, -abs(dtz) if wdl > 0 else abs(dtz))
                if best_key is None or key > best_key:
                    best, best_key = m, key
            return best
        except (chess.syzygy.MissingTableError, KeyError, IndexError):
            return None

    def _rollouts(self, starts):
        """Lockstep rollouts from each start board (opponent to move after a root move).
        Returns each rollout's value from the root mover's perspective."""
        n = len(starts)
        boards = [b.copy() for b in starts]
        value = np.zeros(n)
        alive = list(range(n))
        for ply in range(1, self.depth + 1):        # boards[i] is `ply` plies below the root
            out_of_time = (getattr(self, "deadline", None) and time.time() > self.deadline
                           and ply > 1)
            sign = 1.0 if ply % 2 == 0 else -1.0     # side to move == root mover when even
            still = []
            for i in alive:
                t = terminal_value(boards[i])
                if t is not None:
                    value[i] = sign * t
                else:
                    still.append(i)
            alive = still
            if not alive:
                break
            evs = self.ev([boards[i] for i in alive])
            if ply == self.depth or out_of_time:   # out of time: score the line where it stands
                for i, e in zip(alive, evs):
                    value[i] = sign * (2.0 * e["q"].max() - 1.0)   # 1-ply lookahead leaf
                break
            for i, e in zip(alive, evs):
                p = e["prior"] ** (1.0 / self.temp)
                p /= p.sum()
                boards[i].push(e["moves"][self.rng.choice(len(p), p=p)])
        return value

    def quick(self, board):
        """Emergency move when the clock allows almost nothing: mate in one if there is one,
        else the Q head's best move. One evaluator call, no grounding, no rollouts."""
        legal = list(board.legal_moves)
        for m in legal:
            b = board.copy(stack=False); b.push(m)
            if b.is_checkmate():
                return m, {"quick": True}
        e = self.ev([board])[0]
        return e["moves"][int(e["q"].argmax())], {"quick": True, "value": 2 * e["v"] - 1}

    def search(self, board, sims=None, deadline=None):
        self.deadline = deadline
        budget = sims or self.sims
        self.ev.clear()
        legal = list(board.legal_moves)
        if not legal:
            return None, {}
        if len(legal) == 1:
            return legal[0], {"single": True}
        # mate in one over all legal moves (~2 ms): the candidate set below holds only the
        # policy's top m, which can miss a mate the network does not rate
        for m in legal:
            if board.gives_check(m):
                b = board.copy(stack=False); b.push(m)
                if b.is_checkmate():
                    return m, {"mate1": True, "value": 1.0}
        tbm = self._tb_move(board)
        if tbm is not None:
            return tbm, {"tablebase": True}

        root = self.ev([board])[0]
        moves, prior, q_root = root["moves"], root["prior"], root["q"]
        logits = np.log(np.clip(prior, 1e-12, None))
        g = np.zeros(len(moves)) if self.det_gumbel else self.rng.gumbel(size=len(moves))
        m_cand = min(self.m_root, len(moves))
        order = list(np.argsort(-(g + logits))[:m_cand])
        # conversion mode (as in mars_search): when clearly winning make sure captures and
        # pawn moves are candidates, queen promotions first
        if 2 * root["v"] - 1 > 0.5:
            extra = [i for i in range(len(moves)) if i not in order
                     and (board.is_capture(moves[i]) or board.piece_type_at(moves[i].from_square) == chess.PAWN)]
            extra.sort(key=lambda i: moves[i].promotion or 0, reverse=True)
            order += extra[:16]

        # root grounding: exact terminal values, else 2-ply minimax through the Q head
        children = []
        for i in order:
            b = board.copy(); b.push(moves[i]); children.append(b)
        ground = {}
        live = [k for k, b in enumerate(children) if terminal_value(b) is None]
        cev = self.ev([children[k] for k in live])
        for k, b in enumerate(children):
            t = terminal_value(b)
            if t is not None:
                ground[order[k]] = -t
        for k, e in zip(live, cev):
            ground[order[k]] = 1.0 - 2.0 * e["q"].max()
        gmax = max(ground.values())
        cand = [i for i in order if ground[i] >= gmax - self.veto]
        if gmax >= 1.0:                      # a mate in one: play it
            best = max(cand, key=lambda i: ground[i])
            return moves[best], {"mate1": True}

        qsum = {i: 2.0 * q_root[i] - 1.0 for i in cand}   # Q-head virtual visit (av_qinit)
        q2 = {i: qsum[i] ** 2 for i in cand}
        nvis = {i: 1.0 for i in cand}
        child_of = {i: children[order.index(i)] for i in cand}

        def blend(i):
            q = qsum[i] / nvis[i]
            if self.lcb_c > 0 and nvis[i] > 1:
                var = max(0.0, q2[i] / nvis[i] - q * q)
                q -= self.lcb_c * math.sqrt(var) / math.sqrt(nvis[i])
            lam = self.root_ground + (1.0 - self.root_ground) / (1.0 + nvis[i] - 1.0)  # completed-Q
            return (1.0 - lam) * q + lam * ground[i]

        rounds = max(1, math.ceil(math.log2(len(cand)))) if len(cand) > 1 else 1
        survivors = list(cand)
        for r in range(rounds):
            if self.deadline and time.time() > self.deadline and r > 0:
                break                                    # out of time: keep the current survivors
            each = max(1, budget // (rounds * len(survivors)))
            specs = [i for i in survivors for _ in range(each)]
            vals = self._rollouts([child_of[i] for i in specs])
            for i, v in zip(specs, vals):
                qsum[i] += v; q2[i] += v * v; nvis[i] += 1
            if len(survivors) <= 1:
                break
            survivors.sort(key=lambda i: g[i] + logits[i] + self.q_scale * blend(i), reverse=True)
            survivors = survivors[:max(1, len(survivors) // 2)]
        best = max(cand, key=lambda i: (blend(i), nvis[i], logits[i]))
        info = {"value": blend(best), "ground": ground[best], "visits": nvis[best],
                "cand": len(cand), "evals": self.ev.calls}
        return moves[best], info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sims", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--det-gumbel", action="store_true")
    ap.add_argument("--timed", action="store_true",
                    help="size each search from the UCI clock (equal-time matches); default: fixed --sims")
    a = ap.parse_args()
    device = torch.device(a.device)
    model = load(a.ckpt, device)
    eng = MarsGM(model, device, sims=a.sims, depth=a.depth, det_gumbel=a.det_gumbel,
                 syzygy=a.syzygy)
    uci_loop(eng, a, "MARS-GM")


def uci_loop(eng, a, name):
    """UCI protocol around any engine with search(board, sims, deadline) and quick(board);
    a needs .sims, .depth and .timed."""
    # max_budget (default 100000): the clock's budget ceiling. The clock charges the budget, not the visits done, so
    # its speed estimate creeps up and the cap ends long searches early
    clock = Clock(a.sims, max_budget=getattr(a, "max_budget", 100000), togo=getattr(a, "togo", 30))
    if getattr(a, "clock", "v1") == "v3":       # V10 T1: Clock with a flatter time curve
        clock = Clock3(a.sims, horizon=a.clock_h, res=a.clock_res, kmin=a.clock_kmin, blend=a.clock_blend,
                       max_budget=getattr(a, "max_budget", 100000), togo=getattr(a, "togo", 30))
    if getattr(a, "clock", "v1") == "v2":       # stop on time only
        clock = Clock2(a.sims, df=a.clock_df, incf=a.clock_incf, togo=getattr(a, "togo", 20), cap=a.clock_cap,
                       boost=a.clock_boost, b0=a.clock_b0, b1=a.clock_b1, margin=a.clock_margin)
    board = chess.Board()
    warmed = False
    # opponent think time (2026-11-06, opt-in --opp-think T, 0 = off): the opponent's time on its last move, read from
    # the clocks in each go (its clock then + its increment - its clock now). When it is >= T x the median of its
    # previous (up to 10) moves, this move gets (1 + --opp-mult) x its time, never more than a fifth of our clock: a
    # long think by the opponent is evidence from outside our net that the position is critical
    opp_t = getattr(a, "opp_think", 0.0)
    opp = {"left": None, "ply": None, "times": []}
    # conversion clock (2026-11-11, opt-in --conv-time M, 0 = off): when the value we reported on our previous move of
    # this game was >= --conv-time-q, this move gets (1 + M) x its time, never more than a fifth of our clock; the
    # clock's proportional rule takes the extra back from later moves. Aim: the TCEC bench showed our plus positions
    # leak away over ~40-80 plies while SF's grow, and double time was the one lever that ever cleared noise on
    # skewed sides; this spends it only where we are ahead
    conv_m, conv_q = getattr(a, "conv_time", 0.0), getattr(a, "conv_time_q", 0.2)
    conv = {"ply": None, "v": None, "n": 0}
    for line in sys.stdin:
        cmd = line.strip().split()
        if not cmd:
            continue
        if cmd[0] == "uci":
            print(f"id name {name}"); print("id author anonymous"); print("uciok", flush=True)
        elif cmd[0] == "isready":
            # one-time warm-up (CUDA-graph capture, first-call allocations) here, not inside the
            # first move's search, where it can lose on time
            if not warmed and hasattr(eng, "warmup"):
                eng.warmup()
            warmed = True
            print("readyok", flush=True)
        elif cmd[0] == "ucinewgame":
            board = chess.Board()
            opp = {"left": None, "ply": None, "times": []}
            conv = {"ply": None, "v": None, "n": 0}
            if hasattr(eng, "_last"):
                eng._last = None                  # MARS-T tree reuse never spans games
            if hasattr(eng, "_def_last"):
                eng._def_last = None              # PuctRS defence mode: a new game starts out of defence
        elif cmd[0] == "position":
            if cmd[1] == "startpos":
                board = chess.Board(); rest = cmd[2:]
            else:
                end = cmd.index("moves") if "moves" in cmd else len(cmd)
                board = chess.Board(" ".join(cmd[2:end])); rest = cmd[end:]
            if rest and rest[0] == "moves":
                for mv in rest[1:]:
                    board.push_uci(mv)
        elif cmd[0] == "go":
            t0 = time.time()
            budget, tmove = clock.budget(cmd, board) if a.timed else (a.sims, None)
            if opp_t and a.timed and tmove is not None:
                f = {cmd[i]: cmd[i + 1] for i in range(1, len(cmd) - 1) if cmd[i] in ("wtime", "btime", "winc", "binc")}
                o = "b" if board.turn == chess.WHITE else "w"
                if o + "time" in f:
                    left = int(f[o + "time"]) / 1000.0
                    if opp["ply"] is not None and opp["ply"] == board.ply() - 2:
                        opp["times"].append(max(0.0, opp["left"] + int(f.get(o + "inc", 0)) / 1000.0 - left))
                    else:                           # the first go, or not the next move of the same game
                        opp["times"] = []
                    opp["left"], opp["ply"] = left, board.ply()
                    ts = opp["times"]
                    if (tmove >= 0.25 and len(ts) >= 4
                            and ts[-1] >= opp_t * max(statistics.median(ts[-11:-1]), 1e-3)):
                        t2 = min((1.0 + a.opp_mult) * tmove, 0.2 * getattr(clock, "left", tmove))
                        if t2 > tmove:              # clock v2's budget is unlimited (10 ** 9): only its time grows
                            budget, tmove = (int(budget * t2 / tmove) if budget < 10 ** 9 else budget), t2
            conv_on = False
            if conv_m and a.timed and tmove is not None:
                if conv["ply"] == board.ply() - 2 and conv["v"] is not None and conv["v"] >= conv_q and tmove >= 0.25:
                    t2 = min((1.0 + conv_m) * tmove, 0.2 * getattr(clock, "left", tmove))
                    if t2 > tmove:              # clock v2's budget is unlimited (10 ** 9): only its time grows
                        budget, tmove = (int(budget * t2 / tmove) if budget < 10 ** 9 else budget), t2
                        conv_on = True
                        conv["n"] += 1
            if a.timed and tmove is not None and tmove < 0.25:
                best, info = eng.quick(board)       # root grounding alone would overrun
            else:
                ext_on = bool(getattr(a, "ext", 0.0) or getattr(a, "ext_dis", 0.0) or getattr(a, "ext_drop", 0.0)
                              or getattr(a, "ext_worse", 0.0))
                def_m = getattr(eng, "def_mult", 0.0) if getattr(a, "defend", 0.0) else 0.0
                sh_m = getattr(eng, "shell_mult", 0.0) if getattr(a, "shell", 0.0) else 0.0   # V10 A1 (2026-11-07)
                if (ext_on or def_m or sh_m) and a.timed and tmove:
                    # an extended search ends by (1 + ext_mult) x this move's time (defence: def_mult; shell:
                    # shell_mult), and never past a fifth of what is left on the clock
                    m = max(eng.ext_mult if ext_on else 0.0, def_m, sh_m)
                    eng.ext_cap = t0 + min((1.0 + m) * 0.9 * tmove, 0.2 * getattr(clock, "left", tmove))
                best, info = eng.search(board, sims=budget,
                                        deadline=(t0 + clock.df * tmove) if (a.timed and tmove) else None)
            if a.timed:
                clock.update(budget + info.get("ext_sims", 0), time.time() - t0)
            v = info.get("value", 0.0)
            if conv_m:
                conv["ply"], conv["v"] = board.ply(), (v if "value" in info else None)
                if conv_on:
                    print(f"info string conv_time on ({conv['n']} moves this game)", flush=True)
            cp = int(round(400 * math.log10(max(1e-4, 1 + v) / max(1e-4, 1 - v))))
            # depth 0 engines (the tree searches) report their tree size in thousands of nodes as
            # the depth, so match PGNs show it per move (time parity, pool-overflow checks)
            dep = a.depth or int(info.get("nodes", 0)) // 1000
            print(f"info depth {dep} score cp {cp} nodes {info.get('evals', 0)} "
                  f"time {int(1000 * (time.time() - t0))}", flush=True)
            print(f"bestmove {best.uci()}", flush=True)
        elif cmd[0] == "quit":
            break


if __name__ == "__main__":
    main()

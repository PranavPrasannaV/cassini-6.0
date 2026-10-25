"""Hand-computed tactical features for MambaGM, in pure torch.

Input: ``pieces`` (B,64) long, the canonical side-to-move board from loader.decode_board():
square s = file + 8*rank (a1=0 .. h8=63); 0 empty, 1..6 our P,N,B,R,Q,K, 7..12 their
P,N,B,R,Q,K. Our pawns move toward higher ranks (+8), theirs toward lower ranks (-8).

Output: ``sq`` (B,64,F_SQ) float32 and ``glob`` (B,F_G) float32.

All attacks are pseudo-legal and follow python-chess ``board.attackers()``: pawns attack
diagonally forward whether or not the target is occupied (no en passant), sliders stop at
the first blocker inclusive, pinned pieces and the king are counted. Scaled "/4" counts are
clipped to 2.

Per-square features sq[b, s, i]:
  0  our_att      number of our pieces attacking s / 4 (clip 2)
  1  their_att    number of their pieces attacking s / 4 (clip 2)
  2  our_lva      value of our lowest-value attacker of s / 10 (P1 N3 B3 R5 Q9 K10; 0 if none)
  3  their_lva    value of their lowest-value attacker of s / 10
  4  our_xray     our sliders attacking s through exactly one blocker (any colour) / 4
  5  their_xray   their sliders attacking s through exactly one blocker / 4
  6  our_pinned   s holds our non-king piece absolutely pinned to our king by one of their sliders
  7  their_pinned s holds their non-king piece absolutely pinned to their king by one of our sliders
  8  our_hanging  s holds our non-king piece attacked by them and (undefended by us or
                  their lowest attacker value < the piece value)   (cheap SEE-sign proxy)
  9  their_hanging  same for their non-king piece attacked by us
 10  checker      s holds one of their pieces giving check to our king
 11  press_their_kz  s is their king square or adjacent to it: our_att (feature 0), else 0
 12  press_our_kz    s is our king square or adjacent to it: their_att (feature 1), else 0

Global features glob[b, i]:
  0  in_check       our king is in check (0/1)
  1  n_checkers     number of checkers / 2
  2  mat_ours       our material P1 N3 B3 R5 Q9 / 39 (clip 2)
  3  mat_theirs     their material / 39 (clip 2)
  4  mat_diff       (ours - theirs) / 39, clipped to [-1, 1]
  5  opp_bishops    each side has exactly one bishop and they stand on different colours
  6  our_attacked   number of squares attacked by us / 64
  7  their_attacked number of squares attacked by them / 64
  8  our_hanging    number of our hanging pieces / 8
  9  their_hanging  number of their hanging pieces / 8
 10  kz_ours_on_them  squares of their king zone (king square + neighbours) attacked by us / 9
 11  kz_them_on_us    squares of our king zone attacked by them / 9

Implementation: the board is transposed to batch-last (65,B) int8 (row 64 = an always-empty
sentinel) and one index_select gathers, for every square, its 8 rays x 7 steps plus its 8
knight, 8 king and 2+2 pawn-source neighbours -> (76,64,B). Batch-last keeps every op a
contiguous elementwise pass and every reduction (over steps / directions / neighbours) an
outer-dim reduction. The first and second blocker along each ray come from a cumulative
sum over the 7 steps. Everything is static-shaped, loop-free at runtime and has no host
syncs, so it traces under torch.compile(fullgraph=True) and CUDA-graph capture. Call
prepare_tactics(device) (or run once eagerly) before capturing a CUDA graph so the tables
are already resident on the device.
"""
import torch

F_SQ = 13
F_G = 12

# (dfile, drank); the opposite of direction d is d ^ 1; 0..3 orthogonal, 4..7 diagonal
DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (-1, 1), (1, -1)]
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
KING = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (-1, 1), (1, -1)]
PAWN_US_SRC = [(-1, -1), (1, -1)]   # our pawn on s+(df,dr) attacks s (s-9, s-7)
PAWN_TH_SRC = [(-1, 1), (1, 1)]     # their pawn on s+(df,dr) attacks s (s+7, s+9)
NSTEP = 7
N_RAY = 8 * NSTEP                   # 56
N_NB = 8 + 8 + 2 + 2                # knight, king, our-pawn sources, their-pawn sources
BIG = 99


def _offset_table(offsets):
    t = torch.full((64, len(offsets)), 64, dtype=torch.long)
    for s in range(64):
        f, r = s % 8, s // 8
        for j, (df, dr) in enumerate(offsets):
            ff, rr = f + df, r + dr
            if 0 <= ff < 8 and 0 <= rr < 8:
                t[s, j] = ff + 8 * rr
    return t


def _build_cpu_tables():
    ray = torch.full((64, 8, NSTEP), 64, dtype=torch.long)
    for s in range(64):
        f, r = s % 8, s // 8
        for d, (df, dr) in enumerate(DIRS):
            for k in range(NSTEP):
                ff, rr = f + df * (k + 1), r + dr * (k + 1)
                if not (0 <= ff < 8 and 0 <= rr < 8):
                    break
                ray[s, d, k] = ff + 8 * rr
    nb = torch.cat([_offset_table(KNIGHT), _offset_table(KING),
                    _offset_table(PAWN_US_SRC), _offset_table(PAWN_TH_SRC)], dim=1)
    # entry (j, s) = j-th ray step / neighbour of square s, flattened (76*64,)
    gather_idx = torch.cat([ray.permute(1, 2, 0).reshape(N_RAY, 64), nb.t()], dim=0).reshape(-1)
    # slide_ok[d*13 + code]: piece code is a slider moving along direction d's line type
    slide_ok = torch.zeros(8, 13, dtype=torch.bool)
    for d in range(8):
        for c in ((4, 5, 10, 11) if d < 4 else (3, 5, 9, 11)):
            slide_ok[d, c] = True
    return {
        "gather_idx": gather_idx,
        "ray": ray,
        "dir_off": (torch.arange(8, dtype=torch.long) * 13).view(8, 1, 1),
        "slide_ok": slide_ok.reshape(-1),
        "opp": torch.tensor([d ^ 1 for d in range(8)], dtype=torch.long),
        "val": torch.tensor([0, 1, 3, 3, 5, 9, 10, 1, 3, 3, 5, 9, 10], dtype=torch.long),
        "mat_us": torch.tensor([0, 1, 3, 3, 5, 9, 0] + [0] * 6, dtype=torch.long),
        "mat_th": torch.tensor([0] * 7 + [1, 3, 3, 5, 9, 0], dtype=torch.long),
        "parity": torch.tensor([(s % 8 + s // 8) & 1 for s in range(64)], dtype=torch.long).view(64, 1),
    }


_CPU = _build_cpu_tables()
RAY_SQ = _CPU.pop("ray")            # (64,8,7) square index, 64 past the board edge
RAY_VALID = RAY_SQ < 64
_CACHE = {}


def prepare_tactics(device):
    """Move the lookup tables to ``device`` once (do this before CUDA-graph capture)."""
    device = torch.device(device)
    if device not in _CACHE:
        _CACHE[device] = {k: v.to(device) for k, v in _CPU.items()}
    return _CACHE[device]


def _tables(device):
    t = _CACHE.get(device)
    if t is None:
        if torch.compiler.is_compiling():   # no global mutation while tracing
            return {k: v.to(device) for k, v in _CPU.items()}
        t = prepare_tactics(device)
    return t


def _raw_bl(pieces):
    """Batch-last integer features: per-square tensors (64,B), per-board tensors (B,)."""
    T = _tables(pieces.device)
    B = pieces.shape[0]
    p = pieces.t().long()                                            # (64,B)
    xp = torch.nn.functional.pad(pieces.to(torch.int8), (0, 1)).t().contiguous()  # (65,B)
    g = xp.index_select(0, T["gather_idx"]).view(N_RAY + N_NB, 64, B)
    ray = g[:N_RAY].view(8, NSTEP, 64, B)
    kn, kg = g[N_RAY:N_RAY + 8], g[N_RAY + 8:N_RAY + 16]
    pu, pt = g[N_RAY + 16:N_RAY + 18], g[N_RAY + 18:N_RAY + 20]

    c = (ray != 0).cumsum(1, dtype=torch.int8)                       # blockers seen so far
    first = (ray * (c == 1)).sum(1, dtype=torch.long)                # (8,64,B) piece code
    second = (ray * (c == 2)).sum(1, dtype=torch.long)
    okf = T["slide_ok"][first + T["dir_off"]]                       # first blocker slides here
    oks = T["slide_ok"][second + T["dir_off"]]
    our_sl, th_sl = okf & (first <= 6), okf & (first >= 7)

    kn_us, kn_th = kn == 2, kn == 8
    kg_us, kg_th = kg == 6, kg == 12
    pw_us, pw_th = pu == 1, pt == 7
    our_cnt = our_sl.sum(0) + kn_us.sum(0) + kg_us.sum(0) + pw_us.sum(0)
    th_cnt = th_sl.sum(0) + kn_th.sum(0) + kg_th.sum(0) + pw_th.sum(0)

    vf = T["val"][first]
    big = torch.full_like(our_cnt, BIG)

    def lva(sl, k_n, k_g, p_w):
        m = torch.where(sl, vf, BIG).amin(0)
        m = torch.minimum(m, torch.where(k_n.any(0), 3, big))
        m = torch.minimum(m, torch.where(k_g.any(0), 10, big))
        m = torch.minimum(m, torch.where(p_w.any(0), 1, big))
        return torch.where(m == BIG, torch.zeros_like(m), m)

    our_lva = lva(our_sl, kn_us, kg_us, pw_us)
    th_lva = lva(th_sl, kn_th, kg_th, pw_th)
    our_x = (oks & (second <= 6)).sum(0)
    th_x = (oks & (second >= 7)).sum(0)

    is_us = (p >= 1) & (p <= 5)                                      # non-king pieces
    is_th = (p >= 7) & (p <= 11)
    first_o, okf_o = first[T["opp"]], okf[T["opp"]]
    our_pin = is_us & ((first == 6) & okf_o & (first_o >= 7)).any(0)
    th_pin = is_th & ((first == 12) & okf_o & (first_o <= 6)).any(0)

    # their piece on s attacking our king: slider along d with our king first on that ray,
    # knight with our king a knight-jump away, pawn with our king on s-9 / s-7 (= pu squares).
    own_slide = T["slide_ok"][p + T["dir_off"]]                     # (8,64,B)
    checker = (((p >= 7) & own_slide & (first == 6)).any(0)
               | ((p == 8) & (kn == 6).any(0))
               | ((p == 7) & (pu == 6).any(0)))

    pv = T["val"][p]
    our_hang = is_us & (th_cnt > 0) & ((our_cnt == 0) | (th_lva < pv))
    th_hang = is_th & (our_cnt > 0) & ((th_cnt == 0) | (our_lva < pv))
    th_zone = (p == 12) | kg_th.any(0)
    our_zone = (p == 6) | kg_us.any(0)

    bis_us, bis_th = p == 3, p == 9
    par = T["parity"]
    opp_b = ((bis_us.sum(0) == 1) & (bis_th.sum(0) == 1)
             & ((bis_us * par).sum(0) != (bis_th * par).sum(0)))
    return {
        "our_cnt": our_cnt, "th_cnt": th_cnt, "our_lva": our_lva, "th_lva": th_lva,
        "our_x": our_x, "th_x": th_x, "our_pin": our_pin, "th_pin": th_pin,
        "our_hang": our_hang, "th_hang": th_hang, "checker": checker,
        "th_zone": th_zone, "our_zone": our_zone,
        "mat_us": T["mat_us"][p].sum(0), "mat_th": T["mat_th"][p].sum(0), "opp_b": opp_b,
    }


def tactical_raw(pieces):
    """Integer features before scaling, per-square (B,64) and per-board (B,); for tests."""
    return {k: (v.t() if v.dim() == 2 else v) for k, v in _raw_bl(pieces).items()}


def tactical_features(pieces):
    """pieces (B,64) long canonical -> (sq (B,64,F_SQ) float32, glob (B,F_G) float32)."""
    r = _raw_bl(pieces)
    f = lambda t: t.float()
    oa = (f(r["our_cnt"]) / 4).clamp(max=2.0)
    ta = (f(r["th_cnt"]) / 4).clamp(max=2.0)
    sq = torch.stack([
        oa, ta,
        f(r["our_lva"]) / 10, f(r["th_lva"]) / 10,
        f(r["our_x"]) / 4, f(r["th_x"]) / 4,
        f(r["our_pin"]), f(r["th_pin"]),
        f(r["our_hang"]), f(r["th_hang"]),
        f(r["checker"]),
        oa * f(r["th_zone"]), ta * f(r["our_zone"]),
    ], dim=-1).transpose(0, 1).contiguous()                         # (64,B,F) -> (B,64,F)
    n_chk = f(r["checker"]).sum(0)
    mu, mt = f(r["mat_us"]), f(r["mat_th"])
    glob = torch.stack([
        (n_chk > 0).float(), n_chk / 2,
        (mu / 39).clamp(max=2.0), (mt / 39).clamp(max=2.0), ((mu - mt) / 39).clamp(-1.0, 1.0),
        f(r["opp_b"]),
        f(r["our_cnt"] > 0).sum(0) / 64, f(r["th_cnt"] > 0).sum(0) / 64,
        f(r["our_hang"]).sum(0) / 8, f(r["th_hang"]).sum(0) / 8,
        f(r["th_zone"] & (r["our_cnt"] > 0)).sum(0) / 9,
        f(r["our_zone"] & (r["th_cnt"] > 0)).sum(0) / 9,
    ], dim=-1)
    return sq, glob

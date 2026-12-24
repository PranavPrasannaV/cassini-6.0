"""Training batches for the evaluator: every source becomes one dict of
dense tensors with per-row and per-move masks, so ChessBench, Lc0, tablebase and child-position
rows share one loss (train.py losses()).

Batch dict (B rows, all on the device):
  pieces (B,64) long, glob (B,15), ep_sq (B,)   canonical model inputs (loader.decode_board)
  legal  (B,NUM_MOVES) bool                      legal moves (all False on value-only rows)
  win    (B,NUM_MOVES) float                     per-move win-probability targets
  qmask  (B,NUM_MOVES) bool                      moves whose Q has a target
  pol    (B,NUM_MOVES) float or None             explicit policy targets (Lc0 visits); rows with
                                                 pmask and no pol use softmax((win-best)/tau)
  ptgt   (B,) bool                               row's policy target is `pol`, not from `win`
  pmask  (B,) bool                               row has a policy target
  vt, vmask (B,)                                 state-value target (win prob) and its mask
  mlt, mlmask (B,)                               moves-left target (plies) and its mask
"""
import torch

from model import NUM_MOVES

SQ = torch.arange(64)
FLIP = SQ ^ 56


def from_cb(pieces, glob, ep_sq, win, legal):
    """A ChessBench batch (loader.decode) -> the batch dict: every legal move has a Q target,
    policy from the win probabilities, value = best move's win probability."""
    B = pieces.shape[0]
    best = win.masked_fill(~legal, -1.0).amax(-1)
    t = torch.ones(B, dtype=torch.bool, device=pieces.device)
    return {"pieces": pieces, "glob": glob, "ep_sq": ep_sq, "legal": legal, "win": win,
            "qmask": legal, "pol": None, "ptgt": ~t, "pmask": t, "vt": best, "vmask": t,
            "mlt": torch.zeros(B, device=pieces.device), "mlmask": ~t}


# keys only some sources carry (loader.Lc0Loader aux7 / V11), with their "no target" fill
AUX_FILL = {"qst": (torch.float32, 0.5), "qstmask": (torch.bool, False), "dst": (torch.float32, 0.0), "dstmask": (torch.bool, False), "oppt": (torch.int64, 0),
            "oppmask": (torch.bool, False),
            "rkg": (torch.int64, 0), "rkb": (torch.int64, 0), "rkm": (torch.bool, False),   # V10 B4 rank pairs
            "wdlmask": (torch.bool, False), "res_ev": (torch.float32, 0.5), "errmask": (torch.bool, False),
            "rep": (torch.int64, 0)}


def cat(batches):
    """Concatenate batch dicts row-wise (a None pol becomes zeros; an AUX_FILL key missing from some batches is
    filled with its no-target value there)."""
    out = {}
    keys = list(batches[0])
    keys += [k for k in dict.fromkeys(k for b in batches[1:] for k in b) if k not in keys]
    for k in keys:
        if k in AUX_FILL and not all(k in b for b in batches):
            dt, v = AUX_FILL[k]
            out[k] = torch.cat([b[k] if k in b else torch.full((b["vt"].shape[0],), v, dtype=dt, device=b["vt"].device)
                                for b in batches])
            continue
        if k in ("wdlt", "hist", "hist_mask") and not all(k in b for b in batches):
            ref = next(b[k] for b in batches if k in b)
            out[k] = torch.cat([b[k] if k in b else torch.zeros((b["vt"].shape[0], *ref.shape[1:]), dtype=ref.dtype, device=ref.device)
                                for b in batches])
            continue
        if k == "pol":
            if all(b["pol"] is None for b in batches):
                out[k] = None
                continue
            out[k] = torch.cat([b["pol"] if b["pol"] is not None else torch.zeros_like(b["win"])
                                for b in batches])
        else:
            out[k] = torch.cat([b[k] for b in batches])
    return out


def sample_moves(legal, gen=None):
    """One uniformly random legal move index per row (rows need >= 1 legal move)."""
    r = torch.rand(legal.shape, device=legal.device, generator=gen)
    return r.masked_fill(~legal, -1.0).argmax(-1)


def play(pieces, glob, ep_sq, idx):
    """Canonical positions + canonical move indices -> the positions after the moves, in the
    opponent's canonical frame (pieces, glob, ep_sq), and whether each move was a capture or
    pawn move. Handles promotion (queen for ordinary indices, n/b/r for under-promotions),
    castling (king two squares: the rook moves too) and en passant; castling rights and the
    en-passant file are updated approximately (ep is set on any double push next to an enemy
    pawn), the halfmove clock exactly."""
    B, dev = pieces.shape[0], pieces.device
    r = torch.arange(B, device=dev)
    under = idx >= 4096
    u = (idx - 4096).clamp(0, 71)
    uf, ud, upc = u // 9, (u % 9) // 3, u % 3
    fr = torch.where(under, 48 + uf, idx // 64)
    to = torch.where(under, 56 + uf + ud - 1, idx % 64)
    pc = pieces[r, fr]
    cap = pieces[r, to]
    new = pieces.clone()
    promo = torch.where(under, upc + 2, torch.full_like(idx, 5))           # n,b,r = 2,3,4; q = 5
    is_promo = (pc == 1) & (to >= 56)
    new[r, to] = torch.where(is_promo, promo, pc)
    new[r, fr] = 0
    # en passant: our pawn moves diagonally onto the ep square
    epc = (pc == 1) & (to == ep_sq) & (cap == 0) & ((to - fr) % 8 != 0)
    new[r[epc], to[epc] - 8] = 0
    # castling: the king moves two files
    castle = (pc == 6) & (fr == 4) & ((to == 6) | (to == 2))
    rf = torch.where(to == 6, 7, 0); rt = torch.where(to == 6, 5, 3)
    rows = r[castle]
    new[rows, rt[castle]] = 4
    new[rows, rf[castle]] = 0
    # castling rights (us K, us Q, them K, them Q)
    us_k = glob[:, 0] * ((pc != 6) & (fr != 7)).float()
    us_q = glob[:, 1] * ((pc != 6) & (fr != 0)).float()
    th_k = glob[:, 2] * (to != 63).float()
    th_q = glob[:, 3] * (to != 56).float()
    # the opponent's frame: mirror ranks, swap colours
    child = new[:, FLIP.to(dev)]
    child = torch.where(child == 0, child, torch.where(child <= 6, child + 6, child - 6))
    g = torch.zeros_like(glob)
    g[:, 0], g[:, 1], g[:, 2], g[:, 3] = th_k, th_q, us_k, us_q
    # double push next to an enemy pawn: the opponent may capture en passant on our 3rd rank,
    # which is its 6th rank (40 + file) in its own frame
    dbl = (pc == 1) & (to - fr == 16)
    f = to % 8
    left = torch.where(f > 0, new[r, (to - 1).clamp(0, 63)], torch.zeros_like(f))
    right = torch.where(f < 7, new[r, (to + 1).clamp(0, 63)], torch.zeros_like(f))
    has_ep = dbl & ((left == 7) | (right == 7))
    ep_file = torch.where(has_ep, f + 1, torch.zeros_like(f))
    g[r, 4 + ep_file] = 1.0
    zeroing = (pc == 1) | (cap != 0)
    g[:, 13] = torch.where(zeroing, torch.zeros_like(glob[:, 13]), glob[:, 13] + 0.01)
    g[:, 14] = 1.0 - glob[:, 14]
    ep_new = torch.where(has_ep, 40 + f, torch.full_like(f, 64))
    return child, g, ep_new, zeroing


def child_rows(b, frac, gen=None):
    """Value-only rows for the positions after one random legal move of the first
    round(frac * B) ChessBench rows: the child's value for its side to move is 1 - w(s, a)
    (ChessBench's per-move label read from the other side). Gives the value head the per-move
    labels the Q head already gets."""
    B = b["pieces"].shape[0]
    k = int(round(frac * B))
    if k <= 0:
        return None
    sel = slice(0, k)
    legal = b["legal"][sel]
    idx = sample_moves(legal, gen)
    r = torch.arange(k, device=legal.device)
    w = b["win"][sel][r, idx]
    pieces, glob, ep_sq, _ = play(b["pieces"][sel], b["glob"][sel], b["ep_sq"][sel], idx)
    z = torch.zeros(k, dtype=torch.bool, device=legal.device)
    zm = torch.zeros_like(legal)
    return {"pieces": pieces, "glob": glob, "ep_sq": ep_sq, "legal": zm,
            "win": torch.zeros_like(b["win"][sel]), "qmask": zm, "pol": None, "ptgt": z,
            "pmask": z, "vt": 1.0 - w, "vmask": ~z, "mlt": torch.zeros(k, device=legal.device),
            "mlmask": z}

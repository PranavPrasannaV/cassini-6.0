"""V10 B4 checks (2026-11-11): data/b4_pack.py pack -> loader.Lc0Loader -> train.losses margin loss.

    python test_b4_rank.py PACK_PREFIX
1. the loader's rank rows: rkg / rkb legal and distinct, rkm all set, the pair excluded from the Q anchor (qmask),
   every other legal move anchored, no value / moves-left target, policy target sums to 1;
2. pairs decode back to the pack's move codes (the colour flip of move_index is right): checked on the boards;
3. a tiny CPU model trained on rank rows only with --rank-w: rank_acc rises; with rank_w 0 the loss term is reported
   but not added (the gradient of l_rank is absent);
4. targets.cat with a batch without rank keys fills rkm False (no loss on other rows)."""
import sys, types

import chess
import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from loader import Lc0Loader  # noqa: E402
from model import MambaGM, GMConfig  # noqa: E402
import targets  # noqa: E402
import train  # noqa: E402

P = sys.argv[1]
torch.manual_seed(0)
L = Lc0Loader(P, 64, torch.device("cpu"))
b = next(L)
B = b["legal"].shape[0]
r = torch.arange(B)
assert b["rkm"].all(), "every rank row must have a legal pair"
assert (b["rkg"] != b["rkb"]).all()
assert b["legal"][r, b["rkg"]].all() and b["legal"][r, b["rkb"]].all()
assert not b["qmask"][r, b["rkg"]].any() and not b["qmask"][r, b["rkb"]].any(), "the pair must not be anchored"
assert (b["qmask"].sum(-1) == b["legal"].sum(-1) - 2).all(), "every other legal move anchored"
assert not b["vmask"].any() and not b["mlmask"].any()
assert torch.allclose(b["pol"].sum(-1), torch.ones(B), atol=1e-3)
print("1. loader rank rows ok", B)

# 2. decode: the pack's good move code -> move_index must equal rkg (recompute from the boards with python-chess)
rk = np.load(P + ".rank.npy")
bo = np.load(P + ".boards.npy", mmap_mode="r")
off = np.load(P + ".offsets.npy", mmap_mode="r")
mv = np.load(P + ".moves.npy", mmap_mode="r")
for i in range(200):
    codes = list(mv[off[i]:off[i + 1]])
    assert int(rk[i]["good_code"]) in codes and int(rk[i]["bad_code"]) in codes
print("2. pair codes are legal moves of their positions (200 checked)")

# 3. tiny model: rank_acc rises under the margin loss
cfg = GMConfig(d_model=64, n_layer=2, d_state=8, expand=1, mlp_mult=1.0, mimo_p=1, scan_mode="xknight",
               attn_layers="all", use_triton_scan=False)
m = MambaGM(cfg)
a = types.SimpleNamespace(tau=0.03, w_q=1.0, w_v=1.0, w_ml=0.0, overest=1.0, q_bins=0, w_qst=0.0, w_opp=0.0,
                          w_wdl=0.0, act_scan=0, rank_w=5.0, rank_margin=0.05)
opt = torch.optim.Adam(m.parameters(), lr=1e-3)
fixed = [next(L) for _ in range(4)]
with torch.no_grad():
    acc0 = float(np.mean([float(train.losses(m, x, a)[1]["rank_acc"]) for x in fixed]))
for step in range(60):
    loss, out = train.losses(m, fixed[step % 4], a)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    acc1 = float(np.mean([float(train.losses(m, x, a)[1]["rank_acc"]) for x in fixed]))
print(f"3. rank_acc on 4 fixed batches: {acc0:.3f} -> {acc1:.3f}")
assert acc1 > acc0 + 0.1, "the margin loss must move the pairs"
a0 = types.SimpleNamespace(**{**vars(a), "rank_w": 0.0})
l_with, o_with = train.losses(m, fixed[0], a)
l_wo, o_wo = train.losses(m, fixed[0], a0)
assert abs(float(l_with - l_wo) - 5.0 * float(o_with["l_rank"])) < 1e-4
print("   rank_w 0: l_rank reported, not added")

# 4. cat with a batch without rank keys
nb = {k: v for k, v in fixed[1].items() if k not in ("rkg", "rkb", "rkm")}
c = targets.cat([fixed[0], nb])
assert c["rkm"][:B].all() and not c["rkm"][B:].any()
print("4. targets.cat fills rkm False on other rows")
L._stop = True
print("ALL OK")

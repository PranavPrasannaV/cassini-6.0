"""Checks for the dynamics-training data and trainer:
  (1) DynamicsDataset off-PV deviation augmentation, stackless inter_enc and
      terminal-exact labels,
  (2) DynamicsTrainer value labels from the Eval model rather than null labels,
  (3) step-based LR schedule and full train-state save/resume.

Run from engine/:  python validate_retrain_changes.py
Uses the real data dir and the trained Eval (eval_test.pt) on CPU.
"""

import os, sys, json, shutil, tempfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(0)

from encoding import encoder
from data.dataset import DynamicsDataset

DATA = "data/training"
BS_ID = encoder.move_to_id["[BOARD_START]"]
FAILS = []


def check(name, cond):
    print(("  [PASS] " if cond else "  [FAIL] ") + name)
    if not cond:
        FAILS.append(name)


print("== 1. DynamicsDataset: deviation OFF reproduces legacy PV semantics ==")
ds0 = DynamicsDataset(DATA, deviate_p=0.0)
import chess
rng_idx = [0, 5, 1000, 54321, 999999]
ok_val, ok_cm, ok_hist, ok_tok = True, True, True, True
for k in rng_idx:
    s = ds0[k]
    vm = s["vmask"].numpy(); real = int(vm.sum())
    idx = ds0.valid[k]
    v0 = ds0._cp_to_value(float(ds0.cps[idx]))
    # value_tgt = (-1)^(i+1) * v0 on real steps
    for i in range(real):
        if abs(s["value_tgt"][i].item() - ((-1.0) ** (i + 1)) * v0) > 1e-5:
            ok_val = False
    # legacy cmask: real-1 continuation targets (when encodable)
    if int(s["cmask"].sum()) > max(0, real - 1):
        ok_cm = False
    # stackless: board_enc and every real inter_enc row have no history tokens,
    # so token[1] == [BOARD_START]
    if s["board_enc"][1].item() != BS_ID:
        ok_hist = False
    for i in range(real):
        if s["inter_enc"][i, 1].item() != BS_ID:
            ok_hist = False
    # tokens match the PV moves
    b = chess.Board(ds0.fens[idx])
    for i, uci in enumerate(ds0.pv_lines[idx][:real]):
        mv = chess.Move.from_uci(uci)
        mid = encoder.encode_move(mv)
        if int(s["move_tokens"][i]) != (int(mid) if mid is not None else 0):
            ok_tok = False
        b.push(mv)
check("deviate_p=0: value_tgt == (-1)^(i+1)*v0", ok_val)
check("deviate_p=0: cmask <= real-1", ok_cm)
check("stackless: no history tokens in board_enc/inter_enc", ok_hist)
check("move_tokens match PV encoding", ok_tok)

print("== 2. DynamicsDataset: deviation ON mechanics ==")
ds1 = DynamicsDataset(DATA, deviate_p=1.0)
n_dev, n_checked = 0, 0
ok_mask, ok_legal, ok_term = True, True, True
torch.manual_seed(123)  # drives torch.initial_seed() -> deviation RNG
for k in rng_idx + [7, 42, 4242]:
    s = ds1[k]
    vm = s["vmask"].numpy(); real = int(vm.sum())
    cm = int(s["cmask"].sum())
    idx = ds1.valid[k]
    n_pv_avail = len(ds1.pv_lines[idx][:ds1.max_pv])
    n_checked += 1
    # with deviate_p=1 and >=2 pv moves, continuation targets stop before the
    # legacy count (cm <= real-2), because random moves never supervise policy
    if real >= 2 and cm > real - 2:
        ok_mask = False
    else:
        n_dev += 1
    # replay: every applied move (token) must be decodable+legal in sequence
    b = chess.Board(ds1.fens[idx])
    for i in range(real):
        mv = encoder.decode_move(int(s["move_tokens"][i]))
        if mv is None or not b.is_legal(mv):
            ok_legal = False
            break
        b.push(mv)
    # terminal handling: term_mask only on the last real step, with exact value
    tm = s["term_mask"].numpy()
    if tm.sum() > 0:
        ti = int(tm.argmax())
        if ti != real - 1 or abs(s["term_val"][ti].item()) > 1.0:
            ok_term = False
check(f"deviation masks (cm<=real-2) on {n_dev}/{n_checked} eligible", ok_mask)
# truncation: a deviated line carries at most 2 plies past the deviation. `dev`
# is not visible here, but cm = dev-1 pins it: real <= (cm+1) + 2.
ok_trunc = True
for k in rng_idx + [7, 42, 4242]:
    s = ds1[k]
    real = int(s["vmask"].sum()); cm = int(s["cmask"].sum())
    if real >= 2 and real > cm + 3:
        ok_trunc = False
check("deviated lines truncated (<=2 plies past deviation)", ok_trunc)
check("all applied move tokens replay as legal moves", ok_legal)
check("terminal steps: only last, |v|<=1", ok_term)

print("== 3. Trainer: eval labels differ from null labels + losses finite ==")
from train import DynamicsTrainer
from search_mamba import SearchMambaConfig
vocab = encoder.vocab_size() + 100
scfg = SearchMambaConfig(d_model=48, n_layer=2, d_state=16, n_track_state=4,
                         mimo_p=2, vocab_size=vocab, bidirectional=False)
tr = DynamicsTrainer(DATA, eval_ckpt="eval_test.pt",
                     eval_cfg_path="eval_test_config.json", search_config=scfg,
                     batch_size=4, device="cpu", num_workers=0,
                     value_labels="eval", deviate_p=1.0)
tl, _ = tr.create_dataloader()
batch = next(iter(tl))
loss, parts = tr._loss(batch)
check("loss finite", bool(torch.isfinite(loss)))
check("parts finite", all(np.isfinite(v) for v in parts.values()))
# eval labels must differ from the legacy null labels on deviated lines
with torch.no_grad():
    B, T = batch["move_tokens"].shape
    emb = tr.eval_model.get_embedding(batch["inter_enc"].reshape(B * T, -1))
    wdl = torch.softmax(tr.eval_model.wdl_head(emb).float(), -1)
    v_lab = (wdl[:, 0] - wdl[:, 2]).reshape(B, T)
    diff = ((v_lab - batch["value_tgt"]).abs() * batch["vmask"]).sum() / batch["vmask"].sum()
check(f"eval labels != null labels (mean |diff| = {float(diff):.3f} > 0.02)",
      float(diff) > 0.02)
loss.backward()
check("backward finite", all(torch.isfinite(p.grad).all()
                             for p in tr.search.parameters() if p.grad is not None))

print("== 4. Full train-state save/resume round-trip ==")
tmp = tempfile.mkdtemp()
mp = os.path.join(tmp, "sm_test.pt")
tr2 = DynamicsTrainer(DATA, eval_ckpt="eval_test.pt",
                      eval_cfg_path="eval_test_config.json", search_config=scfg,
                      batch_size=4, device="cpu", num_workers=0,
                      value_labels="eval", deviate_p=0.5)
tr2.model_path = mp
tr2.train(num_epochs=1, max_steps=3, save_every=2, resume=False)
sp = mp.replace(".pt", "_train_state.pt")
check("train state file written", os.path.exists(sp))
st = torch.load(sp, weights_only=True)
check("state has model/opt/sched/gstep", all(k in st for k in ("model", "opt", "sched", "gstep")))
check("gstep saved = 3", int(st["gstep"]) == 3)
# resume with a longer horizon (3 -> 5); re-anchoring T_max prevents cosine wrap
tr3 = DynamicsTrainer(DATA, eval_ckpt="eval_test.pt",
                      eval_cfg_path="eval_test_config.json", search_config=scfg,
                      batch_size=4, device="cpu", num_workers=0,
                      value_labels="eval", deviate_p=0.5)
tr3.model_path = mp
tr3.train(num_epochs=1, max_steps=5, save_every=10, resume=True)
st2 = torch.load(sp, weights_only=True)
check("resumed run advanced gstep 3 -> 5", int(st2["gstep"]) == 5)
check("extended-horizon LR stayed within (0, initial] (no cosine wrap)",
      0.0 < st2["sched"]["_last_lr"][0] <= 1e-4 + 1e-9)
shutil.rmtree(tmp, ignore_errors=True)

print("== 5. Schedule continuity across resume (realistic long horizon) ==")
# The resume path train() uses: T_max=100, stop at 40, save/load state, continue
# to 80. The LR must decrease strictly and match an uninterrupted schedule exactly.
from train import make_warmup_cosine
net = torch.nn.Linear(4, 4)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
s1 = make_warmup_cosine(opt, total_steps=100, base_lr=1e-4, warmup_steps=5)
lrs_ref = []
for _ in range(80):
    opt.step(); s1.step(); lrs_ref.append(s1.get_last_lr()[0])
# interrupted copy, resumed the way train() resumes
net2 = torch.nn.Linear(4, 4)
opt2 = torch.optim.AdamW(net2.parameters(), lr=1e-4)
s2 = make_warmup_cosine(opt2, total_steps=100, base_lr=1e-4, warmup_steps=5)
lrs_int = []
for _ in range(40):
    opt2.step(); s2.step(); lrs_int.append(s2.get_last_lr()[0])
saved = {"opt": opt2.state_dict(), "sched": s2.state_dict()}
net3 = torch.nn.Linear(4, 4)
opt3 = torch.optim.AdamW(net3.parameters(), lr=1e-4)
s3 = make_warmup_cosine(opt3, total_steps=100, base_lr=1e-4, warmup_steps=5)
opt3.load_state_dict(saved["opt"]); s3.load_state_dict(saved["sched"])
for _ in range(40):
    opt3.step(); s3.step(); lrs_int.append(s3.get_last_lr()[0])
max_dev = max(abs(a - b) for a, b in zip(lrs_ref, lrs_int))
check(f"warmup+cosine: resumed LR curve == uninterrupted (max dev {max_dev:.2e})",
      max_dev < 1e-12)
check("warmup rises then cosine strictly decreases through the resume boundary",
      lrs_int[0] < lrs_int[4]
      and all(lrs_int[i] > lrs_int[i + 1] for i in range(35, 45)))

print()
print("=" * 60)
if FAILS:
    print(f"RESULT: {len(FAILS)} FAILURES: {FAILS}")
    sys.exit(1)
print("RESULT: ALL CHECKS PASSED")

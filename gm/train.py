"""Train MambaGM on grouped ChessBench positions (DDP, bf16, resumable across pre-emption).

    torchrun --nproc_per_node 4 train.py --name gm768 --data /mnt/data/train \
        --val /mnt/data/val --d-model 768 --layers 16 --batch 1024 --steps 400000

Losses, per position with Stockfish win probabilities w_i over its legal moves:
  policy  cross-entropy to softmax((w_i - max w) / tau) over legal moves
  q       binary cross-entropy of sigmoid(q_i) against w_i, every legal move
  value   HL-Gauss cross-entropy against max_i w_i (64 bins on [0, 1])

Checkpoints go to /mnt/ckpt/RUN and to blob ckpt/RUN/ every --ckpt-every steps; a restarted
run pulls ckpt/RUN/latest.pt from blob and continues from that step.

Options beyond the base model:
  --warm RUN/stepA,RUN/stepB,...  start from the average of these blob checkpoints (weights
        only, fresh optimiser; parameters the new options add start at their zero/identity
        init with --new-lr-mult x the LR); the data cursor continues where the source stopped
  --tactics --smolgen-every K --q-bins N --mlh   model options (model.py docstring)
  --scan-mode M     scan topology: seq (default) / rays / half / xseq / xrays / xknight (model.py docstring)
  --n-global G      1 or 2 global tokens at the ends of every scan (model.py docstring; 0 = off)
  --phase-init P    rotation phases start ~ U(-P, P) instead of 0, where their gradient is 0 (0 = off)
  --wd-ssm-exempt   no weight decay on the SSM's A_log_mag / A_phase / A_log / track_theta
  --bc-bias         Mamba-3's learnable B/C bias after BCNorm, init 1 (model.GMConfig.bc_bias)
  --excl-scan       exclusive line-of-sight read in the ray scan modes (model.GMConfig.excl_scan)
  --ray-reset F     state reset at occupied squares in F of each line-family group's channels (0 = off)
  --perm-groups K   per-sample scan groups replacing the last knight chains, e.g. kown,kopp (king spirals) or
                    plist,plist (pieces by value) (model.GMConfig.perm_groups; "" = off)
  --schedule wsd    warmup, hold, then 1-sqrt decay to 0 over the last --decay-frac of steps
  --ema D           an EMA of the weights (fp32), saved as ck["ema"] and validated too
  --overest X       Q-loss weight X on moves whose predicted value exceeds the target
  --child-frac F    value-only rows for the positions after a random legal move (targets.py)
  --lc0 PREFIX --lc0-frac F   F of every batch from an Lc0 pack (visit-count policy, best and
        played move values, root/result value, moves left); its own resume cursor
  --lc0-qmin S      t1_pack packs: Q targets only on moves holding >= S of the root visits (0 = all visited)
  --tb PREFIX --tb-frac F     F of every batch from exact-tablebase endgames (data/tb_gen.py)
  --bt4 PREFIX    distillation: the ChessBench rows come only from the train positions Leela's
        BT4 labelled (loader.Bt4Loader), with BT4's policy as the policy target and Stockfish's
        Q and value targets; its own cursor from 0. --bt4-parts names the label parts (blob
        bt4pack/) that are fetched and merged into PREFIX before training
  --bt4-q {sf,bt4,mix} --bt4-v {sf,bt4,mix} --bt4-mix F   the Q and value teachers on a --topk
        pack. sf = Stockfish (default); bt4 = BT4's child-evaluated Q on its top-K moves / its
        W/D/L; mix = F * BT4 + (1 - F) * Stockfish where both exist (Q: Stockfish alone on the
        other moves)
  --train-only PREFIXES   only parameters whose names start with one of these (comma list) learn;
        e.g. policy. = the policy head on a frozen trunk, Q and value outputs exactly the warm start's
"""
import argparse, json, math, os, subprocess, sys, time

# the fastest scan launch setting on A100 (gm/bench2.py): BD=16, 4 warps
os.environ.setdefault("CM_SCAN_BD", "16")
os.environ.setdefault("CM_SCAN_WARPS", "4")

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MambaGM, GMConfig, NUM_MOVES, ML_BINS, hl_gauss_target, ml_scale, value_from_bins  # noqa: E402
from loader import Bt4Loader, GroupedLoader, Lc0Loader, decode, fixed_batches  # noqa: E402
import targets  # noqa: E402

NEG = -1e9


def prof_summary(prof, wall, steps, top=80):
    """A torch.profiler run -> one log row: wall seconds; the device-side events (kernels, memcpy / memset; CPU ops
    also carry the device time of what they launch, so only device events are summed) by self time; the top CPU ops by
    self CPU time (launch overhead, graph breaks)."""
    from torch.autograd import DeviceType
    av = list(prof.key_averages())
    kern = sorted((e for e in av if e.device_type != DeviceType.CPU and e.self_device_time_total > 0),
                  key=lambda e: -e.self_device_time_total)
    cpu = sorted((e for e in av if e.device_type == DeviceType.CPU), key=lambda e: -e.self_cpu_time_total)
    return {"kind": "prof", "steps": steps, "wall_s": wall,
            "device_s": sum(e.self_device_time_total for e in kern) / 1e6,
            "kernels": [{"op": e.key[:160], "self_ms": e.self_device_time_total / 1e3, "count": int(e.count)}
                        for e in kern[:top]],
            "cpu_ops": [{"op": e.key[:160], "self_cpu_ms": e.self_cpu_time_total / 1e3,
                         "device_ms": e.device_time_total / 1e3, "count": int(e.count)} for e in cpu[:40]]}


def cursor_rows_b(pa, pw, cb_rank):
    """--cursor-rows: the ChessBench rows per rank per step a checkpoint's data_pos counts in (pa = its
    args, pw = its world), or 0 when that equals this run's cb_rank (nothing to convert)."""
    pr = pa["batch"] // pw
    b = pr - sum(int(round(pa.get(f, 0) * pr)) for k, f in (("lc0", "lc0_frac"), ("tb", "tb_frac"), ("lc0b", "lc0b_frac"))
                 if pa.get(k))
    return 0 if b == cb_rank else b


def args_():
    p = argparse.ArgumentParser()
    # --name, not --run: torchrun 2.13 reads "--run" as an ambiguous abbreviation of its own
    # --run-path even after the script name
    p.add_argument("--name", dest="run", required=True)
    p.add_argument("--data", required=True, help="packed train prefix")
    p.add_argument("--val", default="", help="packed validation prefix")
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--layers", type=int, default=16)
    p.add_argument("--d-state", type=int, default=16)
    p.add_argument("--expand", type=int, default=1)
    p.add_argument("--mlp-mult", type=float, default=2.75, help="SwiGLU hidden = mult x d_model (model.GMConfig default 2.75)")
    p.add_argument("--mimo-p", type=int, default=4, help="B/C channels per state (model.GMConfig default 4; summed before the scan)")
    p.add_argument("--orders", type=int, default=4, help="scan orders cycled over layers")
    p.add_argument("--scan-mode", default="seq", help="scan topology, one of model.SCAN_MODES (default seq)")
    p.add_argument("--conv2d", type=int, default=0, help="depthwise KxK board convolution per layer (model.GMConfig.conv2d)")
    p.add_argument("--dt-range", default="", help="LO,HI: on a fresh start, re-draw every dt bias log-uniform on [LO, HI] (default init 0.001,0.1)")
    p.add_argument("--bt4-stream-merge", action="store_true", help="merge the BT4 parts one at a time to save disk; read by the job launcher, no effect in this script")
    p.add_argument("--cursor-rows", action="store_true", help="on a resume whose ChessBench / BT4 rows per rank per step differ from the checkpoint's (e.g. --lc0 added mid-run), convert that loader's cursor by rows within its epoch (none replayed, under one batch skipped) instead of reusing its batch count")
    p.add_argument("--bt4-subset", type=int, default=0, help="train on a fixed uniform random subset of N BT4 positions (0 = all)")
    p.add_argument("--bt4-first", type=int, default=0, help="two-phase start: epoch 0 takes BT4 positions [0, N) first, in the order a run on those alone takes them, then the rest (0 = off)")
    p.add_argument("--log-gnorm", action="store_true", help="log the mean pre-clip gradient norm of each 100-step train row (gnorm)")
    p.add_argument("--stop-step", type=int, default=0, help="two-phase start: end cleanly after the checkpoint at this step (a multiple of 10 x --ckpt-every, below --steps); a later job of the same --name resumes there (0 = off)")
    p.add_argument("--bt4-ml", action="store_true", help="use BT4's moves-left output as the --mlh target (Bt4Loader ml_src=bt4)")
    p.add_argument("--ray-train", action="store_true",
                   help="ray scan modes: use the fused ray training op (model.RAY_TRAIN; same as CM_RAY_TRAIN=1)")
    p.add_argument("--n-global", type=int, default=0, help="global tokens at the ends of every scan (1 or 2; 0 = none)")
    p.add_argument("--phase-init", type=float, default=0.0, help="rotation phases ~ U(-P, P) at init (0 = off)")
    p.add_argument("--aux-heads", default="", help="auxiliary heads, comma list of qst, opp "
                   "(model.GMConfig.aux_heads; needs --lc0-aux7)")
    p.add_argument("--w-qst", type=float, default=0.25, help="weight of the short-term value (qst) loss")
    p.add_argument("--w-opp", type=float, default=0.15, help="weight of the opponent-reply policy (opp) loss")
    p.add_argument("--lc0-aux7", action="store_true", help="--lc0 is a V7 pack; its lc7 rows feed the aux heads")
    p.add_argument("--lc0b", default="", help="a second Lc0-format pack (e.g. Stockfish labels from data/c4_pack.py)")
    p.add_argument("--lc0b-frac", type=float, default=0.1, help="share of each batch from --lc0b")
    p.add_argument("--lc0b-root-w", type=float, default=1.0, help="--lc0b value target: root_q vs game result")
    p.add_argument("--attn-layers", default="", help="self-attention layers (model.GMConfig.attn_layers: every:K, all, "
                   "or a comma list); '' = none")
    p.add_argument("--attn-heads", type=int, default=0, help="attention heads (0 = d_model // 32)")
    p.add_argument("--ssd-layers", default="", help="Ray-SSD: layers whose mixer is the dual-form ray SSM "
                   "(model.GMConfig.ssd_layers: every:K, all, or a comma list; needs a ray scan mode); '' = none")
    p.add_argument("--ssd-hp", type=int, default=1, help="SSD heads per line family")
    p.add_argument("--ssd-los", type=float, default=0.0, help="share of each sliding family's SSD heads "
                   "that read only along their line of sight")
    p.add_argument("--ssd-bc", type=int, default=1, help="SSD B / C groups (1, or the number of line families)")
    p.add_argument("--ssd-ng", type=int, default=1, help="SSD decay groups on the state axis (1 = one decay per head)")
    p.add_argument("--ssd-ci", type=int, default=0, help="SSD per-channel input step, rank of its dt projection "
                   "(0 = off: the head's dt)")
    p.add_argument("--wd-ssm-exempt", action="store_true", help="no weight decay on A_log_mag / A_phase / A_log / track_theta")
    p.add_argument("--bc-bias", action="store_true", help="Mamba-3's B/C bias after BCNorm, init 1 (model.GMConfig.bc_bias)")
    p.add_argument("--excl-scan", action="store_true", help="exclusive line-of-sight read in the ray scan modes (model.GMConfig.excl_scan)")
    p.add_argument("--ray-reset", type=float, default=0.0, help="share of each line-family group's channels "
                   "whose state resets at occupied squares (model.GMConfig.ray_reset)")
    p.add_argument("--perm-groups", default="", help="per-sample scan groups replacing the last knight "
                   "chains, e.g. kown,kopp or plist,plist (model.GMConfig.perm_groups)")
    p.add_argument("--batch", type=int, default=1024, help="global batch")
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=0.03, help="policy target temperature (win prob)")
    p.add_argument("--w-q", type=float, default=1.0)
    p.add_argument("--w-v", type=float, default=1.0)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-batches", type=int, default=40)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--prof-steps", type=int, default=0, help="profile this many training steps from step 300 "
                   "(torch.profiler; one 'prof' row in log.jsonl); 0 = off")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--seed", type=int, default=-1,
                   help="torch.manual_seed(N) before the model is built: init only, not the data order (-1 = unset)")
    p.add_argument("--init", default="", help="start from run INIT's latest checkpoint (weights, "
                   "optimizer, step) instead of from scratch; INIT = RUN/stepNNNNNNN "
                   "takes that saved step instead (ckpt/RUN/stepNNNNNNN.pt)")
    p.add_argument("--cooldown", type=int, default=0, help="with --init: decay the LR from INIT's "
                   "current value to ~0 over this many steps (1-sqrt shape), then stop")
    # options described in the module docstring
    p.add_argument("--warm", default="", help="comma list of blob checkpoints RUN/stepNNNNNNN to average")
    p.add_argument("--new-lr-mult", type=float, default=3.0)
    p.add_argument("--tactics", action="store_true")
    p.add_argument("--smolgen-every", type=int, default=0)
    p.add_argument("--q-bins", type=int, default=0)
    p.add_argument("--mlh", action="store_true")
    p.add_argument("--schedule", default="cosine", choices=["cosine", "wsd"])
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--ema", type=float, default=0.0)
    p.add_argument("--overest", type=float, default=1.0)
    p.add_argument("--child-frac", type=float, default=0.0)
    p.add_argument("--w-ml", type=float, default=0.1)
    p.add_argument("--ckpt-root", default="/mnt/ckpt")
    p.add_argument("--lc0", default="", help="Lc0 pack prefix (data/lc0_v6.py) mixed into every batch")
    p.add_argument("--lc0-frac", type=float, default=0.25, help="share of each batch from --lc0")
    p.add_argument("--lc0-root-w", type=float, default=0.75, help="Lc0 value target: root_q vs game result")
    p.add_argument("--lc0-qmin", type=float, default=0.0,
                   help="data/t1_pack.py packs: per-move Q targets only on moves with at least this root visit share")
    p.add_argument("--tb", default="", help="tablebase pack prefix (data/tb_gen.py) mixed into every batch")
    p.add_argument("--tb-frac", type=float, default=0.04)
    p.add_argument("--bt4", default="", help="BT4 policy pack (loader.bt4_merge) over train positions")
    p.add_argument("--bt4-parts", default="", help="comma list of bt4pack/ label parts (fetched by the job launcher)")
    p.add_argument("--bt4-q", default="sf", choices=("sf", "bt4", "mix"), help="Q teacher on the BT4 rows")
    p.add_argument("--bt4-v", default="sf", choices=("sf", "bt4", "mix"), help="value teacher on the BT4 rows")
    p.add_argument("--bt4-mix", type=float, default=0.5, help="BT4's weight in the mix targets")
    p.add_argument("--train-only", default="", help="comma list of parameter-name prefixes that learn")
    return p.parse_args()


def blob_url():
    path = os.path.expanduser("~/.gm_url")
    return open(path).read().strip().split("?", 1) if os.path.exists(path) else (None, None)


def azcopy(src, dst):
    return subprocess.run(["/mnt/bin/azcopy", "copy", src, dst, "--log-level", "ERROR"],
                          capture_output=True, text=True).returncode == 0


QL = 80              # Q-bin targets per row (--q-bins): legal moves beyond this are dropped


def losses(model, b, a):
    """b: a targets.py batch dict; a: the run's args (tau, w_q, w_v, w_ml, overest, q_bins).
    Losses per row type follow the masks; the metrics are over ChessBench-style rows."""
    legal, win, qmask = b["legal"], b["win"], b["qmask"]
    q_idx = qmask.float().topk(QL, -1).indices if a.q_bins else None
    with torch.autocast(legal.device.type, dtype=torch.bfloat16):
        o = model(b["pieces"], b["glob"], b["ep_sq"], q_idx=q_idx, extras=True)
    pl, ql, vl = o["pol"].float(), o["q"].float(), o["value"].float()
    pm, vm = b["pmask"].float(), b["vmask"].float()
    best = win.masked_fill(~legal, -1.0).amax(-1)
    tgt = ((win - best.unsqueeze(1)) / a.tau).masked_fill(~legal, NEG).softmax(-1)
    if b["pol"] is not None:
        tgt = torch.where(b["ptgt"].unsqueeze(1), b["pol"], tgt)
    logp = pl.masked_fill(~legal, NEG).log_softmax(-1)
    l_pol = (-(tgt * logp).sum(-1) * pm).sum() / pm.sum().clamp_min(1)
    over = a.overest - 1.0
    if a.q_bins:
        qb = o["qbins"]
        tw, m = win.gather(1, q_idx), qmask.gather(1, q_idx).float()
        t = hl_gauss_target(tw.reshape(-1), bins=a.q_bins).view(*tw.shape, a.q_bins)
        ce = -(t * qb.log_softmax(-1)).sum(-1)
        pred = model_expect(qb)
        wgt = m * (1 + over * (pred > tw).float())
        l_q = (ce * wgt).sum() / m.sum().clamp_min(1)
    else:
        bce = F.binary_cross_entropy_with_logits(ql, win, reduction="none")
        qm = qmask.float()
        wgt = qm * (1 + over * (torch.sigmoid(ql) > win).float())
        l_q = (bce * wgt).sum() / qm.sum().clamp_min(1)
    l_v = (-(hl_gauss_target(b["vt"]) * vl.log_softmax(-1)).sum(-1) * vm).sum() / vm.sum().clamp_min(1)
    loss = l_pol + a.w_q * l_q + a.w_v * l_v
    out = {"l_pol": l_pol, "l_q": l_q, "l_v": l_v}
    if "mlh" in o:
        mm = b["mlmask"].float()
        mt = hl_gauss_target(ml_scale(b["mlt"]), bins=ML_BINS)
        l_ml = (-(mt * o["mlh"].float().log_softmax(-1)).sum(-1) * mm).sum() / mm.sum().clamp_min(1)
        loss = loss + a.w_ml * l_ml
        out["l_ml"] = l_ml
    if "qst" in o and "qst" in b:                   # short-term value (Lc0 V7 rows)
        sm = b["qstmask"].float()
        l_qst = (-(hl_gauss_target(b["qst"]) * o["qst"].float().log_softmax(-1)).sum(-1) * sm).sum() / sm.sum().clamp_min(1)
        loss = loss + a.w_qst * l_qst
        out["l_qst"] = l_qst
    if "opp" in o and "oppt" in b:                  # the opponent's reply (KataGo's auxiliary policy)
        om = b["oppmask"].float()
        lp = o["opp"].float().log_softmax(-1).gather(1, b["oppt"].unsqueeze(1)).squeeze(1)
        l_opp = (-lp * om).sum() / om.sum().clamp_min(1)
        loss = loss + a.w_opp * l_opp
        out["l_opp"] = l_opp
    with torch.no_grad():
        # rows with a Stockfish label on every legal move (ChessBench, tablebase and BT4 rows; not
        # Lc0 rows, whose Q targets cover the best and played moves only)
        cb = (b["pmask"] & legal.any(-1) & (qmask == legal).all(-1)).float()
        n = cb.sum().clamp_min(1)
        pa = pl.masked_fill(~legal, NEG).argmax(-1)
        if b["pol"] is not None:
            # agreement with the explicit policy target's top move (BT4 / Lc0 rows)
            dm = (b["ptgt"] & legal.any(-1)).float()
            out["dist_top1"] = ((pa == b["pol"].argmax(-1)).float() * dm).sum() / dm.sum().clamp_min(1)
        qa = ql.masked_fill(~legal, NEG).argmax(-1)
        wa = win.masked_fill(~legal, -1.0).argmax(-1)
        r = torch.arange(len(pa), device=pa.device)
        qe = torch.sigmoid(ql)
        out.update({"pol_top1": ((pa == wa).float() * cb).sum() / n,
                    "q_top1": ((qa == wa).float() * cb).sum() / n,
                    # regret: win probability given up by playing the head's choice vs the best move
                    "pol_regret": ((best - win[r, pa]) * cb).sum() / n,
                    "q_regret": ((best - win[r, qa]) * cb).sum() / n,
                    "v_mae": ((value_from_bins(vl) - b["vt"]).abs() * vm).sum() / vm.sum().clamp_min(1),
                    "q_mae": ((qe - win).abs() * qmask * cb.unsqueeze(1)).sum()
                             / (qmask * cb.unsqueeze(1)).sum().clamp_min(1)})
    return loss, out


def init_src(init):
    """--init's blob path: RUN -> ckpt/RUN/latest.pt; RUN/stepNNNNNNN -> ckpt/RUN/stepNNNNNNN.pt (a fork from a
    saved step, e.g. the last constant-LR checkpoint before a WSD decay)."""
    run, _, st = init.partition("/")
    if st:
        assert run and st.startswith("step") and st[4:].isdigit() and "/" not in st, init
        return f"ckpt/{run}/{st}.pt"
    return f"ckpt/{init}/latest.pt"


def model_expect(qb):
    nb = qb.shape[-1]
    c = (torch.arange(nb, device=qb.device, dtype=torch.float32) + 0.5) / nb
    return (qb.softmax(-1) * c).sum(-1)


def warm_start(a, model, base, sas, ck_dir, rank, ddp):
    """--warm: average the listed blob checkpoints into ck_dir/start.pt (rank 0, also copied to
    blob ckpt/RUN/start.pt for the record), load it non-strictly. Returns (new parameter names,
    data cursor continuing the source run's stream at this run's batch size)."""
    start = os.path.join(ck_dir, "start.pt")
    if rank == 0:
        avg, meta = None, []
        for spec in a.warm.split(","):
            spec = spec.strip()
            if os.path.exists(spec):                 # a local file (tests)
                local, tmp = spec, False
            else:
                run, name = spec.split("/")
                local, tmp = os.path.join(ck_dir, f"warm_{run}_{name}.pt"), True
                if not os.path.exists(local) and not azcopy(f"{base}/ckpt/{run}/{name}.pt?{sas}", local):
                    raise SystemExit(f"--warm: could not fetch ckpt/{run}/{name}.pt")
            ck = torch.load(local, map_location="cpu", weights_only=False)
            sd = {k: v.float() for k, v in ck["model"].items()}
            avg = sd if avg is None else {k: avg[k] + sd[k] for k in avg}
            meta.append({"src": spec, "step": ck["step"], "data_pos": ck.get("data_pos", ck["step"]),
                         "batch": ck.get("args", {}).get("batch", a.batch)})
            if tmp:
                os.remove(local)
        avg = {k: v / len(meta) for k, v in avg.items()}
        torch.save({"model": avg, "warm": meta}, start + ".tmp"); os.replace(start + ".tmp", start)
        if base:
            azcopy(start, f"{base}/ckpt/{a.run}/start.pt?{sas}")
    if ddp:
        dist.barrier()
    st = torch.load(start, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(st["model"], strict=False)
    if unexpected:
        raise SystemExit(f"--warm: checkpoint keys the model lacks: {unexpected[:5]}")
    last = max(st["warm"], key=lambda m: m["step"])
    if rank == 0:
        print(f"warm start from the average of {[m['src'] for m in st['warm']]}; "
              f"{len(missing)} new tensors", flush=True)
    return list(missing), last["data_pos"] * last["batch"]


def main():
    a = args_()
    if a.stop_step and not (0 < a.stop_step < a.steps and a.stop_step % (a.ckpt_every * 10) == 0):
        raise SystemExit(f"--stop-step must be below --steps and a multiple of 10 x --ckpt-every, got {a.stop_step}")
    if a.bt4_first and not a.bt4:
        raise SystemExit("--bt4-first needs --bt4")
    if a.aux_heads and not a.lc0_aux7:     # the aux heads' targets come from V7 Lc0 rows only
        raise SystemExit("--aux-heads needs --lc0-aux7")
    if a.lc0_aux7 and not a.lc0:
        raise SystemExit("--lc0-aux7 needs --lc0")
    if a.ray_train:                     # opt-in: the fused ray training op in grouped_mamba
        import model as _model
        _model.RAY_TRAIN = True
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if a.seed >= 0:                    # seeds the init only; the data order is shared
        torch.manual_seed(a.seed)
    cfg = GMConfig(d_model=a.d_model, n_layer=a.layers, d_state=a.d_state, expand=a.expand,
                   mlp_mult=a.mlp_mult, mimo_p=a.mimo_p,
                   n_orders=a.orders,
                   use_triton_scan=dev.type == "cuda", grad_checkpoint=a.grad_ckpt,
                   tactics=a.tactics, smolgen_every=a.smolgen_every, q_bins=a.q_bins, mlh=a.mlh,
                   scan_mode=a.scan_mode, n_global=a.n_global, phase_init=a.phase_init, conv2d=a.conv2d,
                   bc_bias=a.bc_bias, excl_scan=a.excl_scan, ray_reset=a.ray_reset, perm_groups=a.perm_groups,
                   attn_layers=a.attn_layers, attn_heads=a.attn_heads, aux_heads=a.aux_heads,
                   ssd_layers=a.ssd_layers, ssd_hp=a.ssd_hp, ssd_los=a.ssd_los, ssd_bc=a.ssd_bc,
                   ssd_ng=a.ssd_ng, ssd_ci=a.ssd_ci)
    model = MambaGM(cfg).to(dev)
    if a.dt_range:
        # Mamba's dt-bias init (engine/mamba.py) on another range; a fresh run's start only (a resume or a warm
        # start loads over it). Own generator, so every DDP rank draws the same values.
        lo, hi = (float(x) for x in a.dt_range.split(","))
        gen = torch.Generator().manual_seed(20261016)
        with torch.no_grad():
            for layer in model.layers:
                if layer.mamba is None:                  # an attention layer
                    continue
                bias = layer.mamba.dt_proj.bias
                dt = torch.exp(torch.rand(bias.numel(), generator=gen) * (math.log(hi) - math.log(lo)) + math.log(lo))
                bias.copy_((dt + torch.log(-torch.expm1(-dt))).to(bias))
    nparams = sum(p.numel() for p in model.parameters())

    ck_dir = os.path.join(a.ckpt_root, a.run); os.makedirs(ck_dir, exist_ok=True)
    base, sas = blob_url()
    step = 0
    data_pos = 0      # training batches this rank has consumed: the loader's resume cursor
    latest = os.path.join(ck_dir, "latest.pt")
    if rank == 0 and base:
        # take blob's checkpoint unless this node holds a newer one. A node's temp disk can keep
        # an older latest.pt of this run (it ran here, moved on and came back); resuming from it
        # would repeat steps and overwrite blob with the older line
        def step_of(p):
            return torch.load(p, map_location="cpu", weights_only=False)["step"]
        got = latest + ".blob"
        if azcopy(f"{base}/ckpt/{a.run}/latest.pt?{sas}", got) and os.path.exists(got):
            if not os.path.exists(latest) or step_of(got) > step_of(latest):
                os.replace(got, latest)
                # the run's log history goes with it: a resumed run appends to it, and uploading
                # a fresh or stale local log would overwrite the history in blob
                azcopy(f"{base}/ckpt/{a.run}/log.jsonl?{sas}", os.path.join(ck_dir, "log.jsonl"))
            else:
                os.remove(got)
        if os.path.exists(latest) and not os.path.exists(os.path.join(ck_dir, "log.jsonl")):
            azcopy(f"{base}/ckpt/{a.run}/log.jsonl?{sas}", os.path.join(ck_dir, "log.jsonl"))
    if ddp:
        dist.barrier()
    fresh = not os.path.exists(latest)
    if fresh and a.init:
        # a cooldown fork: take INIT's state once; from then on this run resumes from its own
        if rank == 0 and base:
            azcopy(f"{base}/{init_src(a.init)}?{sas}", latest + ".init")
            # keep the starting point in blob too (start.pt): the before/after comparison needs it
            azcopy(latest + ".init", f"{base}/ckpt/{a.run}/start.pt?{sas}")
            os.replace(latest + ".init", latest)
        if ddp:
            dist.barrier()
    per_rank = a.batch // world
    n_lc0 = int(round(a.lc0_frac * per_rank)) if a.lc0 else 0
    n_tb = int(round(a.tb_frac * per_rank)) if a.tb else 0
    n_lc0b = int(round(a.lc0b_frac * per_rank)) if a.lc0b else 0
    cb_rank = per_rank - n_lc0 - n_tb - n_lc0b  # ChessBench rows per rank per step
    data_pos_lc0 = data_pos_tb = data_pos_lc0b = 0
    ck = torch.load(latest, map_location="cpu", weights_only=False) if os.path.exists(latest) else None
    new_keys = []
    if ck is not None:
        new_keys = ck.get("new_keys", [])
        if a.bt4_first and ck.get("world", world) != world:     # the data cursor counts per-rank batches
            raise SystemExit(f"--bt4-first resume: checkpoint written by world {ck['world']}, this job has {world}")
    elif a.warm:
        new_keys, consumed = warm_start(a, model, base, sas, ck_dir, rank, ddp)
        data_pos = consumed // (cb_rank * world)       # continue the source run's stream
        if a.bt4:
            data_pos = 0                               # a new stream: the BT4-labelled positions

    if a.train_only:
        # everything else frozen: no gradient, so the optimiser and the EMA (a lerp) leave it exact
        keep = tuple(x for x in a.train_only.split(",") if x)
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(keep))
        if rank == 0:
            print(f"training only {a.train_only}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
                  f"of {nparams:,} params", flush=True)

    # parameter groups: weight decay on matrices (not the square embedding); parameters that new
    # options added to a warm-started model learn at --new-lr-mult x the LR
    groups = {}
    nk = set(new_keys)
    for n, p in model.named_parameters():
        wd = a.wd if (p.dim() >= 2 and "square" not in n) else 0.0
        if a.wd_ssm_exempt and n.rsplit(".", 1)[-1] in ("A_log_mag", "A_phase", "A_log", "track_theta"):
            wd = 0.0                        # the decay rates and phases are not weights to shrink
        mult = a.new_lr_mult if n in nk else 1.0
        groups.setdefault((wd, mult), []).append(p)
    opt = torch.optim.AdamW([{"params": ps, "weight_decay": wd, "mult": mult}
                             for (wd, mult), ps in sorted(groups.items())],
                            lr=a.lr, betas=(0.9, 0.95), fused=dev.type == "cuda")
    ema = [p.detach().clone().float() for p in model.parameters()] if a.ema else None

    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        if ema is not None:
            src = ck.get("ema") or dict(model.named_parameters())
            ema = [src[n].detach().to(dev).float().clone() for n, _ in model.named_parameters()]
        # a checkpoint without a data cursor: continue at batch `step` of the stream, which is past
        # every batch it can have consumed
        data_pos = ck.get("data_pos", step)
        data_pos_lc0 = ck.get("data_pos_lc0", 0)
        data_pos_tb = ck.get("data_pos_tb", 0)
        data_pos_lc0b = ck.get("data_pos_lc0b", 0)
        if a.cooldown:
            prev = ck.get("args", {})
            if "cd_s0" in prev:                  # resuming the fork itself
                a.cd_s0, a.cd_lr0 = prev["cd_s0"], prev["cd_lr0"]
            else:                                # first start: INIT's schedule at its step
                lr, wu, n = prev["lr"], prev["warmup"], prev["steps"]
                frac = min(1.0, (step - wu) / max(1, n - wu))
                lr0 = 1e-5 + 0.5 * (lr - 1e-5) * (1 + math.cos(math.pi * frac))
                if prev.get("schedule") == "wsd":    # a WSD INIT's own LR at its step (constant before its decay)
                    d0 = n * (1 - prev.get("decay_frac", 0.2))
                    lr0 = (lr * (step + 1) / wu if step < wu else lr if step < d0
                           else max(1e-7, lr * (1 - math.sqrt(min(1.0, (step - d0) / max(1, n - d0))))))
                a.cd_s0, a.cd_lr0 = step, lr0
            a.steps = a.cd_s0 + a.cooldown
        if rank == 0:
            print(f"resumed {a.run} at step {step}"
                  + (f" (cooldown from step {a.cd_s0}, lr {a.cd_lr0:.3g} -> 0 by {a.steps})" if a.cooldown else ""),
                  flush=True)
    elif a.cooldown:
        raise SystemExit("--cooldown needs --init with a checkpoint to start from")
    elif ema is not None:
        ema = [p.detach().clone().float() for p in model.parameters()]   # after the warm load
    fwd = model if a.no_compile else torch.compile(model)
    if ddp:
        fwd = torch.nn.parallel.DistributedDataParallel(fwd, device_ids=[dev.index])

    if a.bt4_ml and not (a.mlh and a.bt4):
        raise SystemExit("--bt4-ml needs --mlh and --bt4")
    # --cursor-rows: the batch size the checkpoint's data_pos counts in, when this resume changed it (else 0)
    start_b = (cursor_rows_b(ck["args"], ck.get("world", world), cb_rank)
               if a.cursor_rows and ck is not None and "args" in ck else 0)
    train = (Bt4Loader(a.bt4, a.data, cb_rank, dev, q_src=a.bt4_q, v_src=a.bt4_v, mix=a.bt4_mix,
                       **({"ml_src": "bt4"} if a.bt4_ml else {}), **({"subset": a.bt4_subset} if a.bt4_subset else {}),
                       **({"first": a.bt4_first} if a.bt4_first else {}),
                       rank=rank, world=world, start=data_pos, start_b=start_b) if a.bt4
             else GroupedLoader(a.data, cb_rank, dev, rank=rank, world=world, start=data_pos, start_b=start_b))
    if start_b:
        if rank == 0:
            print(f"--cursor-rows: data cursor {data_pos:,} batches of {start_b} rows -> {train.start:,} batches of "
                  f"{cb_rank} (epoch {train.start // train.per_epoch}, batch {train.start % train.per_epoch:,})", flush=True)
        data_pos = train.start
    lc0 = (Lc0Loader(a.lc0, n_lc0, dev, w_root=a.lc0_root_w, qmin=a.lc0_qmin, rank=rank, world=world, start=data_pos_lc0,
                     **({"aux7": True} if a.lc0_aux7 else {}))
           if n_lc0 else None)
    lc0b = (Lc0Loader(a.lc0b, n_lc0b, dev, w_root=a.lc0b_root_w, rank=rank, world=world, start=data_pos_lc0b)
            if n_lc0b else None)
    tbl = GroupedLoader(a.tb, n_tb, dev, seed=1, rank=rank, world=world, start=data_pos_tb) if n_tb else None
    # fixed validation batches: every check scores the same positions, so the val log is a trend
    val = fixed_batches(a.val, per_rank, a.val_batches, rank, world) if a.val else None
    if rank == 0:
        print(f"MambaGM d={a.d_model} L={a.layers} N={a.d_state} ex={a.expand}: "
              f"{nparams/1e6:.1f}M params | train positions {train.n:,} | world {world} | "
              f"batch {a.batch} | steps {a.steps} | data cursor batch {data_pos:,} "
              f"(epoch {train.epoch}, batch {train.skip:,} of {train.per_epoch:,})"
              + (f" | v2: tactics={a.tactics} smolgen_every={a.smolgen_every} q_bins={a.q_bins} "
                 f"mlh={a.mlh} ema={a.ema} overest={a.overest} child={a.child_frac} "
                 f"new tensors={len(new_keys)}" if (a.warm or new_keys) else ""), flush=True)
        log = open(os.path.join(ck_dir, "log.jsonl"), "a")

    def lr_at(s):
        if a.cooldown:
            return max(1e-7, a.cd_lr0 * (1 - math.sqrt(min(1.0, (s - a.cd_s0) / a.cooldown))))
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        if a.schedule == "wsd":
            d0 = a.steps * (1 - a.decay_frac)
            if s < d0:
                return a.lr
            return max(1e-7, a.lr * (1 - math.sqrt(min(1.0, (s - d0) / max(1, a.steps - d0)))))
        frac = (s - a.warmup) / max(1, a.steps - a.warmup)
        return 1e-5 + 0.5 * (a.lr - 1e-5) * (1 + math.cos(math.pi * min(frac, 1.0)))

    def run_val(tag):
        model.eval(); vacc = {}
        with torch.no_grad():
            for raw in val:
                vb = targets.from_cb(*decode(*(t.to(dev, non_blocking=True) for t in raw)))
                _, vm = losses(model, vb, a)
                for k, v in vm.items():
                    vacc[k] = vacc.get(k, 0.0) + float(v) / a.val_batches
        if ddp:
            t = torch.tensor(list(vacc.values()), device=dev); dist.all_reduce(t)
            vacc = dict(zip(vacc, (t / world).tolist()))
        if rank == 0:
            print(f"{tag} " + " ".join(f"{k}={v:.4g}" for k, v in vacc.items()), flush=True)
            log.write(json.dumps({"kind": tag.lower(), "step": step, **vacc}) + "\n"); log.flush()
        model.train()

    def swap_ema():
        # exchange the live weights and the EMA in place (twice = restored)
        with torch.no_grad():
            for p, e in zip(model.parameters(), ema):
                tmp = p.detach().clone(); p.copy_(e); e.copy_(tmp)

    model.train()
    t0, seen, acc = time.time(), 0, {}
    prof = None                                # --prof-steps
    while step < (a.stop_step or a.steps):     # --stop-step ends the run cleanly at that checkpoint
        if a.prof_steps and rank == 0 and step == 300 and prof is None:
            torch.cuda.synchronize()
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                      torch.profiler.ProfilerActivity.CUDA])
            prof.__enter__(); prof_t0, prof_end = time.time(), step + a.prof_steps
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("mult", 1.0)
        b = next(train) if a.bt4 else targets.from_cb(*next(train))   # Bt4Loader gives the dict
        if a.child_frac:
            b = targets.cat([b, targets.child_rows(b, a.child_frac)])
        if lc0 is not None:
            b = targets.cat([b, next(lc0)])
            data_pos_lc0 += 1
        if tbl is not None:
            b = targets.cat([b, targets.from_cb(*next(tbl))])
            data_pos_tb += 1
        if lc0b is not None:
            b = targets.cat([b, next(lc0b)])
            data_pos_lc0b += 1
        loss, m = losses(fwd, b, a)
        data_pos += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            if rank == 0:
                print(f"step {step}: non-finite grad norm, skipped", flush=True)
            continue
        opt.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach().float() for p in model.parameters()], 1.0 - a.ema)
        step += 1; seen += a.batch
        if prof is not None and step == prof_end:
            torch.cuda.synchronize(); wall = time.time() - prof_t0
            prof.__exit__(None, None, None)
            row = prof_summary(prof, wall, a.prof_steps)
            print(f"PROF {a.prof_steps} steps: wall {wall:.2f} s, device {row['device_s']:.2f} s", flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
            prof = False                       # once
            t0, seen, acc = time.time(), 0, {}  # the profiled window does not count toward pos/s
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        acc["n"] = acc.get("n", 0) + 1
        if a.log_gnorm:                        # the gradient trace of a loss spike
            acc["gnorm"] = acc.get("gnorm", 0.0) + float(gn)
        if step % 100 == 0 and rank == 0:
            dt = time.time() - t0
            rec = {"step": step, "lr": lr_at(step), "pos_s": seen / dt,
                   **{k: v / acc["n"] for k, v in acc.items() if k != "n"}}
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            log.write(json.dumps({"kind": "train", **rec}) + "\n"); log.flush()
            t0, seen, acc = time.time(), 0, {}
        if val is not None and step % a.val_every == 0:
            run_val("VAL")
            if ema is not None:
                swap_ema(); run_val("VAL_EMA"); swap_ema()
        if step % a.ckpt_every == 0 or step == a.steps:
            if rank == 0:
                ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                      "data_pos": data_pos, "data_pos_lc0": data_pos_lc0,
                      "data_pos_tb": data_pos_tb, **({"data_pos_lc0b": data_pos_lc0b} if lc0b is not None else {}), "cfg": cfg.__dict__,
                      "args": vars(a), "new_keys": new_keys}
                if a.stop_step or a.bt4_first:
                    ck["world"] = world
                if ema is not None:
                    ck["ema"] = {n: e.detach().cpu() for (n, _), e in zip(model.named_parameters(), ema)}
                tmp = latest + ".tmp"; torch.save(ck, tmp); os.replace(tmp, latest)
                if base:
                    azcopy(latest, f"{base}/ckpt/{a.run}/latest.pt?{sas}")
                    azcopy(os.path.join(ck_dir, "log.jsonl"), f"{base}/ckpt/{a.run}/log.jsonl?{sas}")
                    if step % (a.ckpt_every * 10) == 0 or step == a.steps:
                        azcopy(latest, f"{base}/ckpt/{a.run}/step{step:07d}.pt?{sas}")
                        if ema is not None:
                            # the EMA as a stand-alone evaluator checkpoint (uci_gm.load format)
                            em = dict(model.state_dict())
                            em.update(ck["ema"])
                            ep = latest + ".ema"
                            torch.save({"model": em, "step": step, "cfg": cfg.__dict__, "args": vars(a)}, ep)
                            azcopy(ep, f"{base}/ckpt/{a.run}/ema{step:07d}.pt?{sas}")
            if ddp:
                dist.barrier()
    train.close()
    for extra in (lc0, tbl, lc0b):
        if extra is not None:
            extra.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

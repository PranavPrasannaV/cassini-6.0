"""Train the MARS world model (gm/world_model.py) on teacher-labelled lines (gm/wm_gen.py).

    python wm_train.py consolidate /mnt/wm/TAG            # shards -> flat memmaps, once
    torchrun --nproc_per_node 4 wm_train.py --name wm768a --lines /mnt/wm/TAG \
        --val-lines /mnt/wm/TAG_val --teacher /mnt/eval/gm768a_s0200000.pt

Each sample is one line: the teacher's square states at the root prime the world model,
which then reads K moves causally. Losses at every position on the line (root included):
  policy   cross-entropy to the teacher's policy over the legal moves
  q        binary cross-entropy of sigmoid(q) against sigmoid(teacher Q), every legal move
  value    cross-entropy to the teacher's value-bin distribution (an exact HL-Gauss target
           at terminal positions: mate 0, draw 0.5)
  cons     1 - cos(projected latent, teacher pooled embedding) at the root and --n-cons
           random later positions per line (the teacher is run on those online)
  drift    the drift head regresses |student value - teacher value| (stop-gradient)
Metrics are reported by distance from the anchor (ply 0, 1-2, 3-6, 7+), the fidelity
numbers MARS cares about: value MAE and sign agreement against the teacher, and top-1 Q and
policy agreement.
"""
import argparse, glob, json, math, os, queue, subprocess, sys, threading, time

os.environ.setdefault("CM_SCAN_BD", "16")
os.environ.setdefault("CM_SCAN_WARPS", "4")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import MambaGM, GMConfig, NUM_MOVES, VALUE_BINS, hl_gauss_target, value_from_bins  # noqa: E402
from loader import decode_board, move_index  # noqa: E402
from world_model import WorldModel, WMConfig  # noqa: E402

NEG = -1e9
F_CHECK, F_TERM, F_MATE = 1, 2, 4
KEYS = ("keys", "moves", "length", "flags", "vbins", "nleg", "lcode", "lq", "lp")
# optional per-move Q mask: BT4-labelled lines (data/t1_lines.py) carry Q only for the moves the search
# visited; a line set without it trains Q on every legal move
OPT_KEYS = ("lqm",)
BUCKETS = ((0, 0), (1, 2), (3, 6), (7, 16), (17, 99))


def consolidate(d):
    """All shards in d -> d/all.KEY.npy (flat, memory-mappable) + all.loff.npy, the start
    of each line's legal-move entries."""
    if os.path.exists(os.path.join(d, "all.done")):
        return
    # p*: wm_gen.py rollout shards, t*: wm_gen_tree.py search-tree shards
    files = sorted(glob.glob(os.path.join(d, "[pt]*_s*.npz")))
    shards = [np.load(f) for f in files]
    out = {}
    for k in KEYS + tuple(k for k in OPT_KEYS if k in shards[0].files):
        assert all(k in s.files for s in shards), f"{k} missing from some shards"
        out[k] = np.lib.format.open_memmap(os.path.join(d, f"all.{k}.npy"), "w+",
                                           shards[0][k].dtype,
                                           (sum(len(s[k]) for s in shards),) + shards[0][k].shape[1:])
        o = 0
        for s in shards:
            n = len(s[k]); out[k][o:o + n] = s[k]; o += n
        out[k].flush()
    per_line = out["nleg"].astype(np.int64).sum(1)
    np.save(os.path.join(d, "all.loff.npy"), np.r_[0, np.cumsum(per_line)])
    open(os.path.join(d, "all.done"), "w").write(f"{len(files)} shards, {len(out['length'])} lines\n")


class LineLoader:
    def __init__(self, d, batch, seed=0, rank=0, world=1, prefetch=4):
        self.a = {k: np.load(os.path.join(d, f"all.{k}.npy"), mmap_mode="r") for k in KEYS
                  + tuple(k for k in OPT_KEYS if os.path.exists(os.path.join(d, f"all.{k}.npy")))}
        self.loff = np.load(os.path.join(d, "all.loff.npy"))
        self.n = len(self.a["length"])
        self.T = self.a["keys"].shape[1]
        self.B, self.rank, self.world, self.seed = batch, rank, world, seed
        self.epoch = 0
        self.q = queue.Queue(maxsize=prefetch)
        self._stop = False
        threading.Thread(target=self._producer, daemon=True).start()

    def _producer(self):
        while not self._stop:
            perm = np.random.default_rng([self.seed, self.epoch]).permutation(self.n)[self.rank::self.world]
            for s in range(0, len(perm) - self.B + 1, self.B):
                if self._stop:
                    return
                self.q.put(self._gather(np.sort(perm[s:s + self.B])))
            self.epoch += 1

    def _gather(self, idx):
        a, T = self.a, self.T
        nleg = np.asarray(a["nleg"][idx]).astype(np.int64)          # (B,T)
        cnt = nleg.reshape(-1)
        row = np.repeat(np.arange(len(cnt)), cnt)                     # position index b*T+t
        per_line = nleg.sum(1)
        starts = np.repeat(self.loff[idx] - np.r_[0, np.cumsum(per_line)[:-1]], per_line)
        flat = starts + np.arange(per_line.sum())
        out = {k: torch.from_numpy(np.ascontiguousarray(a[k][idx])) for k in ("keys", "length", "flags", "vbins")}
        out["nleg"] = torch.from_numpy(nleg)
        out["row"] = torch.from_numpy(row)
        out["lcode"] = torch.from_numpy(a["lcode"][flat].astype(np.int64))
        out["lq"] = torch.from_numpy(a["lq"][flat].astype(np.float32))
        out["lp"] = torch.from_numpy(a["lp"][flat].astype(np.float32))
        if "lqm" in a:
            out["lqm"] = torch.from_numpy(a["lqm"][flat].astype(np.bool_))
        if torch.cuda.is_available():
            out = {k: v.pin_memory() for k, v in out.items()}
        return out

    def __next__(self):
        return self.q.get()

    def close(self):
        self._stop = True


def prepare(raw, device):
    """Loader batch -> model inputs and dense targets on device."""
    r = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
    B, T = r["keys"].shape[:2]
    N = B * T
    pieces, glob_, _ = decode_board(r["keys"].reshape(N, 35))
    t_idx = torch.arange(T, device=device).repeat(B)
    valid = t_idx < r["length"].long().repeat_interleave(T)
    flags = r["flags"].reshape(N).long()
    term = valid & (flags & F_TERM).bool()
    live = valid & ~term
    extra = torch.stack([(flags & F_CHECK).float(), r["nleg"].reshape(N).float() / 64.0], 1)
    black = glob_[:, 14].bool()
    idx = move_index(r["lcode"], black[r["row"]])
    legal = torch.zeros(N, NUM_MOVES, dtype=torch.bool, device=device)
    legal[r["row"], idx] = True
    tq = torch.zeros(N, NUM_MOVES, device=device); tq[r["row"], idx] = r["lq"]
    tp = torch.full((N, NUM_MOVES), NEG, device=device); tp[r["row"], idx] = r["lp"]
    qmask = legal
    if "lqm" in r:
        qmask = torch.zeros_like(legal); qmask[r["row"], idx] = r["lqm"]
    vb = r["vbins"].reshape(N, VALUE_BINS).float()
    vt = vb / vb.sum(-1, keepdim=True).clamp_min(1.0)
    exact = torch.where((flags & F_MATE).bool(), 0.0, 0.5)
    vt = torch.where(term.unsqueeze(1), hl_gauss_target(exact), vt)
    return {"B": B, "T": T, "pieces": pieces, "glob": glob_, "extra": extra, "t": t_idx,
            "valid": valid, "live": live, "legal": legal, "qmask": qmask, "tq": tq, "tp": tp, "vt": vt,
            "keys": r["keys"].reshape(N, 35)}


@torch.no_grad()
def teacher_states(teacher, P, n_cons, gen):
    """Root square states for priming, plus pooled targets at the root and n_cons random
    live later positions per line."""
    B, T = P["B"], P["T"]
    roots = torch.arange(B, device=P["t"].device) * T
    pick = [roots]
    if n_cons > 0 and T > 1:
        live = P["live"].view(B, T)[:, 1:].float() + 1e-6
        pick.append((torch.multinomial(live, n_cons, replacement=True, generator=gen) + 1
                     + roots.unsqueeze(1)).reshape(-1))
    rows = torch.cat(pick)
    _, glob_, ep = decode_board(P["keys"][rows])
    with torch.autocast(P["t"].device.type, dtype=torch.bfloat16, enabled=P["t"].is_cuda):
        _, _, _, h, pooled = teacher(P["pieces"][rows], glob_, ep, return_hidden=True)
    ok = P["live"][rows] | (P["t"][rows] == 0)
    return h[:B], rows, pooled.float(), ok


def losses(model, teacher, P, a, gen, think=0):
    B, T = P["B"], P["T"]
    th, crow, cpool, cok = teacher_states(teacher, P, a.n_cons, gen)
    kw = {"think": think} if think else {}          # think tokens; none = the plain call
    with torch.autocast(P["t"].device.type, dtype=torch.bfloat16, enabled=P["t"].is_cuda):
        pol, q, vl, emb, drift = model(th, P["pieces"].view(B, T, 64), P["glob"].view(B, T, 15),
                                       P["extra"].view(B, T, 2), **kw)
    pol, q, vl, emb, drift = pol.float(), q.float(), vl.float(), emb.float(), drift.float()
    live, valid, legal = P["live"], P["valid"], P["legal"]
    lp = pol[live].masked_fill(~legal[live], NEG).log_softmax(-1)
    tgt = P["tp"][live].softmax(-1)
    l_pol = -(tgt * lp).sum(-1).mean()
    qm = P["qmask"]
    l_q = F.binary_cross_entropy_with_logits(q[qm], torch.sigmoid(P["tq"][qm]))
    l_v = -(P["vt"][valid] * vl[valid].log_softmax(-1)).sum(-1).mean()
    l_cons = (1 - F.cosine_similarity(emb[crow][cok], cpool[cok], dim=-1)).mean()
    v_s = value_from_bins(vl)
    centers = (torch.arange(VALUE_BINS, device=vl.device) + 0.5) / VALUE_BINS
    v_t = (P["vt"] * centers).sum(-1)
    err = (v_s - v_t).abs().detach()
    l_drift = F.smooth_l1_loss(drift[live], err[live], beta=0.05)
    loss = l_pol + a.w_q * l_q + a.w_v * l_v + a.w_cons * l_cons + a.w_drift * l_drift
    m = {"l_pol": l_pol, "l_q": l_q, "l_v": l_v, "l_cons": l_cons, "l_drift": l_drift}
    m.update(line_metrics(pol, q, v_s, v_t, P))
    return loss, m


@torch.no_grad()
def line_metrics(pol, q, v_s, v_t, P):
    """Agreement with the lines' targets by plies from the anchor: value MAE / sign, Q and policy
    top-1 (wm_eval.py also scores the evaluator itself with it)."""
    m = {}
    live, valid, legal, qm = P["live"], P["valid"], P["legal"], P["qmask"]
    err = (v_s - v_t).abs()
    pa = pol.masked_fill(~legal, NEG).argmax(-1)
    qa = q.masked_fill(~legal, NEG).argmax(-1)
    ta = P["tp"].argmax(-1)
    tqa = P["tq"].masked_fill(~qm, NEG).argmax(-1)
    for lo, hi in BUCKETS:
        sel = valid & (P["t"] >= lo) & (P["t"] <= hi)
        sl = live & (P["t"] >= lo) & (P["t"] <= hi)
        tag = f"{lo}" if lo == hi else f"{lo}-{hi}" if hi < 99 else f"{lo}+"
        tag = "7+" if (lo, hi) == (7, 16) and P["T"] <= 17 else tag    # 17-position lines: 7-16 is 7+
        if sel.any():
            m[f"v_mae@{tag}"] = err[sel].mean()
            m[f"v_sign@{tag}"] = ((v_s[sel] > 0.5) == (v_t[sel] > 0.5)).float().mean()
        if sl.any():
            m[f"q_top1@{tag}"] = (qa[sl] == tqa[sl]).float().mean()
            m[f"p_top1@{tag}"] = (pa[sl] == ta[sl]).float().mean()
    return m


def blob_url():
    path = os.path.expanduser("~/.gm_url")
    return open(path).read().strip().split("?", 1) if os.path.exists(path) else (None, None)


def azcopy(src, dst):
    return subprocess.run(["/mnt/bin/azcopy", "copy", src, dst, "--log-level", "ERROR"],
                          capture_output=True, text=True).returncode == 0


def load_teacher(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    t = MambaGM(GMConfig(**{**ck["cfg"], "use_triton_scan": dev.type == "cuda", "grad_checkpoint": False}))
    t.load_state_dict(ck["model"])
    for p in t.parameters():
        p.requires_grad_(False)
    return t.to(dev).eval(), ck["cfg"]["d_model"], f"{ck.get('args', {}).get('run', '?')}@{ck.get('step', -1)}"


def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--name", dest="run", required=True)
    p.add_argument("--lines", required=True, help="line dirs, comma-separated (one dataset each)")
    p.add_argument("--val-lines", default="", help="their validation dirs, comma-separated")
    p.add_argument("--mix", default="", help="sampling weights of the --lines datasets (default equal)")
    p.add_argument("--init", default="", help="start from these world-model weights (a path, or blob:PATH "
                   "in the container) when the run has no checkpoint yet; fresh optimizer")
    p.add_argument("--teacher", required=True)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--d-state", type=int, default=32)
    p.add_argument("--track", type=int, default=8)
    p.add_argument("--expand", type=int, default=2)
    p.add_argument("--no-acc", action="store_true", help="ablation: no board accumulator")
    p.add_argument("--prime-k", type=int, default=64, help="prime tokens: 64 per square, 8 per rank, 2 mean+max, 0 none")
    p.add_argument("--think", type=int, default=0, help="think tokens after each position (world_model.py)")
    p.add_argument("--think-k", default="", help="think counts drawn per step (default 0..--think); val "
                   "reports each, K > 0 under a kK_ prefix")
    p.add_argument("--batch", type=int, default=256, help="global batch, in lines")
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--w-q", type=float, default=1.0)
    p.add_argument("--w-v", type=float, default=1.5)
    p.add_argument("--w-cons", type=float, default=0.5)
    p.add_argument("--w-drift", type=float, default=0.2)
    p.add_argument("--n-cons", type=int, default=2)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--ckpt-root", default="/mnt/ckpt")
    p.add_argument("--seed-mix", type=int, default=0)
    return p.parse_args()


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "consolidate":
        consolidate(sys.argv[2]); print(open(os.path.join(sys.argv[2], "all.done")).read()); return
    a = args_()
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # cpu: local smoke tests
    torch.backends.cuda.matmul.allow_tf32 = True
    teacher, d_t, tname = load_teacher(a.teacher, dev)
    cfg = WMConfig(d_model=a.d_model, n_layer=a.layers, d_state=a.d_state, n_track=a.track,
                   expand=a.expand, d_teacher=d_t, acc=not a.no_acc, use_triton_scan=True,
                   grad_checkpoint=a.grad_ckpt, prime_k=a.prime_k, think=a.think)
    model = WorldModel(cfg).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    emb_like = ("prime_pos", "ply.", "d_old", "d_new", "acc.", "sq.weight", "think_tok")
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and not any(e in n for e in emb_like)]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and not any(e in n for e in emb_like))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=dev.type == "cuda")
    ck_dir = a.ckpt_root + "/" + a.run; os.makedirs(ck_dir, exist_ok=True)
    base, sas = blob_url()
    latest = os.path.join(ck_dir, "latest.pt")
    if rank == 0 and base and not os.path.exists(latest):
        azcopy(f"{base}/ckpt/{a.run}/latest.pt?{sas}", latest)
        if not os.path.exists(os.path.join(ck_dir, "log.jsonl")):
            azcopy(f"{base}/ckpt/{a.run}/log.jsonl?{sas}", os.path.join(ck_dir, "log.jsonl"))
    if ddp:
        dist.barrier()
    step = 0
    if os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        if rank == 0:
            print(f"resumed {a.run} at step {step}", flush=True)
    elif a.init:
        src = a.init
        if src.startswith("blob:"):
            src = os.path.join(ck_dir, "init.pt")
            if rank == 0 and not os.path.exists(src):
                assert base and azcopy(f"{base}/{a.init[5:]}?{sas}", src), f"cannot fetch {a.init}"
            if ddp:
                dist.barrier()
        ck = torch.load(src, map_location="cpu", weights_only=False)
        skip = ("use_triton_scan", "grad_checkpoint", "think")   # think tokens may be added to a model
        # a field added after the checkpoint was saved takes its default, as every loader builds
        # WMConfig(**cfg); keys the checkpoint has that we lack still differ
        dflt = type(cfg)().__dict__
        icfg = {k: v for k, v in {**dflt, **ck["cfg"]}.items() if k not in skip}
        mine = {k: v for k, v in cfg.__dict__.items() if k not in skip}
        assert icfg == mine, f"--init architecture differs: {icfg} vs {mine}"
        miss, unexp = model.load_state_dict(ck["model"], strict=False)
        assert not unexp and set(miss) <= ({"think_tok"} if a.think and not ck["cfg"].get("think") else set()), (miss, unexp)
        if rank == 0:
            print(f"initialised {a.run} from {a.init} (step {ck.get('step')}, teacher {ck.get('teacher')})", flush=True)
    # dynamic=False: with --mix the line length changes between steps, dynamo then makes the length
    # symbolic and inductor fails on it (CantSplit). Static shapes compile one graph per length.
    fwd = model if a.no_compile else torch.compile(model, dynamic=False)
    if ddp:
        fwd = torch.nn.parallel.DistributedDataParallel(fwd, device_ids=[dev.index])
    per_rank = a.batch // world
    dirs = [d for d in a.lines.split(",") if d]
    trains = [LineLoader(d, per_rank, seed=step + 7919 * k, rank=rank, world=world) for k, d in enumerate(dirs)]
    mix = np.array([float(x) for x in a.mix.split(",")] if a.mix else [1.0] * len(dirs))
    assert len(mix) == len(dirs), "--mix needs one weight per --lines dir"
    mix = mix / mix.sum()
    vdirs = [d for d in a.val_lines.split(",") if d]
    vals = [LineLoader(d, per_rank, seed=12345, rank=rank, world=world) for d in vdirs]
    train = trains[0]
    ks = [int(x) for x in a.think_k.split(",")] if a.think_k else list(range(a.think + 1))
    assert max(ks) <= a.think, "--think-k beyond --think"
    gen = torch.Generator(device=dev); gen.manual_seed(1000 * rank + step)
    if rank == 0:
        print(f"WorldModel d={a.d_model} L={a.layers} N={a.d_state}/{a.track} acc={cfg.acc}: "
              f"{nparams/1e6:.1f}M params | teacher {tname} | lines "
              f"{' + '.join(f'{t.n:,} x {t.T} (w {w:.2f})' for t, w in zip(trains, mix))} | "
              f"world {world} | batch {a.batch} | steps {a.steps}", flush=True)
        log = open(os.path.join(ck_dir, "log.jsonl"), "a")

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        frac = (s - a.warmup) / max(1, a.steps - a.warmup)
        return 1e-5 + 0.5 * (a.lr - 1e-5) * (1 + math.cos(math.pi * min(frac, 1.0)))

    model.train()
    t0, seen, acc = time.time(), 0, {}
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        # the dataset of each step: the same on every rank (same shapes under DDP and compile)
        k = int(np.random.default_rng([a.seed_mix, step]).choice(len(trains), p=mix)) if len(trains) > 1 else 0
        P = prepare(next(trains[k]), dev)
        K = int(np.random.default_rng([a.seed_mix, step, 7]).choice(ks)) if a.think else 0
        loss, m = losses(fwd, teacher, P, a, gen, think=K)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            if rank == 0:
                print(f"step {step}: non-finite grad norm, skipped", flush=True)
            continue
        opt.step()
        step += 1; seen += int(P["valid"].sum()) * world
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + float(v); acc["n_" + k] = acc.get("n_" + k, 0) + 1
        if step % 100 == 0 and rank == 0:
            dt = time.time() - t0
            rec = {"step": step, "lr": lr_at(step), "pos_s": seen / dt,
                   **{k: v / acc["n_" + k] for k, v in acc.items() if not k.startswith("n_")}}
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            log.write(json.dumps({"kind": "train", **rec}) + "\n"); log.flush()
            t0, seen, acc = time.time(), 0, {}
        if vals and step % a.val_every == 0:
            model.eval(); vacc, vn = {}, {}
            with torch.no_grad():
                for vi, val in enumerate(vals):
                    pre = "" if vi == 0 else f"v{vi}_"       # the first val set has no prefix
                    for _ in range(a.val_batches):
                        P = prepare(next(val), dev)
                        for K in (sorted(set(ks) | {0}) if a.think else [0]):   # same batches at every K
                            _, vm = losses(model, teacher, P, a, gen, think=K)
                            kp = pre + (f"k{K}_" if K else "")
                            for k, v in vm.items():
                                vacc[kp + k] = vacc.get(kp + k, 0.0) + float(v); vn[kp + k] = vn.get(kp + k, 0) + 1
            vacc = {k: v / vn[k] for k, v in vacc.items()}
            if ddp:
                keys = sorted(vacc)
                t = torch.tensor([vacc[k] for k in keys], device=dev); dist.all_reduce(t)
                vacc = dict(zip(keys, (t / world).tolist()))
            if rank == 0:
                print("VAL " + " ".join(f"{k}={v:.4g}" for k, v in vacc.items()), flush=True)
                log.write(json.dumps({"kind": "val", "step": step, **vacc}) + "\n"); log.flush()
            model.train()
        if step % a.ckpt_every == 0 or step == a.steps:
            if rank == 0:
                ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                      "cfg": cfg.__dict__, "args": vars(a), "teacher": tname}
                tmp = latest + ".tmp"; torch.save(ck, tmp); os.replace(tmp, latest)
                if base:
                    azcopy(latest, f"{base}/ckpt/{a.run}/latest.pt?{sas}")
                    azcopy(os.path.join(ck_dir, "log.jsonl"), f"{base}/ckpt/{a.run}/log.jsonl?{sas}")
                    if step % (a.ckpt_every * 10) == 0 or step == a.steps:   # every 10th, and the final one
                        azcopy(latest, f"{base}/ckpt/{a.run}/step{step:07d}.pt?{sas}")
            if ddp:
                dist.barrier()
    for t in trains + vals:
        t.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

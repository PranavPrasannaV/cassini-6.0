"""V7 numerics (gm/V7_PLAN.md, 2026-10-27): is the TRAINING path of the V7 features the same function as the fp32 reference,
at trained checkpoints on real val positions; and which parameter group moves the network most per optimiser step.

    python test_v7num.py --val /mnt/data_p8/val CK.pt [CK.pt ...]     # CUDA (run_job.sh v7num)
    python test_v7num.py --fake                                         # CPU plumbing smoke test (random tiny models)

Every checkpoint is rebuilt from its own saved cfg / args (the run's model and loss settings). Per checkpoint, on val batches:
 1. OUTPUTS  the fp32 eager torch reference (no Triton, no autocast) vs the training path (bf16 autocast, the fused ray op as
             --ray-train, torch.compile): policy KL(ref || train) over legal moves, max |d logp| of the reference's top move,
             max |d value|.
 2. GRADS    the run's own training loss (train.losses) in the training path vs the same loss in fp32 reference:
             per parameter group (name with the layer index dropped), ||g_train - g_ref|| / ||g_ref||; loss values; the
             global grad norm (training clips it at 1.0).
 3. STEP     sensitivity, fp32 reference: one Adam-sized step lr x sign(grad) on ONE group at a time (lr = the run's LR at
             that step): the policy KL it causes on another val batch. The groups that move the network most per step are
             where a loss spike can start.
 4. STATS    feature internals on real positions: rope step softplus(rope_proj(x)) per layer (mean / p99.9 / max) and
             rope_omega / init; mimo_s, mimo_c, b_bias / c_bias ranges.
A feature checkpoint's numerics PASS if its OUTPUTS / GRADS discrepancies are within 3x the control's at the same step (the
bf16 floor) and its own new groups' gradient error is < 0.05; else the training path is not the specified function (a bug).
"""
import argparse, contextlib, gc, math, re, sys, time
from argparse import Namespace

import torch
import torch.nn.functional as F
import torch._dynamo

import model as M
import train as T
import targets
from loader import decode, fixed_batches

NEW = ("rope_proj.weight", "rope_proj.bias", "rope_omega", "track_theta", "mimo_s", "mimo_c", "b_bias", "c_bias")


def is_new(gname):
    return gname.endswith(NEW) or ".pmamba." in gname or gname.endswith("attn.los_w")    # + V7Y hybrid groups


def group_of(name):
    return re.sub(r"(^|\.)\d+\.", r"\1", name)          # layers.3.mamba.x_proj.weight -> layers.mamba.x_proj.weight


def set_path(model, train_path):
    """training path = fused ray op + Triton scans (as --ray-train on CUDA); reference = the torch scans."""
    M.RAY_TRAIN = train_path
    for m in model.modules():
        c = getattr(m, "config", None)
        if c is not None and hasattr(c, "use_triton_scan"):
            c.use_triton_scan = train_path


@contextlib.contextmanager
def no_autocast():
    """train.losses enters a bf16 autocast; the reference runs the same code in fp32."""
    real = torch.autocast
    torch.autocast = lambda *a, **k: contextlib.nullcontext()
    try:
        yield
    finally:
        torch.autocast = real


def q_index(b, a):
    if getattr(a, "act_scan", 0):
        legal = b["legal"]
        li = legal.float().topk(T.QL, -1).indices
        key = torch.where(legal.gather(1, li), li, li + 8192).sort(1).values
        return torch.where(key < 8192, key, torch.full_like(key, -1))
    return b["qmask"].float().topk(T.QL, -1).indices if a.q_bins else None


MB = 32       # micro-batch: the fp32 eager reference keeps every scan intermediate for backward (batch 256 = 79 GB OOM, 10-27)


def micro(b):
    """the batch dict cut into MB-row pieces (every tensor is batch-first; None stays None); both paths get the same cut"""
    n = b["legal"].shape[0]
    return [{k: (v[i:i + MB] if torch.is_tensor(v) else v) for k, v in b.items()} for i in range(0, n, MB)]


def outputs(f, b, a, bf16):
    ctx = torch.autocast(b["legal"].device.type, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
    lps, vs = [], []
    for m in micro(b):
        with torch.no_grad(), ctx:
            o = f(m["pieces"], m["glob"], m["ep_sq"], q_idx=q_index(m, a), extras=True)
        lps.append(o["pol"].float().masked_fill(~m["legal"], T.NEG).log_softmax(-1))
        vs.append(o["value"].float())
    return torch.cat(lps), torch.cat(vs)


def grads(model, f, b, a, ref):
    """gradient of the mean of the run's loss over the micro-batches (each normalised as train.losses does on its rows)"""
    model.zero_grad(set_to_none=True)
    ms = micro(b)
    tot = 0.0
    for m in ms:
        with (no_autocast() if ref else contextlib.nullcontext()):
            loss, _ = T.losses(f, m, a)
        (loss / len(ms)).backward()
        tot += float(loss.detach()) / len(ms)
    g = {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}
    gn = math.sqrt(sum(float(x.pow(2).sum()) for x in g.values()))
    model.zero_grad(set_to_none=True)
    return tot, g, gn


def kl(lp_ref, lp, legal):
    lr, l = lp_ref.double(), lp.double()
    d = (lr.exp() * (lr - l)).masked_fill(~legal, 0.0).sum(-1).clamp_min(0.0)     # fp64; >= 0 up to rounding
    return float(d.mean()), float(d.max())


def lr_at(a, s):
    if s < a.warmup:
        return a.lr * (s + 1) / a.warmup
    frac = (s - a.warmup) / max(1, a.steps - a.warmup)
    return 1e-5 + 0.5 * (a.lr - 1e-5) * (1 + math.cos(math.pi * min(frac, 1.0)))


def stats(model, b, a):
    out, caps = [], {}
    hooks = [m.rope_proj.register_forward_hook(lambda mod, i, o, n=n: caps.setdefault(n, []).append(o.detach().float().flatten()))
             for n, m in model.named_modules() if hasattr(m, "rope_proj") and isinstance(getattr(m, "rope_proj"), torch.nn.Linear)]
    try:
        outputs(model, b, a, bf16=False)
    finally:
        for h in hooks:
            h.remove()
    for n, z in sorted(caps.items(), key=lambda kv: int(re.search(r"\d+", kv[0]).group()) if re.search(r"\d+", kv[0]) else 0):
        s = F.softplus(torch.cat(z))
        q = torch.quantile(s[torch.randperm(s.numel(), device=s.device)[:200000]], torch.tensor([0.5, 0.999], device=s.device))
        out.append(f"    rope step {n:20s} mean {float(s.mean()):6.3f} p50 {float(q[0]):6.3f} p99.9 {float(q[1]):7.3f} max {float(s.max()):7.3f}")
    for n, p in model.named_parameters():
        if n.endswith("rope_omega"):
            k = torch.arange(p.shape[-1], device=p.device)
            r = (p.detach() / (math.pi / 2 ** k)).flatten()
            out.append(f"    {n:34s} omega/init min {float(r.min()):6.3f} max {float(r.max()):6.3f}")
        elif n.endswith(("mimo_s", "mimo_c", "b_bias", "c_bias")):
            x = p.detach().float()
            out.append(f"    {n:34s} min {float(x.min()):+7.3f} max {float(x.max()):+7.3f} mean {float(x.mean()):+7.3f}")
    return out


def check(path, model, a, step, batches, dev, base=None):
    print(f"\n== {path}  step {step}  " + " ".join(f"{k}={v}" for k, v in sorted(vars(model.cfg).items())
                                                  if k in ("bc_groups", "rope_pairs", "n_track", "bc_bias", "mimo_p", "mimo_mix",
                                                           "attn_layers", "par_layers", "los_bias")),
          flush=True)
    b1, b2 = batches
    model.train()
    # 1 + 2, reference first (eager fp32 torch scans), then the training path (compiled, bf16, fused)
    set_path(model, False)
    lp_r, v_r = outputs(model, b1, a, bf16=False)
    l_r, g_r, gn_r = grads(model, model, b1, a, ref=True)
    set_path(model, dev.type == "cuda")
    torch._dynamo.reset()
    f = torch.compile(model) if dev.type == "cuda" else model
    lp_t, v_t = outputs(f, b1, a, bf16=True)
    l_t, g_t, gn_t = grads(model, f, b1, a, ref=False)
    del f
    torch._dynamo.reset()
    set_path(model, False)
    kmean, kmax = kl(lp_r, lp_t, b1["legal"])
    top = lp_r.argmax(-1, keepdim=True)
    dtop = float((lp_r.gather(1, top) - lp_t.gather(1, top)).abs().max())
    dv = float((v_r - v_t).abs().max())
    res = {"kl": kmean, "dtop": dtop, "dv": dv}
    print(f"  1. OUTPUTS ref vs train path: policy KL mean {kmean:.2e} max {kmax:.2e}, max |d logp(top)| {dtop:.3f}, "
          f"max |d value| {dv:.4f}", flush=True)
    print(f"  2. GRADS loss ref {l_r:.5f} train {l_t:.5f}; grad norm ref {gn_r:.3f} train {gn_t:.3f} (clip 1.0)", flush=True)
    groups = {}
    for n in g_r:
        groups.setdefault(group_of(n), []).append(n)
    rows = []
    for gname, ns in groups.items():
        num = math.sqrt(sum(float((g_t[n] - g_r[n]).pow(2).sum()) for n in ns if n in g_t))
        den = math.sqrt(sum(float(g_r[n].pow(2).sum()) for n in ns))
        rows.append((num / max(den, 1e-30), gname, den))
    rows.sort(reverse=True)
    res["grad"] = {gname: e for e, gname, _ in rows}
    for e, gname, den in rows[:12]:
        flag = "  <- NEW" if is_new(gname) else ""
        print(f"     grad rel err {e:8.2e}  {gname:44s} |g_ref| {den:.3e}{flag}", flush=True)
    for e, gname, den in rows[12:]:
        if is_new(gname):
            print(f"     grad rel err {e:8.2e}  {gname:44s} |g_ref| {den:.3e}  <- NEW", flush=True)
    if base is not None:
        # bf16 keeps ~3 significant digits: gradient errors of 1-3% are its floor, a bug gives O(1); a group fails only
        # past BOTH 3x the control and an absolute floor
        worse = [(gname, round(e, 4), round(base["grad"][gname], 4)) for gname, e in res["grad"].items()
                 if gname in base["grad"] and e > max(3 * base["grad"][gname], 0.05)]
        new_bad = [(gname, round(e, 4)) for gname, e in res["grad"].items() if is_new(gname) and e >= 0.05]
        ok = (res["kl"] <= max(3 * base["kl"], 1e-3) and res["dv"] <= max(3 * base["dv"], 0.02) and not worse and not new_bad)
        worse = worse + new_bad
        print(f"  NUMERICS vs control: {'PASS' if ok else 'FAIL'} (KL {res['kl']:.2e} vs {base['kl']:.2e}, |dv| {res['dv']:.4f} vs "
              f"{base['dv']:.4f}; shared groups > 3x control: {worse[:4] or 'none'})", flush=True)
        res["pass"] = ok
    # 3: one Adam-sized step per group (fp32 reference), KL on the other batch
    lr = lr_at(a, step)
    lp0, _ = outputs(model, b2, a, bf16=False)
    params = dict(model.named_parameters())
    sens = []
    for gname, ns in groups.items():
        saved = {n: params[n].detach().clone() for n in ns}
        try:
            with torch.no_grad():
                for n in ns:
                    params[n].sub_(lr * g_r[n].sign())
            lp1, _ = outputs(model, b2, a, bf16=False)
        finally:                          # an out-of-memory retry must start from the checkpoint's weights
            with torch.no_grad():
                for n in ns:
                    params[n].copy_(saved[n])
        k1, _ = kl(lp0, lp1, b2["legal"])
        sens.append((k1, gname, sum(params[n].numel() for n in ns)))
    sens.sort(reverse=True)
    med = max(sorted(s[0] for s in sens)[len(sens) // 2], 1e-12)
    print(f"  3. STEP lr {lr:.2e}: policy KL from one sign step on one group (median group {med:.2e}):", flush=True)
    for k1, gname, npar in sens[:10]:
        flag = "  <- NEW" if is_new(gname) else ""
        print(f"     {k1:9.2e} ({k1 / max(med, 1e-30):7.1f}x median, {1e3 * k1 / npar:9.2e} per 1k params)  {gname:44s} "
              f"{npar:>9,} params{flag}", flush=True)
    for k1, gname, npar in sens[10:]:
        if is_new(gname):
            print(f"     {k1:9.2e} ({k1 / max(med, 1e-30):7.1f}x median, {1e3 * k1 / npar:9.2e} per 1k params)  {gname:44s} "
                  f"{npar:>9,} params  <- NEW", flush=True)
    for line in stats(model, b1, a):
        print(line, flush=True)
    return res


def fake_setup():
    """CPU smoke test: tiny random models of every feature, random positions."""
    torch.manual_seed(0)
    B = 64

    def batch():
        legal = torch.rand(B, M.NUM_MOVES) < 0.02
        legal[:, 0] = True
        return targets.from_cb(torch.randint(0, 13, (B, 64)), torch.rand(B, 15), torch.full((B,), 64),
                               torch.rand(B, M.NUM_MOVES), legal)
    b, b2 = batch(), batch()
    base = dict(d_model=64, n_layer=2, d_state=16, expand=1, mlp_mult=1.0, scan_mode="xknight")
    arms = [("ctrl", {}), ("rot", dict(rope_pairs=4)), ("bcg", dict(bc_groups=8)), ("trk", dict(n_track=4)),
            ("bcb", dict(bc_bias=True)), ("mimo2", dict(mimo_p=2, mimo_mix=True))]
    return [(n, M.MambaGM(M.GMConfig(**base, **kw)), 2000) for n, kw in arms], (b, b2)


def main():
    global MB
    p = argparse.ArgumentParser()
    p.add_argument("cks", nargs="*")
    p.add_argument("--val", default=None)
    p.add_argument("--fake", action="store_true")
    p.add_argument("--batch", type=int, default=256)
    x = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() and not x.fake else "cpu")
    t0 = time.time()
    if x.fake:
        models, (b1, b2) = fake_setup()
        sys.argv = ["train.py", "--name", "fake", "--data", "x"]     # train.py's defaults = the pilots' loss settings
        a = T.args_()
        a.steps, a.warmup = 60000, 1000
        base, ok = None, True
        for n, m, step in models:
            r = check(n, m, a, step, (b1, b2), dev, base)
            base = base or r
            ok = ok and r.get("pass", True)
        print("\nFAKE ALL RAN" + ("" if ok else " (a numerics FAIL above)"), f"{time.time() - t0:.0f} s")
        return
    raw = fixed_batches(x.val, x.batch, 2)
    batches = [targets.from_cb(*decode(*(t.to(dev, non_blocking=True) for t in r))) for r in raw]
    base, ok = None, True
    for path in x.cks:
        ck = torch.load(path, map_location=dev, weights_only=True)
        cfg = M.GMConfig(**ck["cfg"])
        model = M.MambaGM(cfg).to(dev)
        model.load_state_dict(ck["model"])
        a = Namespace(**ck["args"])
        r = None
        while r is None:
            oom = False
            try:
                r = check(path, model, a, int(ck["step"]), batches, dev, base)
            except torch.OutOfMemoryError:
                oom = True                # handled outside the except: its traceback holds the activations
            if oom:
                model.zero_grad(set_to_none=True)
                torch._dynamo.reset()
                set_path(model, False)
                gc.collect()
                torch.cuda.empty_cache()
                if MB <= 4:
                    raise SystemExit(f"{path}: out of memory at micro-batch {MB}")
                MB //= 2                  # a bigger checkpoint (mimo: P x P scans) gets smaller micro-batches
                print(f"  out of memory: rerunning this checkpoint with micro-batch {MB}", flush=True)
        if base is None:
            base = r              # the first checkpoint is the control (run_job.sh v7num passes it first)
        ok = ok and r.get("pass", True)
        del model, ck
        torch.cuda.empty_cache()
    print(f"\nV7NUM {'ALL PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

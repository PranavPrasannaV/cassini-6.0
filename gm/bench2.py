"""Sweep scan launch settings and model shapes: training pos/s on one A100."""
import os, sys, time, json, subprocess
if len(sys.argv) > 1:   # child: one config
    import torch
    sys.path.insert(0, "/mnt/gmcode/gm")
    from model import MambaGM, GMConfig
    d, L, B, N, ex, comp = json.loads(sys.argv[1])
    m = MambaGM(GMConfig(d_model=d, n_layer=L, d_state=N, expand=ex, use_triton_scan=True)).cuda()
    np_ = sum(p.numel() for p in m.parameters()) / 1e6
    fwd = torch.compile(m) if comp else m
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    p = torch.randint(0, 13, (B, 64), device="cuda"); g = torch.rand(B, 15, device="cuda"); e = torch.full((B,), 64, device="cuda")
    for i in range(15):
        if i == 5: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a, b, c = fwd(p, g, e); loss = a.float().logsumexp(-1).mean() + b.float().mean() + c.float().mean()
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); dt = (time.time() - t) / 10
    print(f"{np_:6.1f}M d={d} L={L} N={N} ex={ex} B={B} comp={comp} BD={os.environ.get('CM_SCAN_BD','32')} W={os.environ.get('CM_SCAN_WARPS','4')}: {B/dt:7,.0f} pos/s", flush=True)
    sys.exit()
cfgs = []
for bd, w in [("32", "4"), ("16", "2"), ("16", "4"), ("64", "4"), ("64", "8"), ("32", "8")]:
    cfgs.append(({"CM_SCAN_BD": bd, "CM_SCAN_WARPS": w}, [768, 16, 256, 32, 2, 0]))
for shape in ([768, 16, 256, 16, 2, 0], [768, 16, 256, 16, 1, 0], [768, 16, 256, 32, 1, 0], [768, 16, 256, 16, 1, 1], [1024, 16, 256, 16, 1, 0]):
    cfgs.append(({}, shape))
for env, shape in cfgs:
    r = subprocess.run([sys.executable, __file__, json.dumps(shape)], env={**os.environ, **env}, capture_output=True, text=True)
    out = [l for l in r.stdout.splitlines() if "pos/s" in l]
    print(out[0] if out else f"FAIL {env} {shape}: {r.stderr[-300:]}", flush=True)

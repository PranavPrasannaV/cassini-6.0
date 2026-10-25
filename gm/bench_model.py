"""Training throughput of MambaGM configs on one GPU (positions/s, fwd+bwd, bf16)."""
import sys, time, torch
sys.path.insert(0, "/mnt/gmcode/gm")
from model import MambaGM, GMConfig
import triton_scan
dev = "cuda"
print("triton verify:", triton_scan.verify() if hasattr(triton_scan, "verify") else "n/a")
for d, L, B, tri in [(768, 16, 256, True), (512, 12, 512, True), (1024, 20, 256, True)]:
    m = MambaGM(GMConfig(d_model=d, n_layer=L, use_triton_scan=tri)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    p = torch.randint(0, 13, (B, 64), device=dev); g = torch.rand(B, 15, device=dev); e = torch.full((B,), 64, device=dev)
    for i in range(13):
        if i == 3: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a, b, c = m(p, g, e); loss = a.float().logsumexp(-1).mean() + b.float().mean() + c.float().mean()
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); dt = (time.time() - t) / 10
    print(f"d={d} L={L} B={B} triton={tri}: {B/dt:,.0f} pos/s, {dt*1000:.0f} ms/step, mem {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
    del m, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

import sys, time, torch
sys.path.insert(0, "/mnt/gmcode/gm")
from model import MambaGM, GMConfig
from torch.profiler import profile, ProfilerActivity
dev = "cuda"; B = 256
m = MambaGM(GMConfig(d_model=768, n_layer=16, use_triton_scan=True)).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
p = torch.randint(0, 13, (B, 64), device=dev); g = torch.rand(B, 15, device=dev); e = torch.full((B,), 64, device=dev)
def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a, b, c = m(p, g, e); loss = a.float().logsumexp(-1).mean() + b.float().mean() + c.float().mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
for _ in range(3): step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(3): step()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=60))

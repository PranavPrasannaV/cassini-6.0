"""V10 D3 (2026-11-12, opt-in, off by default): FP8 (e4m3) GEMMs for the evaluator's trunk at inference.

eval_graph applies fp8_linears(model) when CM_FP8=1, after CM_BF16W's casts and before torch.compile. Each selected
nn.Linear becomes an FP8Linear: the weight is stored as e4m3 with one fp32 scale per output channel (amax / 448), and
every call quantises its input per row (per token, amax / 448) and multiplies with torch._scaled_mm (rowwise scales,
bf16 out; Hopper / Ada). The bias, if any, is added after the GEMM in bf16. Heads, smolgen and every module not named
in CM_FP8_MODS stay as they are. Off the GPU (tests) the same quantised numbers are multiplied in fp32."""
import os

import torch
import torch.nn as nn

E4M3_MAX = 448.0
DEFAULT_MODS = ("qkv", "out_proj", "w12", "w3", "film")


class FP8Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.data.float()
        s = (w.abs().amax(1, keepdim=True) / E4M3_MAX).clamp(min=1e-12)
        self.register_buffer("wq", (w / s).to(torch.float8_e4m3fn))         # (out, in), row-major
        self.register_buffer("sw", s.t().contiguous())                      # (1, out) fp32
        b = lin.bias
        self.register_buffer("b", None if b is None else b.data.to(torch.bfloat16))
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        sx = (x2.abs().amax(1, keepdim=True).float() / E4M3_MAX).clamp(min=1e-12)
        xq = (x2.float() / sx).to(torch.float8_e4m3fn)
        if x2.is_cuda:
            y = torch._scaled_mm(xq, self.wq.t(), scale_a=sx, scale_b=self.sw, out_dtype=torch.bfloat16)
        else:
            y = ((xq.float() * sx) @ (self.wq.float() * self.sw.t()).t()).to(torch.bfloat16)
        if self.b is not None:
            y = y + self.b
        return y.reshape(*shp[:-1], self.out_features)


I8_MAX = 127.0


class Int8Linear(nn.Module):
    """V10 D3 INT8 (2026-11-12): W8A8 symmetric, weight per output channel, input per row (token), int32 accumulate
    with torch._int_mm (Ampere / Ada int8 tensor cores), dequantised to bf16; bias after. Off the GPU the same int8
    numbers are multiplied in fp32."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        w = lin.weight.data.float()
        s = (w.abs().amax(1, keepdim=True) / I8_MAX).clamp(min=1e-12)
        self.register_buffer("wq", (w / s).round().clamp(-127, 127).to(torch.int8))   # (out, in), row-major
        self.register_buffer("sw", s.t().contiguous())                                # (1, out) fp32
        b = lin.bias
        self.register_buffer("b", None if b is None else b.data.to(torch.bfloat16))
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        sx = (x2.abs().amax(1, keepdim=True).float() / I8_MAX).clamp(min=1e-12)
        xq = (x2.float() / sx).round().clamp(-127, 127).to(torch.int8)
        if x2.is_cuda and x2.shape[0] > 16:
            acc = torch._int_mm(xq, self.wq.t())
        else:
            acc = xq.float() @ self.wq.float().t()
        y = (acc.float() * sx * self.sw).to(torch.bfloat16)
        if self.b is not None:
            y = y + self.b
        return y.reshape(*shp[:-1], self.out_features)


def fp8_linears(model, mods=None, kind="fp8"):
    """Swap the selected nn.Linear modules (last name component in mods; CM_FP8_MODS, comma-separated, overrides) for
    FP8Linear, in place. Only modules whose in and out sizes are multiples of 16 (_scaled_mm's rule). -> the count."""
    if mods is None:
        env = os.environ.get("CM_FP8_MODS", "")
        mods = tuple(x for x in env.split(",") if x) or DEFAULT_MODS
    todo = []
    for name, mod in model.named_modules():
        for cn, ch in mod.named_children():
            if isinstance(ch, nn.Linear) and cn in mods and ch.in_features % 16 == 0 and ch.out_features % 16 == 0:
                todo.append((mod, cn, ch))
    for parent, cn, ch in todo:
        setattr(parent, cn, (Int8Linear if kind == "int8" else FP8Linear)(ch).to(ch.weight.device))
    return len(todo)

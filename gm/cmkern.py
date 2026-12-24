"""CM_FUSE=4 (opt-in, 2026-10-28): fused elementwise kernels for a plain attention layer's inference forward, as PTX
launched through the CUDA driver API (ctypes on nvcuda.dll / libcuda.so.1): no compiler, Triton or extension build on
the machine that runs the engine. Each kernel replaces two or three PyTorch passes:

  addrms   xo = x + y; ho = RMSNorm(xo) * w in the autocast dtype      (the attention residual + norm2 + the cast)
  add      xo = x + y                                                   (the MLP residual, vectorised mixed-dtype add)
  film     o = h * (1 + s) + b in the autocast dtype                    (FiLM, s / b one row of the film Linear's output)
  swiglu   o = silu(a) * b                                              (SwiGLU's middle, a / b the halves of w12's output)
  bias     o = g + static in the autocast dtype                         (the attention-logit bias: smolgen's part + the static)

x / xo / h fp32, y / ho / o / s / b / a fp16 or bf16. The roundings follow the PyTorch ops they replace (silu and
1 + s rounded to the autocast dtype first); the norm's sum of squares is a different reduction order (outputs within
rounding of F.rms_norm). load() compiles nothing at run time: it reads cmkern.ptx (built by `python cmkern.py build
OUT.ptx` with NVRTC on a CUDA machine), JIT-loads it into torch's context and checks every kernel against the PyTorch
ops on random rows; any failure (no driver library, an old driver, a PTX JIT error, a mismatch) leaves it disabled and
model.py runs CM_FUSE level 2 instead."""
import ctypes
import os
import sys

import torch

SRC = r'''
typedef unsigned short u16;
__device__ __forceinline__ float h2f(u16 v) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v)); return f; }
__device__ __forceinline__ u16 f2h(float f) { u16 v; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(f)); return v; }
__device__ __forceinline__ float b2f(u16 v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ u16 f2b(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}
__device__ __forceinline__ float silu_f(float a) { return a / (1.0f + expf(-a)); }

#define VPT 4   /* float4 groups per thread in addrms: d_model <= 4 * 4 * blockDim */

#define KERNELS(SFX, LD, ST)                                                                                         \
extern "C" __global__ void addrms_##SFX(const float* __restrict__ x, const u16* __restrict__ y,                       \
        const float* __restrict__ w, float* __restrict__ xo, u16* __restrict__ ho, int D, float eps) {                \
    const long long row = blockIdx.x; const int D4 = D >> 2;                                                               \
    const float4* x4 = (const float4*)(x + row * D); const uint2* y4 = (const uint2*)(y + row * D);                   \
    float4* xo4 = (float4*)(xo + row * D); uint2* ho4 = (uint2*)(ho + row * D); const float4* w4 = (const float4*)w;  \
    float4 v[VPT]; float ss = 0.f;                                                                                    \
    _Pragma("unroll") for (int k = 0; k < VPT; k++) {                                                                 \
        int i = threadIdx.x + k * blockDim.x;                                                                         \
        if (i < D4) {                                                                                                 \
            float4 a = x4[i]; uint2 b = y4[i];                                                                        \
            a.x += LD((u16)(b.x & 0xffff)); a.y += LD((u16)(b.x >> 16));                                              \
            a.z += LD((u16)(b.y & 0xffff)); a.w += LD((u16)(b.y >> 16));                                              \
            xo4[i] = a; v[k] = a;                                                                                     \
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;                                                      \
        }                                                                                                             \
    }                                                                                                                 \
    __shared__ float red[32];                                                                                         \
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);                                      \
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;                                                          \
    __syncthreads();                                                                                                  \
    if (threadIdx.x < 32) {                                                                                           \
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;                                           \
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);                                    \
        if (threadIdx.x == 0) red[0] = t;                                                                             \
    }                                                                                                                 \
    __syncthreads();                                                                                                  \
    const float r = rsqrtf(red[0] / (float)D + eps);                                                                  \
    _Pragma("unroll") for (int k = 0; k < VPT; k++) {                                                                 \
        int i = threadIdx.x + k * blockDim.x;                                                                         \
        if (i < D4) {                                                                                                 \
            float4 a = v[k]; float4 g = w4[i]; uint2 o;                                                               \
            o.x = (unsigned)ST(a.x * r * g.x) | ((unsigned)ST(a.y * r * g.y) << 16);                                  \
            o.y = (unsigned)ST(a.z * r * g.z) | ((unsigned)ST(a.w * r * g.w) << 16);                                  \
            ho4[i] = o;                                                                                               \
        }                                                                                                             \
    }                                                                                                                 \
}                                                                                                                     \
extern "C" __global__ void add_##SFX(const float* __restrict__ x, const u16* __restrict__ y, float* __restrict__ xo,   \
        long long n4) {                                                                                                    \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {           \
        float4 a = ((const float4*)x)[i]; uint2 b = ((const uint2*)y)[i];                                             \
        a.x += LD((u16)(b.x & 0xffff)); a.y += LD((u16)(b.x >> 16));                                                  \
        a.z += LD((u16)(b.y & 0xffff)); a.w += LD((u16)(b.y >> 16));                                                  \
        ((float4*)xo)[i] = a;                                                                                         \
    }                                                                                                                 \
}                                                                                                                     \
extern "C" __global__ void film_##SFX(const float* __restrict__ h, const u16* __restrict__ f, u16* __restrict__ o,     \
        int L, int D, long long n4) {                                                                                      \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {           \
        long long e = i << 2; long long bb = e / ((long long)L * D); int d = (int)(e % D);                                           \
        const u16* s = f + bb * 2 * D + d; const u16* c = s + D;                                                      \
        float4 a = ((const float4*)h)[i]; uint2 q;                                                                    \
        q.x = (unsigned)ST(a.x * LD(ST(1.0f + LD(s[0]))) + LD(c[0]))                                                  \
            | ((unsigned)ST(a.y * LD(ST(1.0f + LD(s[1]))) + LD(c[1])) << 16);                                         \
        q.y = (unsigned)ST(a.z * LD(ST(1.0f + LD(s[2]))) + LD(c[2]))                                                  \
            | ((unsigned)ST(a.w * LD(ST(1.0f + LD(s[3]))) + LD(c[3])) << 16);                                         \
        ((uint2*)o)[i] = q;                                                                                           \
    }                                                                                                                 \
}                                                                                                                     \
extern "C" __global__ void swiglu_##SFX(const u16* __restrict__ in, u16* __restrict__ o, int F, long long n4) {            \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {           \
        long long e = i << 2; long long n = e / F; int j = (int)(e % F);                                                        \
        uint2 a = *(const uint2*)(in + n * 2 * F + j); uint2 b = *(const uint2*)(in + n * 2 * F + F + j); uint2 q;    \
        q.x = (unsigned)ST(LD(ST(silu_f(LD((u16)(a.x & 0xffff))))) * LD((u16)(b.x & 0xffff)))                         \
            | ((unsigned)ST(LD(ST(silu_f(LD((u16)(a.x >> 16))))) * LD((u16)(b.x >> 16))) << 16);                      \
        q.y = (unsigned)ST(LD(ST(silu_f(LD((u16)(a.y & 0xffff))))) * LD((u16)(b.y & 0xffff)))                         \
            | ((unsigned)ST(LD(ST(silu_f(LD((u16)(a.y >> 16))))) * LD((u16)(b.y >> 16))) << 16);                      \
        ((uint2*)o)[i] = q;                                                                                                       \
    }                                                                                                                 \
}                                                                                                                     \
extern "C" __global__ void bias_##SFX(const u16* __restrict__ g, const float* __restrict__ st, u16* __restrict__ o, long long per, long long n4) { \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) { \
        uint2 a = ((const uint2*)g)[i]; float4 s = *(const float4*)(st + ((i << 2) % per)); uint2 q; \
        q.x = (unsigned)ST(LD((u16)(a.x & 0xffff)) + s.x) | ((unsigned)ST(LD((u16)(a.x >> 16)) + s.y) << 16); \
        q.y = (unsigned)ST(LD((u16)(a.y & 0xffff)) + s.z) | ((unsigned)ST(LD((u16)(a.y >> 16)) + s.w) << 16); \
        ((uint2*)o)[i] = q; \
    } \
}

KERNELS(h, h2f, f2h)
KERNELS(b, b2f, f2b)
'''

NAMES = [f"{k}_{s}" for s in ("h", "b") for k in ("addrms", "add", "film", "swiglu", "bias")]
THREADS = 256
PTX_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmkern.ptx")


def _nvrtc():
    """libnvrtc from the CUDA toolkit or the nvidia-* wheels next to torch (build machine only)."""
    import glob
    import site
    pats = ["libnvrtc.so*", "nvrtc64_*.dll"]
    dirs = [os.path.join(p, "nvidia") for p in site.getsitepackages() + [site.getusersitepackages()]]
    dirs += [os.path.join(os.path.dirname(torch.__file__), "lib"), "/usr/local/cuda/lib64"]
    for d in dirs:
        for p in pats:
            for f in sorted(glob.glob(os.path.join(d, "**", p), recursive=True)):
                if "builtins" in os.path.basename(f) or "alt" in os.path.basename(f):
                    continue
                try:
                    return ctypes.CDLL(f), f
                except OSError:
                    continue
    raise RuntimeError("no libnvrtc found")


def build_ptx(arch="compute_75"):
    """The PTX of SRC (NVRTC, -arch ARCH)."""
    lib, path = _nvrtc()
    prog = ctypes.c_void_p()

    def chk(r, what):
        if r != 0:
            raise RuntimeError(f"nvrtc {what} failed ({r})")
    chk(lib.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"cmkern.cu", 0, None, None), "create")
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++17"]
    r = lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, log)
    if r != 0:
        raise RuntimeError(f"nvrtc compile failed ({r}):\n{log.value.decode(errors='replace')}")
    lib.nvrtcGetPTXSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    chk(lib.nvrtcGetPTX(prog, buf), "getptx")
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.value.decode(), path


class _Driver:
    def __init__(self, device, ptx):
        if sys.platform == "win32":
            self.cu = ctypes.WinDLL("nvcuda.dll")
        else:
            self.cu = ctypes.CDLL("libcuda.so.1")
        cu = self.cu
        cu.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [ctypes.c_uint, ctypes.c_void_p,
                                                                                 ctypes.c_void_p, ctypes.c_void_p]
        self._ck(cu.cuInit(0), "cuInit")
        torch.zeros(1, device=device)                       # torch's primary context, current on this thread
        dev = ctypes.c_int()
        self._ck(cu.cuDeviceGet(ctypes.byref(dev), device.index or 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self._ck(cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), dev), "cuDevicePrimaryCtxRetain")
        cur = ctypes.c_void_p()
        self._ck(cu.cuCtxGetCurrent(ctypes.byref(cur)), "cuCtxGetCurrent")
        if not cur.value:
            self._ck(cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        self.mod = ctypes.c_void_p()
        self._ck(cu.cuModuleLoadData(ctypes.byref(self.mod), ctypes.c_char_p(ptx.encode())), "cuModuleLoadData")
        self.fn = {}
        for n in NAMES:
            f = ctypes.c_void_p()
            self._ck(cu.cuModuleGetFunction(ctypes.byref(f), self.mod, n.encode()), f"cuModuleGetFunction {n}")
            self.fn[n] = f
        self.device = device
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count

    def _ck(self, r, what):
        if r != 0:
            s = ctypes.c_char_p()
            try:
                self.cu.cuGetErrorString(r, ctypes.byref(s))
            except Exception:
                pass
            raise RuntimeError(f"{what}: CUDA error {r} {(s.value or b'').decode(errors='replace')}")

    def launch(self, name, grid, args):
        """args: (ctypes value, ...) in the kernel's order; launched on torch's current stream (captured into a CUDA
        graph when one is being recorded)."""
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        pp = ctypes.cast(params, ctypes.c_void_p)
        r = self.cu.cuLaunchKernel(self.fn[name], grid, 1, 1, THREADS, 1, 1, 0, stream, pp, None)
        if r == 201:                                        # CUDA_ERROR_INVALID_CONTEXT: a thread with none current
            self._ck(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
            r = self.cu.cuLaunchKernel(self.fn[name], grid, 1, 1, THREADS, 1, 1, 0, stream, pp, None)
        self._ck(r, f"cuLaunchKernel {name}")


_D = {}            # device -> _Driver, or None when disabled there
STATUS = {}        # device -> "ok" or why it is off


def _sfx(dt):
    return {torch.float16: "h", torch.bfloat16: "b"}.get(dt)


def _p(t):
    return ctypes.c_void_p(t.data_ptr())


def _grid(drv, n4):
    return max(1, min((n4 + THREADS - 1) // THREADS, drv.sms * 8))


def _ok16(*ts):
    return all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in ts)


def addrms(x, y, w, eps):
    """(x + y, RMSNorm(x + y) * w in y's dtype); x fp32 (..., D), y fp16 / bf16, w fp32 (D,). None if not handled."""
    drv = _D.get(x.device)
    D = x.shape[-1]
    if (drv is None or _sfx(y.dtype) is None or x.dtype != torch.float32 or y.shape != x.shape or D % 4
            or D > 4 * 4 * THREADS):
        return None
    w = w.float().contiguous()
    xo = torch.empty_like(x)
    ho = torch.empty(x.shape, dtype=y.dtype, device=x.device)
    if not _ok16(x, y, w, xo, ho):
        return None
    drv.launch("addrms_" + _sfx(y.dtype), x.numel() // D,
               (_p(x), _p(y), _p(w), _p(xo), _p(ho), ctypes.c_int(D), ctypes.c_float(eps)))
    return xo, ho


def add(x, y):
    """x + y; x fp32, y fp16 / bf16 of x's shape. None if not handled."""
    drv = _D.get(x.device)
    if drv is None or _sfx(y.dtype) is None or x.dtype != torch.float32 or y.shape != x.shape or x.numel() % 4:
        return None
    xo = torch.empty_like(x)
    if not _ok16(x, y, xo):
        return None
    n4 = x.numel() // 4
    drv.launch("add_" + _sfx(y.dtype), _grid(drv, n4), (_p(x), _p(y), _p(xo), ctypes.c_longlong(n4)))
    return xo


def film(h, f):
    """h * (1 + s) + b in f's dtype; h fp32 (B, L, D), f (B, 1, 2D) = [s | b] (the film Linear's output). None if
    not handled."""
    drv = _D.get(h.device)
    if drv is None or _sfx(f.dtype) is None or h.dtype != torch.float32 or h.dim() != 3:
        return None
    B, L, D = h.shape
    if f.shape != (B, 1, 2 * D) or D % 4:
        return None
    o = torch.empty(h.shape, dtype=f.dtype, device=h.device)
    if not _ok16(h, f, o):
        return None
    n4 = h.numel() // 4
    drv.launch("film_" + _sfx(f.dtype), _grid(drv, n4),
               (_p(h), _p(f), _p(o), ctypes.c_int(L), ctypes.c_int(D), ctypes.c_longlong(n4)))
    return o


def swiglu(ab):
    """silu(a) * b for ab = [a | b] (..., 2F) in fp16 / bf16 (w12's output). None if not handled."""
    drv = _D.get(ab.device)
    F2 = ab.shape[-1]
    if drv is None or _sfx(ab.dtype) is None or F2 % 8:
        return None
    o = torch.empty(ab.shape[:-1] + (F2 // 2,), dtype=ab.dtype, device=ab.device)
    if not _ok16(ab, o):
        return None
    n4 = o.numel() // 4
    drv.launch("swiglu_" + _sfx(ab.dtype), _grid(drv, n4),
               (_p(ab), _p(o), ctypes.c_int(F2 // 2), ctypes.c_longlong(n4)))
    return o


def bias(g, st):
    """g + st in g's dtype; g fp16 / bf16 (B, *st.shape), st fp32 (the static bias, broadcast over B). None if not
    handled."""
    drv = _D.get(g.device)
    if (drv is None or _sfx(g.dtype) is None or st.dtype != torch.float32 or g.shape[1:] != st.shape
            or st.numel() % 4):
        return None
    o = torch.empty_like(g)
    if not _ok16(g, st, o):
        return None
    n4 = g.numel() // 4
    drv.launch("bias_" + _sfx(g.dtype), _grid(drv, n4),
               (_p(g), _p(st), _p(o), ctypes.c_longlong(st.numel()), ctypes.c_longlong(n4)))
    return o


def _close(a, b, ulps):
    """|a - b| within ulps units of b's dtype's last place (relative to |b|, plus a tiny absolute floor)."""
    eps = torch.finfo(b.dtype).eps
    a, b = a.float(), b.float()
    return bool(((a - b).abs() <= ulps * eps * b.abs() + 1e-6).all())


def selfcheck(device, D=1024, F=2048, L=64, B=3, seed=0):
    """Each kernel against the PyTorch ops it replaces on random data, both dtypes; raises on a mismatch."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g).to(device)
    for dt in (torch.float16, torch.bfloat16):
        x, y, w = rn(B, L, D) * 3, rn(B, L, D).to(dt), rn(D).abs() + 0.5
        xo, ho = addrms(x, y, w, 1e-5)
        xr = x + y
        hr = F_rms(xr, w, 1e-5).to(dt)
        assert torch.equal(xo, xr), f"addrms sum {dt}"
        assert _close(ho, hr, 2), f"addrms norm {dt}: {(ho.float() - hr.float()).abs().max().item()}"
        assert torch.equal(add(x, y), xr), f"add {dt}"
        h, f = rn(B, L, D), (rn(B, 1, 2 * D) * 0.5).to(dt)
        s, b = f.chunk(2, dim=-1)
        fr = torch.addcmul(b, h, 1 + s, out=torch.empty(h.shape, dtype=dt, device=device))
        assert _close(film(h, f), fr, 1), f"film {dt}: {(film(h, f).float() - fr.float()).abs().max().item()}"
        ab = (rn(B, L, 2 * F) * 2).to(dt)
        a, c = ab.chunk(2, dim=-1)
        sr = torch.nn.functional.silu(a) * c
        so = swiglu(ab)
        assert _close(so, sr, 1), f"swiglu {dt}: {(so.float() - sr.float()).abs().max().item()}"
        gb, st = (rn(B, 8, 64, 64) * 2).to(dt), rn(8, 64, 64)
        assert torch.equal(bias(gb, st), torch.add(gb, st, out=torch.empty(gb.shape, dtype=dt, device=device))), \
            f"bias {dt}"
    torch.cuda.synchronize(device)


def F_rms(x, w, eps):
    return torch.nn.functional.rms_norm(x.float(), (x.shape[-1],), w.float(), eps)


def load(device, ptx_path=None, ptx=None):
    """Enable the kernels on device (once); True when they loaded and passed selfcheck. Never raises."""
    device = torch.device(device)
    if device.type != "cuda":
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device in _D:
        return _D[device] is not None
    _D[device] = None
    try:
        if ptx is None:
            p = ptx_path or os.environ.get("CM_KERN_PTX") or PTX_FILE
            if os.path.exists(p):
                ptx = open(p, encoding="utf-8").read()
            elif os.environ.get("CM_KERN_BUILD") == "1":   # dev machines: NVRTC at load
                ptx = build_ptx()[0]
            else:
                raise RuntimeError(f"no PTX at {p}")
        drv = _Driver(device, ptx)
        _D[device] = drv
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            selfcheck(device)
        STATUS[device] = "ok"
        return True
    except Exception as e:                                  # noqa: BLE001 (any failure: level 2 instead)
        _D[device] = None
        STATUS[device] = f"{type(e).__name__}: {e}"
        print(f"cmkern: fused kernels off on {device} ({STATUS[device]}); CM_FUSE level 2 instead", file=sys.stderr)
        return False


def ready(device):
    """The kernels are loaded and checked on device (load() first; False until then)."""
    return _D.get(device) is not None


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument("out", nargs="?", default=PTX_FILE)
    ap.add_argument("--arch", default="compute_75")
    a = ap.parse_args()
    if a.cmd == "build":
        ptx, lib = build_ptx(a.arch)
        with open(a.out + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(ptx)
        os.replace(a.out + ".tmp", a.out)
        head = [ln for ln in ptx.splitlines() if ln.startswith((".version", ".target"))]
        print(f"built {a.out} ({len(ptx)} chars, {head}) with {lib}")
    else:
        ok = load("cuda", a.out)
        print("check", "OK" if ok else "FAILED", STATUS)
        sys.exit(0 if ok else 1)

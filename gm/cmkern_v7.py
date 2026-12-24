"""Opt-in precompiled PTX fused elementwise kernels for PrunedFastV7 (v7/v8 all-attention los_bias no_film).

Zero Triton, zero C++ compiler, zero extension build on Windows RTX 4080!
Launches precompiled PTX (cmkern_v7.ptx) via CUDA driver API (nvcuda.dll / libcuda.so.1) inside CUDA graphs.

Kernels (all u16 = fp16 'h' or bf16 'b', FP32 internal reduction):
  1. rms_u16              : ho = RMSNorm(x) * w
  2. addrms_u16           : xo = x + y; ho = RMSNorm(xo) * w  (30 fused passes/forward!)
  3. qkv_qknorm_silu_u16  : qkv (B,L,3,H,32) -> Q,K,V (B,H,L,32) + RMSNorm(Q,K) + SiLU(Q,K,V) (150+ ops -> 15 kernels!)
  4. bias3_u16            : out = b_smol + b_los + static (1 HBM pass instead of 3 over 16.8 MB!)
  5. swiglu_u16           : out = silu(a) * b for w12 output [a | b]
  6. silu_ln_u16          : out = LayerNorm(silu(x)) * w + b (fuses smolgen n1/n2 + silu!)

Build PTX once on any CUDA machine:
  python cmkern_v7.py build cmkern_v7.ptx [compute_75]
"""
import ctypes
import glob
import os
import site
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

#define VPT 4

#define KERNELS_V7(SFX, LD, ST)                                                                                         \
extern "C" __global__ void rms_u16_##SFX(const u16* __restrict__ x, const u16* __restrict__ w,                          \
        u16* __restrict__ ho, int D, float eps) {                                                                       \
    const long long row = blockIdx.x; const int D4 = D >> 2;                                                            \
    const uint2* x4 = (const uint2*)(x + row * D); const uint2* w4 = (const uint2*)w;                                   \
    uint2* ho4 = (uint2*)(ho + row * D);                                                                                \
    float4 v[VPT]; float ss = 0.f;                                                                                      \
    _Pragma("unroll") for (int k = 0; k < VPT; k++) {                                                                   \
        int i = threadIdx.x + k * blockDim.x;                                                                           \
        if (i < D4) {                                                                                                   \
            uint2 a = x4[i];                                                                                            \
            float4 f;                                                                                                   \
            f.x = LD((u16)(a.x & 0xffff)); f.y = LD((u16)(a.x >> 16));                                                  \
            f.z = LD((u16)(a.y & 0xffff)); f.w = LD((u16)(a.y >> 16));                                                  \
            v[k] = f; ss += f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;                                              \
        }                                                                                                               \
    }                                                                                                                   \
    __shared__ float red[32];                                                                                           \
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);                                         \
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;                                                            \
    __syncthreads();                                                                                                    \
    if (threadIdx.x < 32) {                                                                                             \
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;                                             \
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);                                       \
        if (threadIdx.x == 0) red[0] = t;                                                                               \
    }                                                                                                                   \
    __syncthreads();                                                                                                    \
    const float r = rsqrtf(red[0] / (float)D + eps);                                                                    \
    _Pragma("unroll") for (int k = 0; k < VPT; k++) {                                                                   \
        int i = threadIdx.x + k * blockDim.x;                                                                           \
        if (i < D4) {                                                                                                   \
            float4 f = v[k]; uint2 g = w4[i]; uint2 o;                                                                  \
            o.x = (unsigned)ST(f.x * r * LD((u16)(g.x & 0xffff))) | ((unsigned)ST(f.y * r * LD((u16)(g.x >> 16))) << 16); \
            o.y = (unsigned)ST(f.z * r * LD((u16)(g.y & 0xffff))) | ((unsigned)ST(f.w * r * LD((u16)(g.y >> 16))) << 16); \
            ho4[i] = o;                                                                                                 \
        }                                                                                                               \
    }                                                                                                                   \
}                                                                                                                       \
extern "C" __global__ void addrms_u16_##SFX(const u16* __restrict__ x, const u16* __restrict__ y,                       \
        const u16* __restrict__ w, u16* __restrict__ xo, u16* __restrict__ ho, int D, float eps) {                      \
    const long long row = blockIdx.x; const int D4 = D >> 2;                                                            \
    const uint2* x4 = (const uint2*)(x + row * D); const uint2* y4 = (const uint2*)(y + row * D);                       \
    const uint2* w4 = (const uint2*)w; uint2* xo4 = (uint2*)(xo + row * D); uint2* ho4 = (uint2*)(ho + row * D);        \
    float4 v[VPT]; float ss = 0.f;                                                                                      \
    _Pragma("unroll") for (int k = 0; k < VPT; k++) {                                                                   \
        int i = threadIdx.x + k * blockDim.x;                                                                           \
        if (i < D4) {                                                                                                   \
            uint2 a = x4[i]; uint2 b = y4[i];                                                                           \
            float4 f;                                                                                                   \
            u16 s0 = ST(LD((u16)(a.x & 0xffff)) + LD((u16)(b.x & 0xffff)));                                             \
            u16 s1 = ST(LD((u16)(a.x >> 16))    + LD((u16)(b.x >> 16)));                                                \
            u16 s2 = ST(LD((u16)(a.y & 0xffff)) + LD((u16)(b.y & 0xffff)));                                             \
            u16 s3 = ST(LD((u16)(a.y >> 16))    + LD((u16)(b.y >> 16)));                                                \
            uint2 so; so.x = (unsigned)s0 | ((unsigned)s1 << 16); so.y = (unsigned)s2 | ((unsigned)s3 << 16);           \
            xo4[i] = so;                                                                                                \
            f.x = LD(s0); f.y = LD(s1); f.z = LD(s2); f.w = LD(s3);                                                     \
            v[k] = f; ss += f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w;                                              \
        }                                                                                                               \
    }                                                                                                                   \
    __shared__ float red[32];                                                                                           \
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);                                         \
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;                                                            \
    __syncthreads();                                                                                                    \
    if (threadIdx.x < 32) {                                                                                             \
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;                                             \
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);                                       \
        if (threadIdx.x == 0) red[0] = t;                                                                               \
    }                                                                                                                   \
    __syncthreads();                                                                                                    \
    const float r = rsqrtf(red[0] / (float)D + eps);                                                                    \
    _Pragma("unroll") for (int k = 0; k < VPT; k++) {                                                                   \
        int i = threadIdx.x + k * blockDim.x;                                                                           \
        if (i < D4) {                                                                                                   \
            float4 f = v[k]; uint2 g = w4[i]; uint2 o;                                                                  \
            o.x = (unsigned)ST(f.x * r * LD((u16)(g.x & 0xffff))) | ((unsigned)ST(f.y * r * LD((u16)(g.x >> 16))) << 16); \
            o.y = (unsigned)ST(f.z * r * LD((u16)(g.y & 0xffff))) | ((unsigned)ST(f.w * r * LD((u16)(g.y >> 16))) << 16); \
            ho4[i] = o;                                                                                                 \
        }                                                                                                               \
    }                                                                                                                   \
}                                                                                                                       \
extern "C" __global__ void qkv_qknorm_silu_u16_##SFX(const u16* __restrict__ qkv,                                       \
        const u16* __restrict__ wq, const u16* __restrict__ wk,                                                         \
        u16* __restrict__ qo, u16* __restrict__ ko, u16* __restrict__ vo,                                               \
        int B, int L, int H, float eps) {                                                                               \
    /* Each warp (32 lanes = exact DH=32) handles one (b, l, h) triple */                                               \
    const int warp_in_blk = threadIdx.x >> 5;                                                                           \
    const int lane = threadIdx.x & 31;                                                                                  \
    const int warps_per_blk = blockDim.x >> 5;                                                                          \
    const long long idx = (long long)blockIdx.x * warps_per_blk + warp_in_blk;                                          \
    const long long tot = (long long)B * L * H;                                                                         \
    if (idx >= tot) return;                                                                                             \
    const int h = (int)(idx % H);                                                                                       \
    const long long bl = idx / H;                                                                                       \
    const int l = (int)(bl % L);                                                                                        \
    const int b = (int)(bl / L);                                                                                        \
    const int D = H * 32;                                                                                               \
    const long long in_base = ((long long)b * L + l) * (3 * D) + h * 32 + lane;                                         \
    const long long out_off = (((long long)b * H + h) * L + l) * 32 + lane;                                             \
    float qv = LD(qkv[in_base]);                                                                                        \
    float kv = LD(qkv[in_base + D]);                                                                                    \
    float vv = LD(qkv[in_base + 2 * D]);                                                                                \
    float sq = qv * qv, sk = kv * kv;                                                                                   \
    for (int o = 16; o > 0; o >>= 1) {                                                                                  \
        sq += __shfl_xor_sync(0xffffffffu, sq, o);                                                                      \
        sk += __shfl_xor_sync(0xffffffffu, sk, o);                                                                      \
    }                                                                                                                   \
    float qn = LD(ST(qv * rsqrtf(sq * 0.03125f + eps) * LD(wq[lane])));                                                 \
    float kn = LD(ST(kv * rsqrtf(sk * 0.03125f + eps) * LD(wk[lane])));                                                 \
    qo[out_off] = ST(silu_f(qn));                                                                                       \
    ko[out_off] = ST(silu_f(kn));                                                                                       \
    vo[out_off] = ST(silu_f(vv));                                                                                       \
}                                                                                                                       \
extern "C" __global__ void bias3_u16_##SFX(const u16* __restrict__ a, const u16* __restrict__ b,                        \
        const u16* __restrict__ st, u16* __restrict__ o, long long per, long long n4) {                                 \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) { \
        uint2 va = ((const uint2*)a)[i]; uint2 vb = ((const uint2*)b)[i];                                               \
        long long e = (i << 2) % per;                                                                                   \
        uint2 vs = *(const uint2*)(st + e);                                                                             \
        uint2 q;                                                                                                        \
        q.x = (unsigned)ST(LD((u16)(va.x & 0xffff)) + LD((u16)(vb.x & 0xffff)) + LD((u16)(vs.x & 0xffff)))              \
            | ((unsigned)ST(LD((u16)(va.x >> 16))    + LD((u16)(vb.x >> 16))    + LD((u16)(vs.x >> 16))) << 16);        \
        q.y = (unsigned)ST(LD((u16)(va.y & 0xffff)) + LD((u16)(vb.y & 0xffff)) + LD((u16)(vs.y & 0xffff)))              \
            | ((unsigned)ST(LD((u16)(va.y >> 16))    + LD((u16)(vb.y >> 16))    + LD((u16)(vs.y >> 16))) << 16);        \
        ((uint2*)o)[i] = q;                                                                                             \
    }                                                                                                                   \
}                                                                                                                       \
extern "C" __global__ void swiglu_u16_##SFX(const u16* __restrict__ in, u16* __restrict__ o, int F, long long n4) {     \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) { \
        long long e = i << 2; long long n = e / F; int j = (int)(e % F);                                                \
        uint2 a = *(const uint2*)(in + n * 2 * F + j); uint2 b = *(const uint2*)(in + n * 2 * F + F + j); uint2 q;      \
        q.x = (unsigned)ST(LD(ST(silu_f(LD((u16)(a.x & 0xffff))))) * LD((u16)(b.x & 0xffff)))                           \
            | ((unsigned)ST(LD(ST(silu_f(LD((u16)(a.x >> 16))))) * LD((u16)(b.x >> 16))) << 16);                        \
        q.y = (unsigned)ST(LD(ST(silu_f(LD((u16)(a.y & 0xffff))))) * LD((u16)(b.y & 0xffff)))                           \
            | ((unsigned)ST(LD(ST(silu_f(LD((u16)(a.y >> 16))))) * LD((u16)(b.y >> 16))) << 16);                        \
        ((uint2*)o)[i] = q;                                                                                             \
    }                                                                                                                   \
}                                                                                                                       \
extern "C" __global__ void silu_ln_u16_##SFX(const u16* __restrict__ x, const u16* __restrict__ w,                      \
        const u16* __restrict__ b, u16* __restrict__ o, int D, float eps) {                                             \
    const long long row = blockIdx.x; const int D4 = D >> 2;                                                            \
    const uint2* x4 = (const uint2*)(x + row * D); const uint2* w4 = (const uint2*)w; const uint2* b4 = (const uint2*)b;\
    uint2* o4 = (uint2*)(o + row * D);                                                                                  \
    float sum = 0.f, sq = 0.f;                                                                                          \
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {                                                                \
        uint2 a = x4[i];                                                                                                \
        float f0 = LD(ST(silu_f(LD((u16)(a.x & 0xffff)))));                                                             \
        float f1 = LD(ST(silu_f(LD((u16)(a.x >> 16)))));                                                                \
        float f2 = LD(ST(silu_f(LD((u16)(a.y & 0xffff)))));                                                             \
        float f3 = LD(ST(silu_f(LD((u16)(a.y >> 16)))));                                                                \
        sum += f0 + f1 + f2 + f3; sq += f0*f0 + f1*f1 + f2*f2 + f3*f3;                                                  \
    }                                                                                                                   \
    __shared__ float r1[32], r2[32];                                                                                    \
    for (int off = 16; off > 0; off >>= 1) {                                                                            \
        sum += __shfl_xor_sync(0xffffffffu, sum, off);                                                                  \
        sq  += __shfl_xor_sync(0xffffffffu, sq,  off);                                                                  \
    }                                                                                                                   \
    if ((threadIdx.x & 31) == 0) { r1[threadIdx.x >> 5] = sum; r2[threadIdx.x >> 5] = sq; }                             \
    __syncthreads();                                                                                                    \
    if (threadIdx.x < 32) {                                                                                             \
        float s1 = threadIdx.x < (blockDim.x >> 5) ? r1[threadIdx.x] : 0.f;                                             \
        float s2 = threadIdx.x < (blockDim.x >> 5) ? r2[threadIdx.x] : 0.f;                                             \
        for (int off = 16; off > 0; off >>= 1) {                                                                        \
            s1 += __shfl_xor_sync(0xffffffffu, s1, off);                                                                \
            s2 += __shfl_xor_sync(0xffffffffu, s2, off);                                                                \
        }                                                                                                               \
        if (threadIdx.x == 0) { r1[0] = s1 / (float)D; r2[0] = rsqrtf(fmaxf(s2 / (float)D - r1[0] * r1[0], 0.f) + eps); }\
    }                                                                                                                   \
    __syncthreads();                                                                                                    \
    const float mu = r1[0], inv = r2[0];                                                                                \
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {                                                                \
        uint2 a = x4[i]; uint2 g = w4[i]; uint2 bb = b4[i]; uint2 q;                                                    \
        float f0 = (LD(ST(silu_f(LD((u16)(a.x & 0xffff))))) - mu) * inv * LD((u16)(g.x & 0xffff)) + LD((u16)(bb.x & 0xffff)); \
        float f1 = (LD(ST(silu_f(LD((u16)(a.x >> 16)))))    - mu) * inv * LD((u16)(g.x >> 16))    + LD((u16)(bb.x >> 16));    \
        float f2 = (LD(ST(silu_f(LD((u16)(a.y & 0xffff))))) - mu) * inv * LD((u16)(g.y & 0xffff)) + LD((u16)(bb.y & 0xffff)); \
        float f3 = (LD(ST(silu_f(LD((u16)(a.y >> 16)))))    - mu) * inv * LD((u16)(g.y >> 16))    + LD((u16)(bb.y >> 16));    \
        q.x = (unsigned)ST(f0) | ((unsigned)ST(f1) << 16);                                                              \
        q.y = (unsigned)ST(f2) | ((unsigned)ST(f3) << 16);                                                              \
        o4[i] = q;                                                                                                      \
    }                                                                                                                   \
}

KERNELS_V7(h, h2f, f2h)
KERNELS_V7(b, b2f, f2b)
'''

NAMES = [
    f"{k}_{s}"
    for s in ("h", "b")
    for k in ("rms_u16", "addrms_u16", "qkv_qknorm_silu_u16", "bias3_u16", "swiglu_u16", "silu_ln_u16")
]
THREADS = 256
PTX_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmkern_v7.ptx")


def _nvrtc():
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
    lib, path = _nvrtc()
    prog = ctypes.c_void_p()

    def chk(r, what):
        if r != 0:
            raise RuntimeError(f"nvrtc {what} failed ({r})")

    chk(lib.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"cmkern_v7.cu", 0, None, None), "create")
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
        self.cu = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        cu = self.cu
        cu.cuLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        )
        self._ck(cu.cuInit(0), "cuInit")
        torch.zeros(1, device=device)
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
        for name in NAMES:
            f = ctypes.c_void_p()
            self._ck(cu.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), f"getfn {name}")
            self.fn[name] = f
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
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        pp = ctypes.cast(params, ctypes.c_void_p)
        r = self.cu.cuLaunchKernel(self.fn[name], int(grid), 1, 1, THREADS, 1, 1, 0, stream, pp, None)
        if r == 201:
            self._ck(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
            r = self.cu.cuLaunchKernel(self.fn[name], int(grid), 1, 1, THREADS, 1, 1, 0, stream, pp, None)
        self._ck(r, f"cuLaunchKernel {name}")


_D = {}
STATUS = {}


def _sfx(dt):
    return {torch.float16: "h", torch.bfloat16: "b"}.get(dt)


def _p(t):
    return ctypes.c_void_p(t.data_ptr())


def _grid(drv, n4):
    return max(1, min((n4 + THREADS - 1) // THREADS, drv.sms * 8))


def _ok16(*ts):
    return all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in ts)


def rms_u16(x, w, eps=1e-6):
    drv = _D.get(x.device)
    s = _sfx(x.dtype)
    D = x.shape[-1]
    if drv is None or s is None or w.dtype != x.dtype or D % 4 or D > 4 * 4 * THREADS:
        return None
    ho = torch.empty_like(x)
    if not _ok16(x, w, ho):
        return None
    drv.launch("rms_u16_" + s, x.numel() // D, (_p(x), _p(w), _p(ho), ctypes.c_int(D), ctypes.c_float(eps)))
    return ho


def addrms_u16(x, y, w, eps=1e-6):
    drv = _D.get(x.device)
    s = _sfx(x.dtype)
    D = x.shape[-1]
    if drv is None or s is None or y.dtype != x.dtype or w.dtype != x.dtype or y.shape != x.shape or D % 4 or D > 4 * 4 * THREADS:
        return None
    xo = torch.empty_like(x)
    ho = torch.empty_like(x)
    if not _ok16(x, y, w, xo, ho):
        return None
    drv.launch("addrms_u16_" + s, x.numel() // D, (_p(x), _p(y), _p(w), _p(xo), _p(ho), ctypes.c_int(D), ctypes.c_float(eps)))
    return xo, ho


def qkv_qknorm_silu_u16(qkv, wq, wk, B, L, H, eps=1e-6):
    drv = _D.get(qkv.device)
    s = _sfx(qkv.dtype)
    if drv is None or s is None or wq.dtype != qkv.dtype or wk.dtype != qkv.dtype or wq.numel() != 32:
        return None
    qo = torch.empty((B, H, L, 32), dtype=qkv.dtype, device=qkv.device)
    ko = torch.empty((B, H, L, 32), dtype=qkv.dtype, device=qkv.device)
    vo = torch.empty((B, H, L, 32), dtype=qkv.dtype, device=qkv.device)
    if not _ok16(qkv, wq, wk, qo, ko, vo):
        return None
    warps_per_blk = THREADS // 32
    grid = (B * L * H + warps_per_blk - 1) // warps_per_blk
    drv.launch(
        "qkv_qknorm_silu_u16_" + s,
        grid,
        (_p(qkv), _p(wq), _p(wk), _p(qo), _p(ko), _p(vo), ctypes.c_int(B), ctypes.c_int(L), ctypes.c_int(H), ctypes.c_float(eps)),
    )
    return qo, ko, vo


def bias3_u16(a, b, st):
    drv = _D.get(a.device)
    s = _sfx(a.dtype)
    if drv is None or s is None or b.dtype != a.dtype or st.dtype != a.dtype or a.shape != b.shape or st.numel() % 4:
        return None
    o = torch.empty_like(a)
    if not _ok16(a, b, st, o):
        return None
    n4 = a.numel() // 4
    drv.launch("bias3_u16_" + s, _grid(drv, n4), (_p(a), _p(b), _p(st), _p(o), ctypes.c_longlong(st.numel()), ctypes.c_longlong(n4)))
    return o


def swiglu_u16(ab):
    drv = _D.get(ab.device)
    s = _sfx(ab.dtype)
    F2 = ab.shape[-1]
    if drv is None or s is None or F2 % 8:
        return None
    o = torch.empty(ab.shape[:-1] + (F2 // 2,), dtype=ab.dtype, device=ab.device)
    if not _ok16(ab, o):
        return None
    n4 = o.numel() // 4
    drv.launch("swiglu_u16_" + s, _grid(drv, n4), (_p(ab), _p(o), ctypes.c_int(F2 // 2), ctypes.c_longlong(n4)))
    return o


def silu_ln_u16(x, w, b, eps=1e-5):
    drv = _D.get(x.device)
    s = _sfx(x.dtype)
    D = x.shape[-1]
    if drv is None or s is None or w.dtype != x.dtype or b.dtype != x.dtype or D % 4:
        return None
    o = torch.empty_like(x)
    if not _ok16(x, w, b, o):
        return None
    drv.launch("silu_ln_u16_" + s, x.numel() // D, (_p(x), _p(w), _p(b), _p(o), ctypes.c_int(D), ctypes.c_float(eps)))
    return o


def _close(a, b, ulps, atol=1e-4):
    eps = torch.finfo(b.dtype).eps
    a, b = a.float(), b.float()
    return bool(((a - b).abs() <= ulps * eps * b.abs() + atol).all())


def _selftest(device, dt):
    import torch.nn.functional as F
    g = torch.Generator(device=device).manual_seed(12345)
    B, L, H, D, Fdim = 4, 64, 32, 1024, 1792
    x = torch.randn((B, L, D), device=device, dtype=dt, generator=g)
    y = torch.randn((B, L, D), device=device, dtype=dt, generator=g)
    w = torch.randn((D,), device=device, dtype=dt, generator=g)
    # 1. rms_u16
    r0 = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(dt)
    r1 = rms_u16(x, w, 1e-6)
    assert r1 is not None and _close(r1, r0, 2), f"rms_u16 {dt} max={(r0.float()-r1.float()).abs().max().item()}"
    # 2. addrms_u16 (matches kernel's u16-rounded xo before RMSNorm)
    s_ref = (x.float() + y.float()).to(dt)
    r0 = (s_ref.float() * torch.rsqrt(s_ref.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(dt)
    xo, ho = addrms_u16(x, y, w, 1e-6)
    assert _close(xo, s_ref, 1), f"addrms_u16 xo {dt} max={(xo.float()-s_ref.float()).abs().max().item()}"
    assert _close(ho, r0, 2), f"addrms_u16 ho {dt} max={(ho.float()-r0.float()).abs().max().item()}"
    # 3. qkv_qknorm_silu_u16 (matches kernel's u16-rounded qn/kn before SiLU)
    qkv = torch.randn((B, L, 3 * D), device=device, dtype=dt, generator=g)
    wq = torch.randn((32,), device=device, dtype=dt, generator=g)
    wk = torch.randn((32,), device=device, dtype=dt, generator=g)
    qkv_r = qkv.reshape(B, L, 3, H, 32)
    qr = qkv_r[:, :, 0].transpose(1, 2).float()
    kr = qkv_r[:, :, 1].transpose(1, 2).float()
    vr = qkv_r[:, :, 2].transpose(1, 2).float()
    qn = (qr * torch.rsqrt(qr.pow(2).mean(-1, keepdim=True) + 1e-6) * wq.float()).to(dt)
    kn = (kr * torch.rsqrt(kr.pow(2).mean(-1, keepdim=True) + 1e-6) * wk.float()).to(dt)
    qr = F.silu(qn.float()).to(dt)
    kr = F.silu(kn.float()).to(dt)
    vr = F.silu(vr).to(dt)
    qo, ko, vo = qkv_qknorm_silu_u16(qkv, wq, wk, B, L, H, 1e-6)
    assert _close(qo, qr, 2), f"qkv qo {dt} max={(qo.float()-qr.float()).abs().max().item()}"
    assert _close(ko, kr, 2), f"qkv ko {dt} max={(ko.float()-kr.float()).abs().max().item()}"
    assert _close(vo, vr, 2), f"qkv vo {dt} max={(vo.float()-vr.float()).abs().max().item()}"
    # 4. bias3_u16 (FP32 ternary sum)
    ba = torch.randn((B, H, 64, 64), device=device, dtype=dt, generator=g)
    bb = torch.randn((B, H, 64, 64), device=device, dtype=dt, generator=g)
    st = torch.randn((H, 64, 64), device=device, dtype=dt, generator=g)
    bo_ref = (ba.float() + bb.float() + st.float()).to(dt)
    bo = bias3_u16(ba, bb, st)
    assert _close(bo, bo_ref, 1), f"bias3_u16 {dt} max={(bo.float()-bo_ref.float()).abs().max().item()}"
    # 5. swiglu_u16 (matches kernel's u16-rounded silu(a) before * b)
    ab = torch.randn((B, L, 2 * Fdim), device=device, dtype=dt, generator=g)
    a1, b1 = ab.chunk(2, dim=-1)
    sw_ref = (F.silu(a1.float()).to(dt).float() * b1.float()).to(dt)
    sw = swiglu_u16(ab)
    assert _close(sw, sw_ref, 2), f"swiglu_u16 {dt} max={(sw.float()-sw_ref.float()).abs().max().item()}"
    # 6. silu_ln_u16 (matches kernel's u16-rounded silu(x) before LayerNorm)
    gx = torch.randn((B, 256), device=device, dtype=dt, generator=g)
    gw = torch.randn((256,), device=device, dtype=dt, generator=g)
    gb = torch.randn((256,), device=device, dtype=dt, generator=g)
    gs = F.silu(gx.float()).to(dt)
    ln_ref = F.layer_norm(gs.float(), (256,), gw.float(), gb.float(), 1e-5).to(dt)
    ln_o = silu_ln_u16(gx, gw, gb, 1e-5)
    assert _close(ln_o, ln_ref, 2, atol=2e-3), f"silu_ln_u16 {dt} max={(ln_o.float()-ln_ref.float()).abs().max().item()}"


def load(device, ptx_path=None):
    orig = torch.device(device)
    device = orig
    if device.type != "cuda":
        _D[device] = None
        STATUS[orig] = "not cuda"
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device in _D:
        return _D[device] is not None
    p = ptx_path or PTX_FILE
    try:
        if os.path.isfile(p):
            ptx = open(p, encoding="utf-8").read()
        else:
            ptx, _ = build_ptx()
        drv = _Driver(device, ptx)
        _D[device] = drv
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            for dt in (torch.float16, torch.bfloat16):
                if dt == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                    continue
                _selftest(device, dt)
        STATUS[orig] = STATUS[device] = "ok"
        return True
    except Exception as e:
        _D[device] = None
        STATUS[orig] = STATUS[device] = f"{type(e).__name__}: {e}"
        return False


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        out = sys.argv[2]
        arch = sys.argv[3] if len(sys.argv) >= 4 else "compute_75"
        ptx, libp = build_ptx(arch=arch)
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(ptx)
        print(f"Built {out} ({len(ptx)} bytes) via {libp} arch={arch}", flush=True)
        if torch.cuda.is_available():
            ok = load(torch.device("cuda"), ptx_path=out)
            print(f"Self-test: ok={ok} status={STATUS.get(torch.device('cuda'))}", flush=True)
            assert ok, f"Self-test failed: {STATUS}"
    else:
        print("Usage: python cmkern_v7.py build OUT.ptx [compute_75]")

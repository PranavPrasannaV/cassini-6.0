
"""
Mamba-3 style selective SSM in plain PyTorch, used by Cassini's Eval and Search networks.

Differences from Mamba-1:
  1. exponential-trapezoidal discretization (second order)
  2. complex-valued state transitions (RoPE-like rotations)
  3. MIMO-shaped B/C projections
  4. BCNorm: RMSNorm on the B and C projections
  5. no Conv1d; biases on the B/C projection take its place

Reference: arXiv:2603.15569 (Mamba-3)
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from dataclasses import dataclass, field
from einops import rearrange, repeat


# Inference scan for the bidirectional block. "" (default) = the reference/Triton path;
# "exact" / "fast" / "norot" / "norotf" = triton_scan.triton_scan_bidir_infer (see Mamba3Block.forward).
INFER_SCAN = os.environ.get("CM_SCAN_INFER", "")


def prime_rot(model):
    """For INFER_SCAN "norot": fill every block's rotation flag (_rot_live's cache) eagerly, one host sync per
    block, so a torch.compile'd forward reads it as a constant instead of splitting the graph."""
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "_rot_live") and hasattr(m, "_compute_A"):
                m._rot_live(m._compute_A()[1])


@dataclass
class MambaConfig:
    d_model: int = 512
    n_layer: int = 16
    vocab_size: int = 8192
    d_state: int = 64           # Mamba-3 is efficient with larger N
    expand: int = 2
    dt_rank: int = 'auto'
    pad_vocab_size_multiple: int = 8
    bias: bool = False

    use_complex: bool = True    # complex-valued state transitions
    phase_init: float = 0.0     # A_phase ~ U(-p, p); 0 = zeros, a zero-gradient fixed point
    mimo_p: int = 4             # MIMO input/output channels
    use_bcnorm: bool = True     # RMSNorm on B,C projections
    bc_bias: bool = False       # Mamba-3's learnable B/C bias after BCNorm, init 1
    # V7 G (gm/model.py grouped_mamba only; 1 / 0 = v1): bc_groups B/C sets, one per scan channel group instead of
    # one shared by every channel; rope_pairs = the complex state as data-dependent RoPE on B/C (rope_proj step x
    # rope_omega frequency, accumulated along each ray) on the first 2 x rope_pairs decay states
    bc_groups: int = 1
    rope_pairs: int = 0
    rope_bound: float = 0.0     # V7 round 2: > 1 = rope step rope_bound x sigmoid (bounded, init 1); 0 = v1 softplus
    # V7 H (grouped_mamba only; False = v1): true MIMO, channel d mixes the mimo_p B / C vectors with its own weights
    # mimo_s / mimo_c (init 1 = the summed B / C of v1) instead of every channel reading their sum
    mimo_mix: bool = False

    # Negative-eigenvalue tracking channels: the last n_track_state states use a real, signed,
    # time-invariant eigenvalue tanh(theta) in (-1, 1). Values near -1 flip sign each step, so they
    # can track parity-like state (castling rights, repetition) that decay-only SSMs cannot.
    n_track_state: int = 0
    # Forward + reversed scan for 2D board awareness. Must be False for any model that uses
    # step()/prime_cache (the Search Mamba), or the O(1) recurrence is no longer exact.
    bidirectional: bool = False

    grad_checkpoint: bool = False  # recompute each layer in backward to save VRAM
    # Recompute the selective scan chunk by chunk in backward, so only one chunk's
    # (B, chunk, d_inner, d_state) working set is alive at a time. Same math, exact gradients.
    scan_checkpoint: bool = True
    # Fused Triton scan kernel (same recurrence, analytic backward). Enable only after
    # triton_scan.verify() passes on the GPU; train.py --triton runs that check.
    use_triton_scan: bool = False

    def __post_init__(self):
        self.d_inner = int(self.expand * self.d_model)

        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

        assert 0 <= self.n_track_state < self.d_state, "n_track_state must be < d_state"
        self.n_rot_state = self.d_state - self.n_track_state

        if self.vocab_size % self.pad_vocab_size_multiple != 0:
            self.vocab_size += (
                self.pad_vocab_size_multiple
                - self.vocab_size % self.pad_vocab_size_multiple
            )


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        # fp32 statistics: the sum of squares over d_model loses precision in bf16
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def einsum(a, b, pattern):
    return torch.einsum(pattern.replace(" ", ""), a, b)


# Chunk length for the streaming selective scan. Smaller = less peak VRAM (the
# (B, chunk, d_inner, d_state) working set) but more Python-level chunk steps.
# 32 suits L ~107 on an 8 GB card. Same math at any value.
SCAN_CHUNK = 32


def parallel_scan(gates, tokens):
    """
    GPU-parallel inclusive prefix scan for the linear recurrence:
        h[t] = gates[t] * h[t-1] + tokens[t],   h[-1] = 0

    Hillis-Steele: O(log L) sequential steps, each parallel across batch,
    hidden dim and state dim. Works for real and complex tensors.

    Args:
        gates:  (B, L, ...) multiplicative coefficients
        tokens: (B, L, ...) additive inputs

    Returns:
        (B, L, ...) hidden states h[0..L-1]
    """
    a = gates
    b = tokens

    stride = 1
    while stride < a.shape[1]:
        b = torch.cat([
            b[:, :stride],
            a[:, stride:] * b[:, :-stride] + b[:, stride:]
        ], dim=1)
        a = torch.cat([
            a[:, :stride],
            a[:, stride:] * a[:, :-stride]
        ], dim=1)
        stride *= 2

    return b


class Mamba3Block(nn.Module):
    """
    One Mamba-3 layer: exponential-trapezoidal discretization, complex-valued
    (rotational) state transitions, MIMO-shaped B/C, BCNorm, and no causal
    Conv1d (biases in B/C replace it).
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        d_inner = config.d_inner
        n = config.d_state                  # total state dim
        n_rot = config.n_rot_state          # rotational/decay channels
        n_track = config.n_track_state      # negative-eigenvalue tracking channels
        p = config.mimo_p

        self.in_proj = nn.Linear(config.d_model, d_inner * 2, bias=config.bias)

        # output: dt_rank + B (n*p) + C (n*p); B/C cover all n states
        # the bias stands in for the removed Conv1d
        ssm_proj_size = config.dt_rank + n * p * 2 * config.bc_groups
        self.x_proj = nn.Linear(d_inner, ssm_proj_size, bias=True)

        self.dt_proj = nn.Linear(config.dt_rank, d_inner, bias=True)
        # dt bias = inverse softplus of a log-uniform dt in [0.001, 0.1]
        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
            )
            inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
            self.dt_proj.bias.copy_(inv_dt)
            self.dt_proj.bias._no_reinit = True

        # A for the rotational/decay channels (the first n_rot states)
        if n_rot > 0:
            if config.use_complex:
                # rotational dynamics: A = r * exp(i*theta)
                log_A_mag = torch.log(
                    repeat(torch.arange(1, n_rot + 1, dtype=torch.float32), 'n -> d n', d=d_inner)
                )
                self.A_log_mag = nn.Parameter(log_A_mag)
                # At phase 0 the loss gradient on A_phase is exactly 0 (A_real = mag cos(phase) and the
                # scan's cos(delta x A_imag) factor both have zero slope there), so a zero init is a fixed
                # point: the model keeps A_imag == 0 and the rotational channels act as real decays.
                self.A_phase = nn.Parameter(torch.zeros(d_inner, n_rot))
                if config.phase_init:
                    with torch.no_grad():
                        self.A_phase.uniform_(-config.phase_init, config.phase_init)
            else:
                A = repeat(torch.arange(1, n_rot + 1, dtype=torch.float32), 'n -> d n', d=d_inner)
                self.A_log = nn.Parameter(torch.log(A))

        # Tracking channels (the last n_track states): real signed eigenvalue
        # tanh(theta) in (-1, 1), initialised across the range, near -1 included,
        # so some channels start as parity / sign-flip trackers.
        if n_track > 0:
            theta = torch.atanh(torch.linspace(-0.95, 0.95, n_track).clamp(-0.999, 0.999))
            self.track_theta = nn.Parameter(theta.unsqueeze(0).repeat(d_inner, 1))

        if config.use_bcnorm:
            self.b_norm = RMSNorm(n * p)
            self.c_norm = RMSNorm(n * p)
        # Mamba-3's learnable bias on B and C after the norm, init 1
        if config.bc_bias:
            self.b_bias = nn.Parameter(torch.ones(n * p))
            self.c_bias = nn.Parameter(torch.ones(n * p))

        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, config.d_model, bias=config.bias)
        # Depth-scaled init (GPT-2/Mamba convention): Mamba._init_weights sets this
        # residual-stream projection to std 0.02/sqrt(2*n_layer) so activations
        # don't grow with depth.
        self.out_proj._residual_scale = (2 * config.n_layer) ** -0.5
        if config.rope_pairs:
            assert 2 * config.rope_pairs <= n_rot, "rope_pairs: pairs of decay states"
            # the rotation step per square and B/C set: softplus(bias) = 1 with zero weights at init (a plain RoPE
            # along each ray to start; data-dependent as the weights learn)
            self.rope_proj = nn.Linear(d_inner, config.bc_groups, bias=True)
            self.rope_proj._zero_init = True
            with torch.no_grad():
                self.rope_proj.weight.zero_()
                # rope_bound B: B sigmoid(-log(B - 1)) = 1; v1: softplus(log(e - 1)) = 1
                assert not config.rope_bound or config.rope_bound > 1, "rope_bound: > 1 (step 1 at init)"
                self.rope_proj.bias.fill_(-math.log(config.rope_bound - 1.0) if config.rope_bound
                                          else math.log(math.e - 1.0))
            self.rope_proj.bias._no_reinit = True
            # frequencies in rad per unit step: pi (a sign flip per step: parity), pi / 2, pi / 4, ...
            self.rope_omega = nn.Parameter(torch.tensor([math.pi / 2 ** k for k in range(config.rope_pairs)])
                                           .repeat(config.bc_groups, 1))
        if config.mimo_mix:
            assert p > 1, "mimo_mix needs mimo_p > 1"
            # V7 H: channel d's state reads sum_p mimo_s[d, p] B_p and is read out by sum_q mimo_c[d, q] C_q (rank p per
            # channel); all ones = the summed B / C every channel shared before
            self.mimo_s = nn.Parameter(torch.ones(d_inner, p))
            self.mimo_c = nn.Parameter(torch.ones(d_inner, p))

    def _rot_live(self, A_imag):
        """For INFER_SCAN "norot": False only if every A_imag entry is exactly 0 (see the A_phase comment),
        so the inference scan may skip the rotation and stay bit-identical. One host sync per block,
        cached until the phase parameters change (their _version)."""
        if A_imag is None:
            return False
        c = getattr(self, "_rot_cache", None)
        # under torch.compile, use the flag an eager call cached (prime_rot): the _version check and the
        # host sync below would split the graph, and the outputs would no longer match "exact" bitwise
        if c is not None and torch.compiler.is_compiling():
            return c[1]
        key = (self.A_phase._version, self.A_log_mag._version)
        if c is None or c[0] != key:
            c = self._rot_cache = (key, bool((A_imag != 0).any()))
        return c[1]

    def _compute_A(self):
        """
        Return (A_real, A_imag) for the rotational channels, shape (d_inner, n_rot),
        or (None, None) if there are none. Shared by the scan and step().

        Complex: A = mag * exp(i*phase) with mag = -exp(A_log_mag) (decaying).
        Real:    A = -exp(A_log), A_imag = None.
        """
        if self.config.n_rot_state == 0:
            return None, None
        if self.config.use_complex:
            mag = -torch.exp(self.A_log_mag.float())     # (d_inner, n_rot)
            # Keep cos(phase) >= 0 so A_real = mag*cos(phase) stays <= 0 (mag is negative);
            # past |phase| = pi/2, A_real turns positive and exp(delta*A_real) overflows to NaN.
            # The clamp is the identity inside (-pi/2, pi/2), so a stable model is unaffected.
            _pmax = math.pi / 2 - 1e-4
            phase = self.A_phase.float().clamp(-_pmax, _pmax)
            return mag * torch.cos(phase), mag * torch.sin(phase)
        return -torch.exp(self.A_log.float()), None

    def _track_gate(self):
        """Real signed eigenvalue for the tracking channels: (d_inner, n_track)."""
        return torch.tanh(self.track_theta.float())

    def _plain(self):
        assert self.config.bc_groups == 1 and not self.config.rope_pairs and not self.config.mimo_mix, \
            "bc_groups / rope_pairs / mimo_mix run only in gm/model.py grouped_mamba (the ray scan modes)"

    def forward(self, x):
        """
        Args:
            x: (B, L, d_model)
        Returns:
            (B, L, d_model)
        """
        self._plain()
        xz = self.in_proj(x)                     # (B, L, 2*d_inner)
        x_branch, z = xz.chunk(2, dim=-1)        # each (B, L, d_inner)

        # no Conv1d in Mamba-3: SiLU directly
        x_branch = F.silu(x_branch)

        # forward scan, plus a reversed one for the bidirectional Eval Mamba
        if not self.config.bidirectional:
            y = self.ssm(x_branch)
        elif (INFER_SCAN and getattr(self.config, "use_triton_scan", False) and x_branch.is_cuda
              and not torch.is_grad_enabled()):
            # opt-in: both directions in one inference kernel reading the sequence in place.
            # "exact" = the same recurrence and sums as below; "fast" = cos.approx in the rotation
            from triton_scan import triton_scan_bidir_infer
            delta, B, C = self._ssm_proj(x_branch)
            A_real, A_imag = self._compute_A()
            track = self._track_gate() if self.config.n_track_state > 0 else None
            # "norot": exact, minus the cos(0) = 1 factor when every phase is exactly 0
            rot = self._rot_live(A_imag) if INFER_SCAN in ("norot", "norotf") else True
            # "norotf": norot with the epilogue below fused into the scan kernel, in the compiled forward only
            # (it reproduces torch.compile's fused epilogue; eager rounds silu(z) to bf16 and keeps norot's path)
            if INFER_SCAN == "norotf" and not rot and torch.compiler.is_compiling():
                from triton_scan import triton_scan_bidir_fused_infer
                return self.out_proj(triton_scan_bidir_fused_infer(
                    delta, x_branch, B.sum(dim=-1), C.sum(dim=-1), A_real, track, self.config.n_rot_state,
                    self.config.d_state, z, self.D))
            ys = triton_scan_bidir_infer(delta, x_branch, B.sum(dim=-1), C.sum(dim=-1), A_real, A_imag,
                                         track, self.config.n_rot_state, self.config.d_state,
                                         fast=INFER_SCAN == "fast", rot=rot)
            y = (ys[0] + x_branch * self.D) + (ys[1] + x_branch * self.D)
            y = y - x_branch * self.D
        else:
            # Per-token projections commute with time reversal, so project once
            # and flip the results: bit-identical to ssm(flip(x)) at half the
            # projection cost. The scan still runs once per direction.
            delta, B, C = self._ssm_proj(x_branch)
            A_real, A_imag = self._compute_A()
            y = self._selective_scan_trapezoidal(
                x_branch, delta, A_real, A_imag, B, C, self.D)
            y = y + self._selective_scan_trapezoidal(
                x_branch.flip(1), delta.flip(1), A_real, A_imag,
                B.flip(1), C.flip(1), self.D).flip(1)
            # each scan adds its own u*D skip; drop the duplicate so this path
            # carries one skip, like the causal path and step()
            y = y - x_branch * self.D

        z = F.silu(z)
        output = y * z
        output = self.out_proj(output)

        return output

    def forward_with_state(self, x):
        """
        Like forward() but also returns the final recurrent state (h, dBu_last)
        so a caller can continue the sequence via step(). Used to prime an MCTS
        / line-evaluation cache from a full board encoding.

        Returns: (output_seq (B,L,d_model), (h_last, dBu_last))
        """
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)
        x_branch = F.silu(x_branch)
        y, state = self.ssm(x_branch, return_state=True)
        z = F.silu(z)
        return self.out_proj(y * z), state

    def _ssm_proj(self, u):
        """Per-token SSM parameter projections: u -> (delta, B, C)."""
        config = self.config
        batch, L, _ = u.shape
        n = config.d_state
        p = config.mimo_p

        G = config.bc_groups
        x_dbl = self.x_proj(u)  # (B, L, dt_rank + 2*n*p*G)
        dt_raw, B_raw, C_raw = x_dbl.split(
            [config.dt_rank, n * p * G, n * p * G], dim=-1
        )
        if G > 1:                           # one B/C set per scan channel group, each normed on its own
            B_raw = B_raw.view(batch, L, G, n * p)
            C_raw = C_raw.view(batch, L, G, n * p)
        if config.use_bcnorm:
            B_raw = self.b_norm(B_raw)
            C_raw = self.c_norm(C_raw)
        if config.bc_bias:                  # cast so B / C keep their dtype (bf16 under autocast)
            B_raw = B_raw + self.b_bias.to(B_raw.dtype)
            C_raw = C_raw + self.c_bias.to(C_raw.dtype)
        B = B_raw.view(batch, L, n, p) if G == 1 else B_raw.view(batch, L, G, n, p)   # MIMO: (B, L, [G,] n, p)
        C = C_raw.view(batch, L, n, p) if G == 1 else C_raw.view(batch, L, G, n, p)
        delta = F.softplus(self.dt_proj(dt_raw))  # (B, L, d_inner)
        return delta, B, C

    def ssm(self, u, return_state=False):
        """
        Selective SSM with exponential-trapezoidal discretization:
            h[t] = dA[t] * h[t-1] + 0.5 * (dB[t]*u[t] + dA[t]*dB[t-1]*u[t-1])

        The second-order rule uses both the current and the previous input.
        """
        self._plain()
        delta, B, C = self._ssm_proj(u)
        A_real, A_imag = self._compute_A()
        return self._selective_scan_trapezoidal(
            u, delta, A_real, A_imag, B, C, self.D, return_state=return_state
        )

    def _selective_scan_trapezoidal(self, u, delta, A_real, A_imag, B, C, D,
                                    return_state=False):
        """
        Exponential-trapezoidal selective scan.

        Euler (Mamba-1):
            h[t] = dA * h[t-1] + dB * u[t]

        Trapezoidal (Mamba-3):
            h[t] = dA * h[t-1] + 0.5*(dB_t*u_t + dA_t * dB_{t-1}*u_{t-1})

        The trapezoidal correction gives second-order accuracy by blending
        the current and previous input contributions.
        """
        batch, L, d_inner = u.shape
        config = self.config

        # contract to (B, L, N); the (B, L, D, N) tensor is built per chunk only
        B_contracted = B.sum(dim=-1)            # (B, L, N)
        C_contracted = C.sum(dim=-1)            # (B, L, N)
        track = self._track_gate() if config.n_track_state > 0 else None  # (D, n_track)

        # fused Triton scan (same recurrence): flag on, CUDA, triton importable,
        # and not the return_state priming path, which is handled below
        if getattr(config, "use_triton_scan", False) and u.is_cuda and not return_state:
            from triton_scan import HAS_TRITON, triton_trapezoidal_scan
            if HAS_TRITON:
                y = triton_trapezoidal_scan(
                    u=u, delta=delta, B_contracted=B_contracted,
                    C_contracted=C_contracted, A_real=A_real, A_imag=A_imag,
                    track=track, n_rot=config.n_rot_state, n_state=config.d_state)
                return y + u * D

        # Fused Triton path for inference priming (return_state, no grad). The
        # kernel checkpoints chunk-boundary states internally; the exact final
        # (h, dBu_last) is rebuilt by reference-scanning only the last <= CHUNK
        # tokens from that checkpoint. Any failure falls back to the reference scan.
        if (getattr(config, "use_triton_scan", False) and u.is_cuda
                and return_state and not torch.is_grad_enabled()):
            try:
                from triton_scan import HAS_TRITON, triton_scan_with_state
                if HAS_TRITON:
                    y_k, h0, d0, s_last = triton_scan_with_state(
                        delta=delta, u=u, B_contracted=B_contracted,
                        C_contracted=C_contracted, A_real=A_real, A_imag=A_imag,
                        track=track, n_rot=config.n_rot_state,
                        n_state=config.d_state)
                    _, h_f, dBu_f = self._scan_chunk(
                        delta[:, s_last:], u[:, s_last:],
                        B_contracted[:, s_last:], C_contracted[:, s_last:],
                        h0, d0, A_real, A_imag, track)
                    return y_k + u * D, (h_f, dBu_f)
            except Exception:
                pass    # fall back to the reference path below

        # Chunk-streaming scan: the same result as one full-length scan, but only a
        # (B, CHUNK, d_inner, d_state) working set exists per chunk. In training each
        # chunk is also gradient-checkpointed, so backward holds one chunk's
        # intermediates at a time. Exact same gradients.
        use_ckpt = (config.scan_checkpoint and self.training
                    and torch.is_grad_enabled())
        h = torch.zeros((batch, d_inner, config.d_state),
                        device=u.device, dtype=torch.float32)   # carry state
        dBu_prev_last = None                                     # carry for trapezoid
        ys = []
        for s in range(0, L, SCAN_CHUNK):
            e = min(s + SCAN_CHUNK, L)
            args = (delta[:, s:e], u[:, s:e], B_contracted[:, s:e],
                    C_contracted[:, s:e], h, dBu_prev_last, A_real, A_imag, track)
            if use_ckpt:
                y_c, h, dBu_prev_last = torch.utils.checkpoint.checkpoint(
                    self._scan_chunk, *args, use_reentrant=False)
            else:
                y_c, h, dBu_prev_last = self._scan_chunk(*args)
            ys.append(y_c)

        y = torch.cat(ys, dim=1) + u * D

        if return_state:
            # (h_last, dBu_last): the exact state step() continues from
            return y, (h, dBu_prev_last)
        return y

    def _scan_chunk(self, delta_c, u_c, B_c, C_c, h, dBu_prev, A_real, A_imag, track, keep=None):
        """
        One chunk of the streaming trapezoidal scan:
            h[t] = g[t]*h[t-1] + 0.5*(dBu[t] + g[t]*dBu[t-1])
        starting from carry state `h` (and `dBu_prev`, the previous token's input
        contribution; None means zeros for the very first chunk).

        A separate function so training can recompute it chunk by chunk in
        backward (torch.utils.checkpoint); see _selective_scan_trapezoidal.

        Returns: (y_c (B,c,d_inner), h_last (B,d_inner,N), dBu_last (B,d_inner,N))
        """
        batch, c, d_inner = u_c.shape

        # fp32 recurrence: in bf16, repeated near-1 gate products (the n_track
        # parity channels especially) lose mantissa. The fused Triton path also
        # computes in fp32, so the two paths match.
        delta_c = delta_c.float()
        u_c = u_c.float()
        B_c = B_c.float()
        C_c = C_c.float()

        # gates_c : (B, c, D, N)
        groups = []
        if A_real is not None:
            dec = torch.exp(einsum(delta_c, A_real, 'b l d, d n -> b l d n'))
            if A_imag is not None:
                dec = dec * torch.cos(einsum(delta_c, A_imag, 'b l d, d n -> b l d n'))
            groups.append(dec)
        if track is not None:
            groups.append(track.view(1, 1, d_inner, -1).expand(batch, c, d_inner, -1))
        gates_c = groups[0] if len(groups) == 1 else torch.cat(groups, dim=-1)
        if keep is not None:
            # keep (B, c, D) multiplies every gate; 0 resets the state there (gm/model.py ray_reset)
            gates_c = gates_c * keep.float().unsqueeze(-1)

        # dBu_c : (B, c, D, N)
        dBu_c = einsum(delta_c, B_c, 'b l d, b l n -> b l d n') * u_c.unsqueeze(-1)
        if dBu_prev is None:
            dBu_prev = torch.zeros_like(dBu_c[:, 0])
        dBu_prev_c = torch.cat([dBu_prev.unsqueeze(1), dBu_c[:, :-1]], dim=1)
        tokens_c = 0.5 * dBu_c + 0.5 * gates_c * dBu_prev_c

        # Fold the carried state into the first token: h[t] = g[t]*h[t-1] + x[t]
        # with h[-1] = carry is the same recurrence as h[-1] = 0 with
        # x[0] += g[0]*carry. This avoids a gate-cumprod tensor and its autograd memory.
        tok0 = tokens_c[:, 0] + gates_c[:, 0] * h.to(gates_c.dtype)
        tokens_c = torch.cat([tok0.unsqueeze(1), tokens_c[:, 1:]], dim=1)

        h_c = parallel_scan(gates_c, tokens_c)                # (B, c, D, N)
        y_c = torch.einsum('bldn,bln->bld', h_c, C_c)
        return y_c, h_c[:, -1], dBu_c[:, -1]

    def step(self, x_t, state=None):
        """
        Single-token recurrent update, O(1) in sequence length.

        Reproduces exactly the recurrence the parallel scan computes, so a
        cached state can be extended one move at a time without reprocessing
        the whole sequence (fast MCTS / line evaluation).

        Args:
            x_t:   (B, d_model) - one token embedding
            state: (h, dBu_prev) from a previous step, or None to start fresh.
                   h:        (B, d_inner, n)  - compressed SSM state
                   dBu_prev: (B, d_inner, n)  - previous input contribution
                             (needed for the trapezoidal blend)
        Returns:
            out:       (B, d_model)
            new_state: (h, dBu_prev)
        """
        config = self.config
        n = config.d_state
        p = config.mimo_p
        B = x_t.shape[0]

        self._plain()
        xz = self.in_proj(x_t)                         # (B, 2*d_inner)
        x_branch, z = xz.chunk(2, dim=-1)
        x_branch = F.silu(x_branch)                    # u_t : (B, d_inner)

        x_dbl = self.x_proj(x_branch)                  # (B, dt_rank + 2*n*p)
        dt_raw, B_raw, C_raw = x_dbl.split(
            [config.dt_rank, n * p, n * p], dim=-1
        )
        if config.use_bcnorm:
            B_raw = self.b_norm(B_raw)
            C_raw = self.c_norm(C_raw)
        if config.bc_bias:                             # as in _ssm_proj
            B_raw = B_raw + self.b_bias.to(B_raw.dtype)
            C_raw = C_raw + self.c_bias.to(C_raw.dtype)

        B_mat = B_raw.view(B, n, p)
        C_mat = C_raw.view(B, n, p)
        delta = F.softplus(self.dt_proj(dt_raw))       # (B, d_inner)

        A_real, A_imag = self._compute_A()             # (d_inner, n_rot) or None

        # Real scan gate per state group, matching the parallel scan exactly.
        gate_groups = []
        if A_real is not None:
            dA_decay = torch.exp(delta.unsqueeze(-1) * A_real.unsqueeze(0))  # (B, d_inner, n_rot)
            if A_imag is not None:
                dA_decay = dA_decay * torch.cos(delta.unsqueeze(-1) * A_imag.unsqueeze(0))
            gate_groups.append(dA_decay)
        if config.n_track_state > 0:
            tg = self._track_gate()                    # (d_inner, n_track)
            gate_groups.append(tg.unsqueeze(0).expand(B, config.d_inner, -1))
        gates_t = gate_groups[0] if len(gate_groups) == 1 else torch.cat(gate_groups, dim=-1)

        B_contracted = B_mat.sum(dim=-1)               # (B, n)
        # fp32 recurrence: the carried state must not drop to bf16 under
        # autocast; the scan carries h in fp32 too.
        gates_t = gates_t.float()
        dBu_t = ((delta * x_branch).unsqueeze(-1)
                 * B_contracted.unsqueeze(1)).float()  # (B, d_inner, n)

        if state is None:
            h = torch.zeros(B, config.d_inner, n, device=x_t.device, dtype=torch.float32)
            dBu_prev = torch.zeros_like(dBu_t)
        else:
            h, dBu_prev = state
            h = h.float()
            dBu_prev = dBu_prev.float()

        tokens_t = 0.5 * dBu_t + 0.5 * gates_t * dBu_prev
        h = gates_t * h + tokens_t                     # (B, d_inner, n)

        C_contracted = C_mat.sum(dim=-1)               # (B, n)
        y = torch.einsum('bdn,bn->bd', h, C_contracted.float())  # (B, d_inner)
        y = y + x_branch * self.D

        z = F.silu(z)
        out = self.out_proj(y * z)
        return out, (h, dBu_t)


class Mamba(nn.Module):
    """
    Mamba-3 backbone: embedding + N layers of Mamba3Block + final norm.
    """

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.grad_checkpoint = getattr(config, "grad_checkpoint", False)

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "mixer": Mamba3Block(config),
                "norm": RMSNorm(config.d_model),
            })
            for _ in range(config.n_layer)
        ])
        self.norm_f = RMSNorm(config.d_model)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            scale = getattr(module, "_residual_scale", None)
            if scale is not None:
                module.weight.data.mul_(scale)   # depth-scaled residual projection
            if module.bias is not None:
                if not getattr(module.bias, "_no_reinit", False):
                    nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, input_embeds=None):
        """
        Args:
            input_ids:    (B, L) token indices (ignored if input_embeds given)
            input_embeds: (B, L, d_model) optional precomputed embeddings
        Returns:
            (B, L, d_model) hidden states
        """
        x = input_embeds if input_embeds is not None else self.embedding(input_ids)

        for layer in self.layers:
            mixer, norm = layer["mixer"], layer["norm"]
            if self.grad_checkpoint and self.training and x.requires_grad:
                # Recompute the (memory-heavy) mixer in the backward pass.
                x = x + torch.utils.checkpoint.checkpoint(
                    lambda inp, m=mixer, nm=norm: m(nm(inp)),
                    x, use_reentrant=False,
                )
            else:
                x = x + mixer(norm(x))

        x = self.norm_f(x)
        return x

    def init_cache(self, batch_size, device):
        """Create an empty per-layer SSM cache."""
        return [None] * len(self.layers)

    def step(self, token_id=None, cache=None, input_embed=None, apply_final_norm=True):
        """
        Process one token, returning its hidden state and the updated cache.

        Requires a causal model (config.bidirectional=False); a bidirectional scan
        has no valid left-to-right recurrence.

        Args:
            token_id:    (B,) or (B,1) token indices (ignored if input_embed given)
            cache:       list of per-layer states (from a previous step) or None
            input_embed: (B, d_model) optional precomputed token embedding
            apply_final_norm: apply norm_f to the returned hidden state
        Returns:
            hidden:    (B, d_model)
            new_cache: updated per-layer state list
        """
        assert not self.config.bidirectional, "step() requires a causal model"
        if input_embed is not None:
            x = input_embed
        else:
            if token_id.dim() == 2:
                token_id = token_id.squeeze(1)
            x = self.embedding(token_id)               # (B, d_model)

        if cache is None:
            cache = [None] * len(self.layers)

        new_cache = []
        for i, layer in enumerate(self.layers):
            residual = x
            normed = layer["norm"](x)
            delta, new_state = layer["mixer"].step(normed, cache[i])
            x = residual + delta
            new_cache.append(new_state)

        if apply_final_norm:
            x = self.norm_f(x)
        return x, new_cache

    def prime_cache(self, input_ids):
        """
        Run the full parallel forward once to warm an SSM cache, then return
        (final_hidden, cache) so subsequent moves extend via O(1) step().

        Entry point for MCTS / line evaluation: encode the board once (parallel
        scan over ~76 tokens), then step through candidate moves.
        """
        assert not self.config.bidirectional, "prime_cache() requires a causal model"
        cur = self.embedding(input_ids)                # (B, L, d_model)
        cache = []
        for layer in self.layers:
            normed = layer["norm"](cur)
            mixed, state = layer["mixer"].forward_with_state(normed)
            cur = cur + mixed
            cache.append(state)
        final = self.norm_f(cur[:, -1, :])
        return final, cache

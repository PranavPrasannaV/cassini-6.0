# Cassini

Cassini is a UCI chess engine for NVIDIA GPUs. It runs a PUCT tree search in Rust guided by a
190.8M-parameter transformer that evaluates positions. Earlier versions were called ChessMamba and
used Mamba state-space layers; some identifiers in the code still carry that name (`MambaGM`, the
`CM_*` environment variables).

Current version: **Cassini 6.4** (network `v8p4c`, search preset `v14f1`, Rust core v12).

## Changes in 6.4

- **Network (`v8p4c`, 190.8M parameters):** 15-layer all-attention transformer (width 1024, 32 heads)
  with smolgen + learned line-of-sight geometry bias (`--los-bias`), QK-Norm, non-linear attention
  (`--nla`), 8-ply board history and repetition embeddings (`--hist-k 8`), spatial WDL value head,
  trained with Muon + WSD (`v7`, 1M steps) followed by a single-hop fine-tune mixing Lc0 data with
  1600-simulation self-play / reanalysed search targets (`gm/reanalyse_v8.py`).
- **Pruned inference and Windows PTX kernels (`gm/fast_v7.py`, `gm/cmkern_v7.py`, `gm/cmkern_v7.ptx`):**
  inference computes only the trunk, policy head and WDL head. On Windows (where Triton is not
  available), six precompiled PTX kernels fuse RMSNorm, residual Add+RMSNorm, QKV+QK-Norm+SiLU,
  3-way attention bias addition, SwiGLU, and Smolgen LayerNorm+SiLU inside CUDA graphs via the CUDA
  driver API (`nvcuda.dll`), with no C++ compiler or Triton dependency.
- **Precision (`fp16acc`):** default on Ampere and newer GPUs (RTX 30xx/40xx/50xx, A100, H100). On
  A100 (`B=64`), `fp16acc` runs at 5,818.7 evals/s (`q_mae` 0.00025 vs fp32) against 5,555.7 evals/s
  (`q_mae` 0.00073) for `bf16`, and uses twice the tensor-core throughput on GeForce RTX cards.
- **Rust core and search (`gm/core_rs`, `gm/puct_rs.py`):** 1,000,000-entry Rust-resident evaluation
  cache (`NnCache`, `CM_RUST_CACHE=1`), MCTS-Solver exact mate and Syzygy bound propagation
  (`--proven`), smooth live dynamic draw contempt (`0.00,0.25,-0.15,0.15`), Stockfish repetition
  rule (`--rep 2`), FPU leaf init (`--leaf wdl --q0 fpu --fpu 0.33`), opponent policy flattening
  (`--popp 1.5`), and smart-stop Clock v2 (`--togo 7 --smart 1.33 --ext-dis 0.05 --ext-drop 0.08`).
- **Live speed profile (`gm/bench_speed_v14.py` on A100, 25 positions, 2,684 batches, mean batch
  62.94):** 96.73% GPU time, 3.27% host time (1.8% selection, 0.6% expansion), 0.3% batch padding
  waste. Inside the compiled `B=64` forward pass (11.21 ms): 69.6% cuBLAS GEMMs, 17.7% FlashAttention
  SDPA, 12.7% fused elementwise ops. Peak VRAM usage is under 1.2 GB.

## Strength

All matches below were played against Stockfish 19 (1 thread, 256 MB hash, 5-man Syzygy) at
120 s + 1 s per game from the balanced `8moves_v3` opening book (each opening played with both
colours, 0 forfeits):

| Version & Hardware | Games | Score | Win% | Elo vs SF19 | Notes |
|---|---|---|---|---|---|
| **Cassini 6.4 (`v8p4c`) — 1x H100** | 160 | `+0 =159 -1` | 49.69% | **-2.2** | `chunks 20-35`, `v11s10h` |
| **Cassini 6.4 (`v8p4c`) — 1x A100** | 400 | `+2 =382 -16` | 48.25% | **-12.2** | `chunks 20-59`, `v11s10`, ~5,048 evals/s, SF19 1.095M nps |
| **Cassini 6.4 (`v8p4c`) — RTX 4080 emu** | 200 | `+0 =183 -17` | 45.75% | **-29.6** | `v14f1` (`fp16acc`) scaled to RTX 4080 speed |
| Cassini 6.3 (`v6`) — 1x H100 (release) | 160 | `+0 =148 -12` | 46.25% | -26.1 | `v6/ema1200000`, no `torch.compile` |
| Cassini 6.3 (`v6`) — 1x H100 (compiled) | 160 | `+0 =152 -8` | 47.50% | -17.4 | `v6/ema1200000`, `torch.compile` |
| Cassini 6.1 (`v6`) — 1x A100 | 80 | `+0 =74 -6` | 46.25% | -26.1 | `v6/ema1200000` |
| Cassini 6.0 (`v6`) — 1x H100 (compiled) | 160 | `+0 =146 -14` | 45.63% | -30.5 | `v6/ema1200000` |

On the same 120 openings, moving `v8p4c` from 1x A100 to 1x H100 gained +14.5 Elo (95% interval +2.0
to +27.0). Inside our search on A100, `v8p4c` scores within noise of Lc0's BT4 network (-1.7 Elo,
95% interval -15.0 to +11.5).

The network was trained on standard chess only and plays Chess960 significantly weaker. Strength scales
with GPU throughput; slower GPUs search fewer nodes per move.

## How it works

- **Evaluator (`gm/model.py`, `gm/fast_v7.py`):** 15-layer, 1024-wide, 32-head transformer over the
  64 squares with smolgen attention bias, line-of-sight geometry bias, QK-Norm, NLA, 8-ply history,
  and repetition encoding. Board inputs are oriented from the side to move's perspective. Inference
  uses `PrunedFastV7` (trunk + policy + WDL head).
- **Search (`gm/puct_rs.py`, `gm/mars_tree.py`, `gm/core_rs`):** PUCT over a Rust tree (`gmcore`,
  built on `shakmaty` and `shakmaty-syzygy`). Leaves are batched 64 at a time into CUDA graphs, backed
  by a 1M-entry Rust `NnCache`, tree reuse across moves, MCTS-Solver exact bound propagation, in-tree
  5-man Syzygy probing, live dynamic draw contempt, opponent policy flattening, and smart-stop time
  management.
- **Training data:** the `v8p4c` network builds on Leela Chess Zero's open training data and our own
  search-reanalysed self-play:
  - `v7` base: trained from scratch for 1,000,000 steps (batch 2048) on ~614M positions from Lc0's
    800-node self-play packs (`e1s`, `e2x`, `test91`; `gm/data/lc0_v7_build.py`, `gm/data/lc7_merge.py`);
  - `v8p4c`: single-hop fine-tune from `v7` combining Lc0 data with 1600-simulation self-play /
    reanalysed search games (`gm/reanalyse_v8.py`, `gm/data/pack_sp_v8.py`).

  Stockfish was only used as an opponent for evaluation, never for training targets.

## Layout

```
gm/                      current engine
  model.py               evaluator architecture (MambaGM / v7-v8 transformer)
  fast_v7.py             pruned inference forward (bf16 / fp16acc / PTX / fp8)
  cmkern_v7.py           fused inference kernels for v7/v8 (CUDA C -> PTX via driver API)
  cmkern_v7.ptx          precompiled PTX kernels for Windows RTX / CUDA GPUs
  train.py               DDP training (Muon / AdamW, WSD / cosine, EMA, resumable)
  loader.py, targets.py  training data loading and target construction
  puct_rs.py             PUCT search used by the release
  eval_graph.py          CUDA-graphed batched evaluator
  mars_tree.py, mars_gm.py   tree wrapper, clock, and UCI loop helpers
  reanalyse_v8.py        1600-sim search reanalysis / self-play data generator
  bench_speed_v14.py     live search GPU/host profiler and precision benchmark
  core_rs/               Rust tree, NnCache, MCTS-Solver, and rules core (gmcore)
  data/                  dataset builders (Lc0 packs, self-play packing, ChessBench, TB)
  release/               Cassini 6.4 UCI front end (cassini.py), weight export, Windows launcher,
                         package builder, and self-test
  play/                  browser interface for playing against the engine
  test_*.py              unit and regression tests
engine/                  earlier Mamba-3 / MARS generation
```

## Running from source

Tested with Python 3.12, PyTorch >= 2.7 (CUDA build for GPU), python-chess 1.11.2, NumPy, and Rust
1.83+.

1. Install Python dependencies (pick the PyTorch build matching your CUDA driver):

   ```bash
   pip install -r requirements.txt
   ```

2. Build and install the Rust core:

   ```bash
   pip install maturin
   cd gm/core_rs && maturin build --release -o dist && pip install dist/gmcore-*.whl
   ```

3. Place the release weights at `gm/release/weights/cassini-6.4.pt` (386.6 MB, tensors-only
   `weights_only=True`, not committed to git; ships with the release), or set the `WeightsFile` UCI
   option. To export from a full training checkpoint:

   ```bash
   python gm/release/export_weights.py --ckpt path/to/ema0017000.pt --out gm/release/weights/cassini-6.4.pt
   ```

4. Run the UCI engine or self-test:

   ```bash
   python gm/release/cassini.py
   python gm/release/pkg/selftest.py
   ```

UCI options: `WeightsFile`, `SyzygyPath`, `Device`, `MoveOverhead`, `CUDAGraphs`, `Compile`,
`UCI_Chess960`, `Precision`, `FusedKernels`, and `ContemptMode`. `Precision` defaults to `fp16acc` on
Ampere and newer GPUs and `fp16` on Turing. `FusedKernels` (default on) loads `gm/cmkern_v7.ptx` and
verifies all six kernels against PyTorch at start-up. `ContemptMode` defaults to `dynamic`
(`0.00,0.25,-0.15,0.15`); set to `off` for neutral draw scoring (0.0).

## Desktop package

`gm/release/build_release.py` assembles a standalone desktop folder containing `cassini.py`,
`cassini.exe` (Rust job-object launcher in `gm/release/launcher`), `cassini.bat`, `src/` (including
`gm/cmkern_v7.ptx` and `core_rs`), `weights/cassini-6.4.pt`, `wheels/gmcore-*.whl`, `selftest.py`,
`selftest.bat`, and `MANIFEST.json` with SHA-256 hashes.

## Credits and licences

- Contains information from the Leela Chess Zero training data
  (https://storage.lczero.org/files/training_data/), made available under the Open Database License
  (ODbL 1.0).
- Earlier v6 work used positions from DeepMind's ChessBench dataset (Ruoss et al., "Amortized Planning
  with Large-Scale Transformers: A Case Study on Chess", NeurIPS 2024; CC-BY 4.0, with portions CC0
  from lichess.org), relabelled with Lc0 BT4-1024x15x32h-swa-6147500-policytune-332.
- Thanks to the Leela Chess Zero project, DeepMind, Lichess, Niklas Fiekas (`python-chess`,
  `shakmaty`, `shakmaty-syzygy`), the PyTorch developers, and Stockfish.

Cassini is free software under the GNU General Public License, version 3 or (at your option) any later
version. See `LICENSE`.

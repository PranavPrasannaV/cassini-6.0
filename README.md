# Cassini

Cassini is a UCI chess engine for NVIDIA GPUs. It runs a PUCT tree search guided by a 188M-parameter
transformer that evaluates positions. Earlier versions were called ChessMamba and used Mamba state-space
layers. Some identifiers in the code still carry that name (the `ChessMamba` class, `MambaGM`, the
`CM_*` environment variables). Version 6.0 was first published as Saturn 6.0 and renamed, since another
engine already has that name.

Current version: **Cassini 6.2** (network v6, training step 1,200,000). 6.2 runs 6.1's network, search
settings and speed with a new clock and a bounded start-up handshake. A timed move now stops on time
alone, uses the whole increment and runs to 97% of the time set for the move; in a simulation of an RTX
4080 laptop GPU (run on an A100, with the engine's time scaled to that card's measured speed), this
scored about +6.9 Elo against 6.1's clock over 200 games at equal time (95% interval +0.2 to +13.7).
`readyok` now comes after at most 5 seconds, even if the network is still loading.

6.1 runs the same network and search as 6.0 and evaluates the network faster: float16 with float16
accumulation on Ampere and newer GPUs, and fused GPU kernels (`gm/cmkern.py`) for the network's
elementwise steps. On an A100 one evaluation call of 64 positions takes 9.5 ms against 15.0 ms in 6.0.
In the same simulation, 6.1 scored +9 =89 -2 against 6.0 in 100 games at equal time (about +24 Elo, 95%
interval +5 to +44).

## Strength

Cassini 6.1 (the same network as 6.2) played Stockfish 19 (1 thread, 256 MB hash, 5-man Syzygy) at 120 s
+ 1 s per game, from 40 openings of an 8-move book, each played with both colours:

- on one NVIDIA A100: 80 games, +0 =74 -6, about 26 Elo below Stockfish (95% interval -46 to -6);
- on one NVIDIA H100: 80 games, +0 =69 -11, about 48 Elo below Stockfish (95% interval -75 to -22).

The two intervals overlap, and Stockfish ran on different CPUs in the two sets. Cassini 6.0, using
torch.compile (not available on Windows), scored +0 =146 -14 over 160 games on one H100 (45.6%, about 30
Elo below Stockfish, 95% interval -46 to -15). These are not CCRL conditions, so none of this is a rating
estimate. The network was trained on standard chess only, and it is weak at Chess960 (+0 =2 -8 in 10 test
games against the same Stockfish at 40 moves in 120 s).

## How it works

- **Evaluator** (`gm/model.py`): a transformer over the 64 squares with 15 layers, width 1024 and 32
  heads. It has a learned attention bias in the style of Lc0's smolgen. The board is input from the
  side to move's point of view. The outputs are a policy over legal moves, a per-move action value
  (Q), a win/draw/loss value and moves left.
- **Search** (`gm/puct_rs.py`, `gm/mars_tree.py`): PUCT over a tree kept in Rust (`gm/core_rs`,
  Python module `gmcore`, built on shakmaty). Leaves are evaluated 64 at a time inside CUDA graphs.
  The search also uses tree reuse between moves, a 300k-position evaluation cache, Syzygy probing at
  the root and a time manager tuned on games.
- **Training data**: the v6 network is a distillation of Leela Chess Zero. It makes no claim to have
  learned chess on its own:
  - about 520M positions from DeepMind's ChessBench, relabelled with the policy, per-move values and
    W/D/L of the Lc0 network BT4-1024x15x32h-swa-6147500-policytune-332 (`gm/data/bt4_label.py`);
  - from step 252,000 on, a quarter of every batch from Lc0's 2026 self-play training data
    (`gm/data/lc0_v6.py`, `gm/data/lc0_v7_build.py`), with their visit distributions, values and
    game results as targets.

  Stockfish was only used as an opponent for testing, never for training targets.

## Layout

```
gm/                  the current engine
  model.py           evaluator
  train.py           training (DDP, bf16, resumable); see --help
  loader.py, targets.py   training data loading and targets
  puct_rs.py         the PUCT search used by the release
  mars_tree.py, mars_gm.py, mars_wm.py, world_model.py   tree search with a learned world model (experimental)
  eval_graph.py      CUDA-graphed batched evaluator
  cmkern.py          fused inference kernels (CUDA C compiled to PTX, loaded through the CUDA driver);
                     cmkern.ptx is the prebuilt PTX
  core_rs/           Rust tree and rules core (gmcore)
  core_rs_next/      development version of the Rust core
  data/              dataset builders: ChessBench map/reduce, BT4 labelling, Lc0 chunk conversion,
                     tablebase endgames
  release/           UCI front end (cassini.py), Windows launcher, package build and checks
  play/              play against the engine in a browser
  frozen_v6/         the model code as it was when v6 was trained
  test_*.py          tests; the remaining scripts are benchmarks and diagnostics
engine/              the earlier generation: Mamba evaluator, MCTS and the MARS search, self-play,
                     training and data conversion
```

## Running from source

Tested with Python 3.12, PyTorch 2.14.1 (CUDA 13.0), python-chess 1.11.2, NumPy 2.5 and einops 0.8.1.

1. Install the Python dependencies (pick the PyTorch build that matches your CUDA driver):

   ```bash
   pip install -r requirements.txt
   ```

2. Build and install the Rust core (needs a Rust toolchain):

   ```bash
   pip install maturin
   cd gm/core_rs && maturin build --release -o dist && pip install dist/gmcore-*.whl
   ```

3. Put the network at `gm/release/weights/cassini-v6-1200000.pt`, or set the `WeightsFile` UCI option.
   The weights are not in this repository (380 MB). They ship with the release package.

4. Run the engine and point your GUI at it:

   ```bash
   python gm/release/cassini.py
   ```

UCI options: `WeightsFile`, `SyzygyPath`, `Device`, `MoveOverhead`, `CUDAGraphs`, `Compile`,
`UCI_Chess960`, `Precision` and `FusedKernels`. `Precision` defaults to fp16acc (float16 with float16
accumulation) on Ampere and newer and fp16 on older cards. `FusedKernels` (default on) uses
`gm/cmkern.py`'s kernels, which are checked against PyTorch's results at start-up and turned off
if anything differs. `gm/release/pkg/README.txt` describes each option and the Windows package.

## Windows package

`gm/release/relbuild.sh` builds a self-contained Windows folder. It holds an embedded Python with
PyTorch, the gmcore wheel, the weights, `cassini.exe` (a small Rust launcher, `gm/release/launcher`), a
self-test and the full source. `gm/release/build_release.py` assembles the folder, and
`gm/release/verify_archive.py` checks a built archive against its manifest.

## Credits and licences

- Contains information from the Leela Chess Zero training data
  (https://storage.lczero.org/files/training_data/), made available under the Open Database License
  (ODbL 1.0).
- Positions from DeepMind's ChessBench dataset (Ruoss et al., "Amortized Planning with Large-Scale
  Transformers: A Case Study on Chess", NeurIPS 2024; CC-BY 4.0, with portions CC0 from lichess.org).
  The positions were relabelled for this project as described above.
- Training targets distilled from the Leela Chess Zero network
  BT4-1024x15x32h-swa-6147500-policytune-332 (https://lczero.org).
- Thanks to the Leela Chess Zero project, DeepMind, Lichess, Niklas Fiekas (python-chess, shakmaty,
  shakmaty-syzygy), the PyTorch developers, and Stockfish.

Cassini is free software under the GNU General Public License, version 3 or (at your option) any later
version. See `LICENSE`.

Cassini 6.4
===========

A UCI chess engine for NVIDIA GPUs: Monte-Carlo tree search (PUCT) in Rust guided by a
190.8-million-parameter transformer (15 layers, width 1024, 32 attention heads over the 64 squares,
smolgen + line-of-sight geometry bias, QK-Norm, NLA, 8-ply history, WDL value head).

  Version      6.4 (network v8p4c, search preset v14f1, Rust core v12)
  Author       pranavprasannav
  Licence      GPL-3.0-or-later (complete source code in src\)


Requirements
------------
- Windows 10 or 11 (64-bit) or Linux / WSL2 (64-bit).
- An NVIDIA GPU of the Turing generation or newer (RTX 20xx / GTX 16xx and later; RTX 30xx/40xx/50xx,
  RTX A-series, A100, or H100 recommended).
  - VRAM: under 1.2 GB with pruned float16 forward and CUDA graphs.
  - On Ampere or newer (RTX 30xx/40xx/50xx, A100, H100), Precision=auto runs float16 with float16
    matrix accumulation (fp16acc), which GeForce cards execute at twice the fp32-accumulate rate.
  - On Windows, precompiled PTX fused kernels (src\gm\cmkern_v7.ptx) run via nvcuda.dll inside CUDA
    graphs with no Triton or C++ compiler required.
- Python 3.10-3.12 with PyTorch >= 2.7 (CUDA build), NumPy, python-chess, and the included Rust wheel:
    pip install torch --index-url https://download.pytorch.org/whl/cu128
    pip install numpy python-chess wheels\gmcore-0.1.0-cp310-abi3-win_amd64.whl
  (Or place a private embedded Python runtime in python\ next to cassini.exe.)
- Without a CUDA GPU the engine falls back to CPU (useful for self-testing, too slow for games).


Quick start
-----------
1. Install the dependencies above (or drop an embedded Python CUDA runtime into python\).
2. Run selftest.bat (or `python selftest.py`) and check that it ends with "SELFTEST PASSED".
3. Add cassini.bat (or cassini.exe if using a bundled python\ directory) as a UCI engine in Cute
   Chess, Banksia, Arena, En Croissant, or fastchess.

"uciok" returns immediately. The network loads and warms up at the first "isready" (answering
"readyok" within 5 seconds even if loading is still in progress; the first "go" waits for it).


UCI options
-----------
  WeightsFile    Network file. Default: weights\cassini-6.4.pt (386.6 MB, weights_only=True).
  SyzygyPath     Syzygy tablebase directory (or ;-separated list). Enables root and 5-man in-tree
                 exact WDL probing.
  Device         auto (first CUDA GPU, else CPU), cuda, cuda:1, ..., cpu.
  MoveOverhead   Milliseconds subtracted from the move clock (default 0).
  CUDAGraphs     true (default). Set false only if the GPU driver rejects CUDA graphs.
  Compile        false (default on Windows; set true on Linux/WSL2 with Triton for torch.compile).
  UCI_Chess960   false (default). Enables Chess960 / FRC castling.
  Precision      auto (fp16acc on Ampere+, fp16 on Turing), fp16acc, bf16, or fp16.
  FusedKernels   true (default). Loads precompiled cmkern_v7.ptx kernels and verifies them against
                 PyTorch at start-up.
  ContemptMode   dynamic (default: smooth live draw contempt 0.00,0.25,-0.15,0.15) or off (0.0).

Hash, Threads and Ponder are ignored. Search runs on one CPU thread plus the GPU with a fixed
1,000,000-position Rust evaluation cache. Please play with pondering off.


Strength
--------
Measured against Stockfish 19 (1 thread, 256 MB hash, 5-man Syzygy) at 120 s + 1 s per game from the
balanced 8moves_v3 opening book (each opening played with reversed colours, 0 forfeits):

  1x H100 (160 games, chunks 20-35):        +0 =159 -1  (49.69%,  -2.2 Elo)
  1x A100 (400 games, chunks 20-59):        +2 =382 -16 (48.25%, -12.2 Elo)
  RTX 4080 emulation (200 games, v14f1):    +0 =183 -17 (45.75%, -29.6 Elo)

Live search profile on A100: 96.73% GPU busy, 3.27% host overhead, 0.3% batch padding waste.
The network was trained on standard chess only and plays Chess960 significantly weaker.


Changes since 6.3
-----------------
- Upgraded evaluator to v8p4c (190.8M): 8-ply board history, repetition embeddings, line-of-sight
  geometry bias, QK-Norm, NLA, Muon + WSD training on ~614M Lc0 positions, and 1600-sim self-play
  fine-tuning.
- Added PrunedFastV7 and precompiled cmkern_v7.ptx fused CUDA kernels for Windows RTX GPUs.
- Upgraded Rust core to v12: 1M-entry Rust NnCache, MCTS-Solver exact proven bounds, smooth live
  dynamic draw contempt, Stockfish repetition rule, and smart-stop Clock v2 (togo=7).

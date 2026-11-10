Cassini 6.3
==========

A UCI chess engine for NVIDIA GPUs: Monte-Carlo tree search (PUCT) guided by a 188-million-parameter
neural network, a transformer (15 layers, width 1024, 32 attention heads over the 64 squares). Earlier
versions of the engine were called ChessMamba and used Mamba state-space layers.

  Version      6.3 (network v6, training step 1,200,000; the same network as 6.0 to 6.2)
  Author       pranavprasannav
  Licence      GPL-3.0-or-later (COPYING.txt; the complete source code is in src\)


Requirements
------------
- Windows 10 or 11, 64-bit.
- An NVIDIA GPU of the Turing generation or newer: GeForce RTX 20xx / GTX 16xx and later, or a data-centre
  card such as the T4, A100 or H100. The bundled PyTorch has no code for older cards (GTX 10xx and before).
  On Ampere or newer (RTX 30xx / 40xx / 50xx, RTX A-series, A100, H100) the network runs in float16 with
  float16 matrix accumulation (Precision fp16acc, new in 6.1), which GeForce cards compute at twice the
  rate of 32-bit accumulation. Turing cards run it in float16 with 32-bit accumulation. Both were checked
  against bfloat16 (the precision of 6.0 and of the published results) on an A100: nothing overflows and
  both are closer to full 32-bit precision than bfloat16 is. float16 has not been run on a Turing card
  itself.
- NVIDIA driver 580 or newer. The bundled PyTorch is built for CUDA 13.0, and its CUDA libraries are
  included, so no CUDA toolkit is needed.
- The Microsoft Visual C++ 2015-2022 Redistributable (x64). Most PCs already have it:
  https://aka.ms/vs/17/release/vc_redist.x64.exe
- About 4 GB of free GPU memory (the peak in our test games was 4,050 MiB) and 5 GB of disk.
Without a CUDA GPU the engine falls back to the CPU. That path works, but it is far too slow for games.


Quick start
-----------
1. Unzip the folder anywhere. A path with only ASCII characters is safest.
2. Run selftest.bat. It starts the engine as a GUI would and prints the GPU it found, the start-up time
   and a few moves. It ends with "SELFTEST PASSED".
3. In your GUI (Cute Chess, Banksia, Arena, fastchess, ...) add cassini.exe as a UCI engine.

"uciok" comes at once. The network loads and warms up at the first "isready". That took about 5 seconds
on an A100 under Linux. The first start after unzipping can take longer while Windows caches the files,
so "readyok" comes after at most 5 seconds even if the load is still going. A "go" sent before the load
ends waits for it, and that wait counts against the move's time.


UCI options
-----------
  WeightsFile    The network file. Default: weights\cassini-v6-1200000.pt
  SyzygyPath     A Syzygy tablebase directory, or a ;-separated list (the first existing directory is
                 used). With 5 pieces or fewer on the board, the root move comes from the tables.
                 New in 6.3: positions inside the search with 5 pieces or fewer are also scored
                 from the tables (see Changes in 6.3).
  Device         auto (default: the first CUDA GPU, else the CPU), cuda, cuda:1, ..., cpu
  MoveOverhead   Milliseconds subtracted from the clock on every move, for GUI or network lag. Default 0;
                 the engine already keeps 0.15 s in reserve on every move.
  CUDAGraphs     true (default). Set it to false only if the GPU driver rejects CUDA graphs.
  Compile        false (default). torch.compile needs Triton, which Windows does not have.
  UCI_Chess960   Chess960 / FRC castling. Castling is then sent and read as the king moving onto its own
                 rook's square, as the UCI convention for Chess960 requires.
  Precision      auto (default): fp16acc (float16 with float16 accumulation) on Ampere or newer GPUs, and
                 fp16 on older GPUs (Turing). bf16 (6.0's default, the precision of the published
                 results), fp16 or fp16acc forces one.
  FusedKernels   true (default, new in 6.1): the engine's own fused GPU kernels for the network's
                 elementwise steps. They are checked against PyTorch's results when the engine starts and
                 turned off automatically if anything differs or fails to load (the start-up info line
                 says "fused kernels on" or "off"). false turns them off.
Hash, Threads and Ponder are not used. The search runs on one CPU thread plus the GPU, and its memory is
fixed (an evaluation cache of 300,000 positions). Changes to WeightsFile, Device, SyzygyPath, CUDAGraphs,
Compile, Precision or FusedKernels after the first "isready" are ignored until the engine is restarted.

Supported: go wtime / btime / winc / binc / movestogo, go movetime, go nodes, go infinite, stop, and isready
during a search. "go ponder" is treated as an infinite search until stop or ponderhit, so please play with
pondering off. The "nodes" in the info lines count network evaluations. Scores are centipawns derived
from the network's value; a root move from the Syzygy tables reports the table's verdict (cp 20000 for a
win, -20000 for a loss, 0 for a draw).


Strength
--------
Measured with this release's own code and network on one NVIDIA H100 in the cloud (the Linux build of
the same files, which like this package runs without torch.compile), against Stockfish 19 (1 thread,
256 MB hash, 5-man Syzygy; about 1.49 million nodes per second in its bench on that machine) at
120 s + 1 s per game, standard chess, 80 openings from an 8-move book, each played with colours
reversed: 160 games, +0 =148 -12 (46.3%), about 26 Elo below that Stockfish (95% interval
-40 to -12). The engine evaluated about 7,000 to 8,100 positions per second there. The research build of
the same engine (Linux, with torch.compile, about 10% more positions per second) scored +0 =152 -8 on
the same 160 games, about 17 Elo below Stockfish (95% interval -29 to -6). The two results are not
significantly different; the figure above is the one measured with this release's own code.

Rating estimate: Stockfish 19 on one CPU is rated 3792 on CCRL's Blitz list (November 2026). Adding the
result above puts Cassini 6.3 at about 3766 on that scale (95% interval 3752 to 3780). This rests on games
against one opponent under conditions that are not CCRL's (other hardware, time control and openings),
so it is an estimate, not a CCRL rating.

Chess960 works, but the engine is weaker at it: the network was trained on standard chess only (10 test
games against the same Stockfish on an A100: +0 =4 -6).

Strength depends on the GPU: the engine searches in proportion to the network evaluations the card
delivers per second. A slower card searches less and plays weaker; by how much has not been measured.


Changes in 6.3
--------------
The network, the speed and the clock are 6.2's. The search changes in three ways, all on by default:
- Draw value: a draw the search finds (repetition, stalemate, the 50-move rule, or a tablebase draw) is
  worth +0.15 to the engine on the -1 to +1 value scale instead of 0, so it steers into draws. This was
  tuned against Stockfish 19, which is stronger than the engine; against weaker opponents it may give
  away wins.
- Syzygy in the search: with a SyzygyPath, positions in the tree with 5 pieces or fewer and no castling
  rights are scored from the tables' win/draw/loss instead of by the network, right after a capture or
  pawn move, where the tables' verdict is exact. A win or loss that the 50-move rule turns into a draw
  counts as a draw.
- The opponent's moves: at the opponent's turns in the tree the network's move probabilities are
  flattened (each raised to the power 1/1.5, then rescaled to sum to 1), so the search looks at more of
  the opponent's replies.
In paired games against Stockfish 19 at 120 s + 1 s (the same openings and colours for both versions),
the three together scored about +14 Elo over 6.2's search on an A100 over 400 games (95% interval +2 to
+26) and +13 on an H100 over 160 games (95% interval -3 to +29). Those games ran the research build
(Linux, with torch.compile). To play with 6.2's search, set the environment variables CM_CONTEMPT=0,
CM_POPP=1 and CM_TB_TREE=0 before starting the engine.


Changes in 6.2
--------------
The network, the search settings and the speed are 6.1's. Two changes:
- Clock: a timed move now stops on time alone, uses the whole increment, and runs to 97% of the time set
  for the move. In a simulation of an RTX 4080 laptop GPU (run on an A100, with the engine's time scaled to
  that card's measured speed), this scored about +6.9 Elo against 6.1's clock over 200 games at equal time
  (95% interval +0.2 to +13.7). It has not yet been timed on a GeForce card itself.
- Start-up: "readyok" no longer waits for the whole network load (see Quick start), so a GUI's start-up
  timeout should not end the engine during a slow first load.


Changes in 6.1
--------------
The network and the search are 6.0's. 6.1 evaluates the network faster: float16 with float16 accumulation
on Ampere or newer GPUs (Precision auto) and fused GPU kernels (FusedKernels). On an A100 one evaluation
call of 64 positions takes 9.5 ms against 15.0 ms in 6.0, 1.57 times as fast, with the same move chosen
for 99.8% of positions by the policy and 98.6% by the move values. In a simulation of an RTX 4080 laptop
GPU (run on an A100, with each engine's time scaled to that card's measured speed), 6.1 scored +9 =89 -2
against 6.0 in 100 games at equal time (about +24 Elo, 95% interval +5 to +44). It has not yet been timed
on a GeForce card itself.


How it was made
---------------
- Network: trained from scratch for 1.2 million steps of 1,024 positions (about 1.23 billion samples).
  It is a distillation of Leela Chess Zero's work, and makes no claim to have learned chess
  independently:
    * about 520 million positions from DeepMind's ChessBench dataset (positions from Lichess games),
      relabelled with the policy, per-move values and win/draw/loss outputs of the Lc0 network
      BT4-1024x15x32h-swa-6147500-policytune-332;
    * from step 252,000 on, 25% of every batch from the Lc0 project's 2026 training data
      (k2hybrid-bt4tf13g-v7op1 and cleanvisits-bt4tf13g-v7op1: about 198 million positions of BT4
      self-play at 800 visits), with their visit distributions, values and game results as targets.
  The network's architecture follows BT4's shape (15 layers, width 1024, 32 heads, an attention bias in
  the style of Lc0's "smolgen"). No Stockfish evaluations were used as training targets. Stockfish was used
  only as an opponent, to measure the engine.
- Search: the author's own PUCT implementation (a Rust search tree with batched GPU evaluation, tree reuse
  between moves, an evaluation cache, Syzygy at the root and in the tree, a draw value, flattened
  opponent priors, a time manager tuned on games).
- Data credits and licences:
    * Contains information from the Leela Chess Zero training data
      (https://storage.lczero.org/files/training_data/), made available under the Open Database
      License (ODbL 1.0).
    * Positions from DeepMind's ChessBench dataset (Ruoss et al., "Amortized Planning with Large-Scale
      Transformers: A Case Study on Chess", NeurIPS 2024; CC-BY 4.0, with portions CC0 from
      lichess.org). The positions were relabelled for this project as described above.
    * Training targets distilled from the Leela Chess Zero network
      BT4-1024x15x32h-swa-6147500-policytune-332 (https://lczero.org).
- Thanks to the Leela Chess Zero project, DeepMind, Lichess, Niklas Fiekas (python-chess, shakmaty,
  shakmaty-syzygy), the PyTorch developers, and Stockfish (used for testing).


Files
-----
  cassini.exe             the engine: a launcher that runs the bundled Python with cassini.py
  cassini.py              the UCI front end
  src\                   the engine's complete source code: Python (src\gm, src\engine), the Rust core
                         (src\core_rs) and the launcher (src\launcher)
  weights\               the network
  python\                a private Python 3.12 with PyTorch, NumPy, python-chess, einops and gmcore
                         (the engine's core). Nothing is installed system-wide, and nothing is
                         downloaded at run time.
  selftest.bat           the self-test
  COPYING.txt            the GNU General Public License, version 3
  THIRD_PARTY.txt        the licences of the bundled software
  MANIFEST.json          SHA-256 of the engine's files

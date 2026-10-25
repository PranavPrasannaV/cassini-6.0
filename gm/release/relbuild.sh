#!/bin/bash
# relbuild.sh STAGE [ARGS]: build and validate the Cassini 6 release on a GPU node. Everything lands in blob
# release/v6/ (STAGE.log + STAGE.json each).
#   export            ckpt/v6/ema1200000.pt -> release/v6/chessmamba6-v6-1200000.pt (bf16 Linears, tensors only) +
#                     the bitwise evaluator check on 2,048 positions (export_weights.py)
#   identity          the release entry (as shipped: no compile) vs gm/puct_rs.py with the puctrsrctnzw flags minus
#                     compile, on 60 positions of v6's own games at 4,000 visits: same move and score expected; plus the
#                     match preset itself (compile on) for the agreement rate and the node rates of all three
#   games TC N START [frc|fp16]
#                     a fresh venv with the pinned torch (what a tester installs) + the Linux package: selftest,
#                     then N games vs Stockfish 19 (1 thread, 256 MB, 5-man Syzygy) at fastchess TC from book opening START
#                     (8moves_v3, sequential, colours reversed); time losses / illegal moves / crashes counted.
#                     frc: Chess960 instead (CCRL tests GPU engines on its FRC 40/2 list), N/2 start positions
#                     drawn with seed START, each played with colours reversed, UCI_Chess960 on both engines;
#                     fp16: standard chess with Cassini at Precision fp16 (the opt-in path for GPUs before Ampere),
#                     tag fp16_TC
#   fp16check         release/fp16_check.py in the same pinned-torch venv: fp32 / bf16 / fp16 evaluator outputs of the
#                     release weights on 2,048 positions (differences, top-move agreement, non-finite counts, the
#                     largest activation, speed) + the release entry at Precision bf16 vs fp16 on 60 positions, 4,000 nodes
#   windows           the Windows package (embeddable Python 3.12 + torch cu130 for win_amd64 + chess + numpy + the
#                     Windows gmcore wheel + cassini.exe, both built on Windows and staged in release/build/)
#                     -> release/v6/Cassini-6.0-windows.zip (+ .sha256)
set -eo pipefail
STAGE=$1; shift
U=$(cat ~/.gm_url); B=${U%%\?*}; S=${U#*\?}
R=/mnt/eval/rel; mkdir -p $R; cd $R
REL=/mnt/gmcode/gm/release
TORCH_VER=2.14.1; CHESS_VER=1.11.2; EINOPS_VER=0.8.1; PYEMB=3.12.10
LOG=$R/$STAGE.log; LOGNAME=$STAGE.log      # the games stage names its log per run (games_TAG.log)
up() { /mnt/bin/azcopy copy "$1" "$B/release/v6/$2?$S" --log-level ERROR > /dev/null; }
get() { [ -s "$2" ] || { timeout 1800 /mnt/bin/azcopy copy "$B/$1?$S" "$2.$$" --log-level ERROR > /dev/null && mv "$2.$$" "$2"; }; [ -s "$2" ]; }
finish() { rc=$?; grep -v "sig=" $LOG > $LOG.clean 2>/dev/null || true; up $LOG.clean $LOGNAME || true; exit $rc; }
trap finish EXIT
export CM_SCAN_INFER=norot CM_SCAN_BD=16 CM_SCAN_WARPS=1 CM_SCAN_STAGES=1 CM_BF16W=1
W=$R/chessmamba6-v6-1200000.pt
{
echo "relbuild $STAGE $* on $(hostname) $(date -u)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
python -c "import torch, sys; print('image python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)"
case $STAGE in
  export)
    get ckpt/v6/ema1200000.pt $R/v6_ema.pt
    python $REL/export_weights.py --ckpt $R/v6_ema.pt --out $W --check 2048 --json $R/export.json
    up $R/export.json export.json
    up $W chessmamba6-v6-1200000.pt
    sha256sum $W | tee $R/weights.sha256; up $R/weights.sha256 chessmamba6-v6-1200000.pt.sha256
    ;;
  identity)
    get ckpt/v6/ema1200000.pt $R/v6_ema.pt
    get release/v6/chessmamba6-v6-1200000.pt $W
    get "results/vs_puctrsrctnzw-v6-ema1200000_sffull_v6_s1200000_tc120-1_seq_pin/chunk20.pgn" $R/games.pgn
    get "results/vs_puctrsrctnzw-v6-ema1200000_sffull_v6_s1200000_tc120-1_seq_pin/chunk21.pgn" $R/games2.pgn
    cat $R/games2.pgn >> $R/games.pgn
    python $REL/identity.py --pgn $R/games.pgn --n 60 --ckpt $R/v6_ema.pt --weights $W --syzygy /mnt/syzygy --out $R/identity.json
    up $R/identity.json identity.json
    ;;
  games)
    TC=${1:-120+1}; N=${2:-10}; START=${3:-351}; VAR=${4:-std}; TAG=$(echo "$TC" | tr '/+' '-p')
    OPRE=""
    if [ "$VAR" = frc ]; then
      TAG=frc_$TAG
    elif [ "$VAR" = fp16 ]; then
      TAG=fp16_$TAG; OPRE="option.Precision=fp16"
    fi
    LOGNAME=games_$TAG.log
    if [ "$VAR" = frc ]; then
      python -c "import chess, random; r = random.Random($START); print(chr(10).join(chess.Board.from_chess960_pos(r.randrange(960)).epd(shredder=True) for _ in range($N // 2)))" > $R/frc_$START.epd
      echo "FRC start positions:"; cat $R/frc_$START.epd
      OPEN="-openings file=$R/frc_$START.epd format=epd order=sequential -variant fischerandom"
      O960="option.UCI_Chess960=true"
    else
      OPEN="-openings file=/mnt/books/8moves_v3.pgn format=pgn order=sequential start=$START plies=16"
      O960=""
    fi
    get release/v6/chessmamba6-v6-1200000.pt $W
    DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    CU=cu130; [ "${DRV:-0}" -ge 580 ] || CU=cu126       # cu130 needs driver >= 580 (the Windows package ships cu130)
    echo "driver $DRV -> torch $TORCH_VER+$CU"
    V=$R/venv_$CU
    if [ ! -x $V/bin/python ]; then
      python -m venv $V
      $V/bin/pip install -q --upgrade pip 2>&1 | tail -1 || true
      $V/bin/pip install -q torch==$TORCH_VER --index-url https://download.pytorch.org/whl/$CU 2>&1 | tail -2
      $V/bin/pip install -q chess==$CHESS_VER numpy einops==$EINOPS_VER 2>&1 | tail -2
      $V/bin/pip install -q --force-reinstall --no-deps /tmp/gmw/*.whl 2>&1 | tail -1
    fi
    $V/bin/python -c "import torch, chess, numpy, gmcore, einops; print('venv torch', torch.__version__, torch.version.cuda, 'gpu', torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported())"
    P=$R/pkg_linux; rm -rf $P
    python $REL/build_release.py --out $P --weights $W
    ln -sfn $V $P/python
    $V/bin/python $P/selftest.py 2>&1 | tee $R/selftest_$TAG.txt
    printf '#!/bin/bash\nexec %s -u %s/cassini.py\n' "$V/bin/python" "$P" > $R/cm6.sh; chmod +x $R/cm6.sh
    rm -f $R/games_$TAG.pgn
    # GPU memory every 20 s during the games (Cassini is the GPU's only user; Stockfish runs on the CPU)
    ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; sleep 20; done ) > $R/gpumem_$TAG.txt 2>/dev/null &
    MEMPID=$!
    # SyzygyPath on Cassini too: CCRL conditions give both engines tablebases
    /mnt/bin/fastchess -engine name=Cassini cmd=$R/cm6.sh option.SyzygyPath=/mnt/syzygy $O960 $OPRE \
        -engine name=Stockfish19 cmd=/mnt/bin/stockfish option.Threads=1 option.Hash=256 option.SyzygyPath=/mnt/syzygy $O960 \
        -each tc=$TC proto=uci \
        $OPEN \
        -rounds $((N / 2)) -games 2 -repeat -concurrency 1 -report penta=true -recover \
        -startup-ms 300000 -ucinewgame-ms 300000 -ping-ms 300000 \
        -draw movenumber=40 movecount=8 score=10 -resign movecount=4 score=1000 \
        -pgnout file=$R/games_$TAG.pgn nodes=true nps=true timeleft=true > $R/fastchess_$TAG.log 2>&1 || echo "fastchess rc $?"
    kill $MEMPID 2>/dev/null || true
    echo "GPU memory used during the games (MiB): max $(sort -n $R/gpumem_$TAG.txt | tail -1), $(wc -l < $R/gpumem_$TAG.txt) samples"
    tail -25 $R/fastchess_$TAG.log
    python $REL/game_audit.py $R/games_$TAG.pgn $R/fastchess_$TAG.log Cassini > $R/games_$TAG.json; cat $R/games_$TAG.json
    for f in games_$TAG.pgn fastchess_$TAG.log games_$TAG.json selftest_$TAG.txt; do up $R/$f $f; done
    ;;
  fp16check)
    get release/v6/chessmamba6-v6-1200000.pt $W
    DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    CU=cu130; [ "${DRV:-0}" -ge 580 ] || CU=cu126
    echo "driver $DRV -> torch $TORCH_VER+$CU"
    V=$R/venv_$CU
    if [ ! -x $V/bin/python ]; then
      python -m venv $V
      $V/bin/pip install -q --upgrade pip 2>&1 | tail -1 || true
      $V/bin/pip install -q torch==$TORCH_VER --index-url https://download.pytorch.org/whl/$CU 2>&1 | tail -2
      $V/bin/pip install -q chess==$CHESS_VER numpy einops==$EINOPS_VER 2>&1 | tail -2
      $V/bin/pip install -q --force-reinstall --no-deps /tmp/gmw/*.whl 2>&1 | tail -1
    fi
    $V/bin/python -c "import torch, chess, numpy, gmcore, einops; print('venv torch', torch.__version__, torch.version.cuda, 'gpu', torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported(), 'arch', torch.cuda.get_arch_list())"
    $V/bin/python $REL/fp16_check.py --weights $W --positions 2048 --search 60 --nodes 4000 --json $R/fp16check.json --work $R/fp16_work || echo "fp16_check rc $?"
    up $R/fp16check.json fp16check.json
    ;;
  windows)
    get release/v6/chessmamba6-v6-1200000.pt $W
    mkdir -p $R/winbuild; cd $R/winbuild
    get release/build/cassini.exe $R/winbuild/cassini.exe
    WHL=$(timeout 120 /mnt/bin/azcopy list "$B/release/build/?$S" 2>/dev/null | grep -o 'gmcore[^;]*win_amd64\.whl' | head -1)
    [ -n "$WHL" ] || { echo "no Windows gmcore wheel in release/build/"; exit 1; }
    get release/build/$WHL $R/winbuild/$WHL
    P=$R/winbuild/Cassini-6.0; rm -rf $P
    python $REL/build_release.py --out $P --weights $W --launcher $R/winbuild/cassini.exe
    [ -s python-$PYEMB-embed-amd64.zip ] || curl -sfL -o python-$PYEMB-embed-amd64.zip https://www.python.org/ftp/python/$PYEMB/python-$PYEMB-embed-amd64.zip
    mkdir -p $P/python && python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" python-$PYEMB-embed-amd64.zip $P/python
    # the embeddable distribution reads only the paths in pythonXY._pth: add site-packages (and keep the stdlib zip)
    PTH=$(ls $P/python/python*._pth | head -1)
    printf 'python312.zip\n.\nLib\\site-packages\nimport site\n' > $PTH
    SP=$P/python/Lib/site-packages; mkdir -p $SP
    pip download -q --only-binary=:all: --platform win_amd64 --python-version 3.12 --implementation cp \
        -d $R/winbuild/whl torch==$TORCH_VER --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple 2>&1 | tail -2
    pip download -q --only-binary=:all: --platform win_amd64 --python-version 3.12 --implementation cp \
        -d $R/winbuild/whl numpy einops==$EINOPS_VER 2>&1 | tail -2
    # python-chess 1.11 ships no wheel, only source; it is pure Python, so build one here
    pip wheel -q --no-deps --no-binary chess -w $R/winbuild/whl chess==$CHESS_VER 2>&1 | tail -2
    ls $R/winbuild/whl/chess-$CHESS_VER-*.whl
    ls -la $R/winbuild/whl | head -40
    # a wheel is a zip: unpacking it into site-packages is the install (no scripts or compiled steps for these)
    for w in $R/winbuild/whl/*.whl $R/winbuild/$WHL; do python -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $w $SP; done
    python - $SP <<'EOF'
import os, sys
sp = sys.argv[1]
need = ["torch", "chess", "numpy", "gmcore", "einops", "sympy", "networkx", "jinja2", "filelock", "typing_extensions.py", "fsspec"]
miss = [n for n in need if not os.path.exists(os.path.join(sp, n))]
print("site-packages:", len(os.listdir(sp)), "entries; missing:", miss)
dlls = [f for f in os.listdir(os.path.join(sp, "torch", "lib")) if f.endswith(".dll")]
print("torch/lib dlls:", len(dlls), "e.g.", sorted(dlls)[:6])
assert not miss, miss
EOF
    # the GPL-3.0 text at the top level: the package is GPL-3.0-or-later, as python-chess and shakmaty are,
    # and python-chess ships the text
    G=$(grep -l "GNU GENERAL PUBLIC LICENSE" $SP/chess-*.dist-info/* $SP/chess-*.dist-info/licenses/* 2>/dev/null | head -1 || true)
    if [ -n "$G" ]; then cp "$G" $P/COPYING.txt; else echo "WARNING: no GPL text in python-chess's dist-info"; fi
    find $P -maxdepth 1 -type f | sort
    # PyTorch's build-only files (to compile C++ extensions; never loaded at run time): headers, CMake files, .lib import libraries
    du -sh $SP/torch
    rm -rf $SP/torch/include $SP/torch/share/cmake
    find $SP/torch -name "*.lib" -delete
    du -sh $SP/torch $P
    cd $R/winbuild
    python -c "
import zipfile, os, sys
root = 'Cassini-6.0'
with zipfile.ZipFile('Cassini-6.0-windows.zip', 'w', zipfile.ZIP_DEFLATED, allowZip64=True, compresslevel=6) as z:
    for d, _, fs in os.walk(root):
        for f in fs:
            z.write(os.path.join(d, f))
print('zip bytes', os.path.getsize('Cassini-6.0-windows.zip'))
"
    du -sh Cassini-6.0 Cassini-6.0-windows.zip
    sha256sum Cassini-6.0-windows.zip | tee Cassini-6.0-windows.zip.sha256
    up Cassini-6.0-windows.zip Cassini-6.0-windows.zip
    up Cassini-6.0-windows.zip.sha256 Cassini-6.0-windows.zip.sha256
    # also a smaller .7z (LZMA2), since GitHub caps release assets at 2 GiB. Non-fatal: the .zip stands alone
    python -m venv $R/v7z && $R/v7z/bin/pip install -q py7zr 2>&1 | tail -1 || true
    if $R/v7z/bin/python -c "import py7zr" 2>/dev/null; then
      $R/v7z/bin/python -c "
import py7zr, os
with py7zr.SevenZipFile('Cassini-6.0-windows.7z', 'w', filters=[{'id': py7zr.FILTER_LZMA2, 'preset': 7}]) as z:
    z.writeall('Cassini-6.0')
print('7z bytes', os.path.getsize('Cassini-6.0-windows.7z'))
" && sha256sum Cassini-6.0-windows.7z | tee Cassini-6.0-windows.7z.sha256 && up Cassini-6.0-windows.7z Cassini-6.0-windows.7z && up Cassini-6.0-windows.7z.sha256 Cassini-6.0-windows.7z.sha256 || echo "7z failed (the .zip stands)"
    else
      echo "no py7zr: .zip only"
    fi
    echo '{"windows": "ok"}' > $R/windows.json
    ;;
  verify)
    # the published archives as a tester downloads them (verify_archive.py): SHA-256 against the published .sha256,
    # every member's CRC, the files a Windows start needs, the weights and MANIFEST hashes. Two concurrent windows
    # builds can leave one's archive beside the other's .sha256: if the contents pass and only the hash differs, the
    # archive's real hash is published
    python -m venv $R/vv && $R/vv/bin/pip install -q py7zr 2>&1 | tail -1 || true
    mkdir -p $R/verify; cd $R/verify; rm -rf Cassini-6.0-windows.* weights.sha256
    get release/v6/chessmamba6-v6-1200000.pt.sha256 weights.sha256
    for f in Cassini-6.0-windows.zip Cassini-6.0-windows.7z; do
      get release/v6/$f $f || { echo "MISSING $f"; continue; }
      get release/v6/$f.sha256 $f.published || echo "no published $f.sha256"
      if $R/vv/bin/python $REL/verify_archive.py $f --published $f.published --weights-sha weights.sha256 --json $f.verify.json; then
        echo "VERIFIED $f"
        if [ -s $f.sha256.new ]; then up $f.sha256.new $f.sha256; echo "REPUBLISHED $f.sha256: $(cat $f.sha256.new)"; fi
      else
        echo "VERIFY FAILED $f"
      fi
      [ -s $f.verify.json ] && up $f.verify.json $f.verify.json
      rm -rf $f $f.x
    done
    ;;
  *) echo "relbuild: unknown stage $STAGE"; exit 1 ;;
esac
} > $LOG 2>&1

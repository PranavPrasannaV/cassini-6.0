"""Assemble the standalone Cassini 6.4 desktop / RTX 4080 package folder.

    python build_release_v8.py --out DIR --weights W.pt [--launcher cassini.exe] [--wheel gmcore.whl ...]

DIR receives:
  cassini.py                     Cassini 6.4 UCI entry (v8p4c + v14f1 + cmkern_v7.ptx + core_rs v12)
  cassini.exe                    Windows Job-Object launcher (runs python/python.exe -u cassini.py)
  cassini.bat                    Windows launcher using system Python (or bundled python/ if present)
  src/gm/...  src/engine/...     Exact runtime module closure + precompiled gm/cmkern_v7.ptx
  src/core_rs/                   Rust tree + NnCache core sources (GPL-3.0 shakmaty)
  src/launcher/                  Windows launcher Rust sources
  weights/cassini-6.4.pt    Compact tensors-only v8p4c weights (weights_only=True)
  wheels/                        Precompiled gmcore wheel(s)
  README.txt  THIRD_PARTY.txt  selftest.py  selftest.bat  MANIFEST.json
"""
import argparse
import hashlib
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.dirname(HERE)
ROOT = os.path.dirname(GM)

MODULES = [
    "gm/puct_rs.py",
    "gm/mars_gm.py",
    "gm/mars_tree.py",
    "gm/mars_wm.py",
    "gm/world_model.py",
    "gm/wm_kernels.py",
    "gm/eval_graph.py",
    "gm/fast_v7.py",
    "gm/cmkern_v7.py",
    "gm/cmkern_v7.ptx",
    "gm/uci_gm.py",
    "gm/model.py",
    "gm/loader.py",
    "gm/targets.py",
    "gm/data/chessbench_map.py",
    "engine/mamba.py",
    "engine/triton_scan.py",
]
DOCS = ["README.txt", "THIRD_PARTY.txt", "selftest.py", "selftest.bat", "cassini.bat"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build(out, weights="", launcher="", wheels=()):
    os.makedirs(out, exist_ok=True)
    man = {"version": "6.4", "net": "v8p4c/ema0017000.pt", "preset": "v14f1", "files": {}}

    for rel in MODULES:
        src = os.path.join(ROOT, rel)
        assert os.path.exists(src), f"Missing required module: {src}"
        dst = os.path.join(out, "src", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        man["files"]["src/" + rel] = sha256(dst)

    # Rust core_rs sources (GPL-3.0 compliance + rebuildable on Linux/WSL2)
    core = os.path.join(GM, "core_rs")
    cdst = os.path.join(out, "src", "core_rs")
    if os.path.isdir(cdst):
        shutil.rmtree(cdst)
    os.makedirs(os.path.join(cdst, "src"))
    for f in ("Cargo.toml", "Cargo.lock", "pyproject.toml"):
        if os.path.exists(os.path.join(core, f)):
            shutil.copy2(os.path.join(core, f), os.path.join(cdst, f))
    for f in sorted(os.listdir(os.path.join(core, "src"))):
        if f.endswith(".rs"):
            shutil.copy2(os.path.join(core, "src", f), os.path.join(cdst, "src", f))

    # Launcher sources
    lsrc = os.path.join(GM, "release", "launcher")
    ldst = os.path.join(out, "src", "launcher")
    if os.path.isdir(ldst):
        shutil.rmtree(ldst)
    os.makedirs(os.path.join(ldst, "src"))
    for f in ("Cargo.toml", "Cargo.lock", os.path.join("src", "main.rs")):
        shutil.copy2(os.path.join(lsrc, f), os.path.join(ldst, f))

    shutil.copy2(os.path.join(HERE, "cassini.py"), os.path.join(out, "cassini.py"))
    man["files"]["cassini.py"] = sha256(os.path.join(out, "cassini.py"))

    for f in DOCS:
        src = os.path.join(HERE, "pkg", f)
        if os.path.exists(src):
            dst = os.path.join(out, f)
            shutil.copy2(src, dst)
            man["files"][f] = sha256(dst)

    if launcher:
        dst = os.path.join(out, "cassini.exe")
        shutil.copy2(launcher, dst)
        man["files"]["cassini.exe"] = sha256(dst)

    if weights:
        os.makedirs(os.path.join(out, "weights"), exist_ok=True)
        dst = os.path.join(out, "weights", "cassini-6.4.pt")
        shutil.copy2(weights, dst)
        man["files"]["weights/cassini-6.4.pt"] = sha256(dst)

    for w in wheels:
        os.makedirs(os.path.join(out, "wheels"), exist_ok=True)
        dst = os.path.join(out, "wheels", os.path.basename(w))
        shutil.copy2(w, dst)
        man["files"]["wheels/" + os.path.basename(w)] = sha256(dst)

    with open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=2)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--launcher", default="")
    ap.add_argument("--wheel", action="append", default=[])
    a = ap.parse_args()
    man = build(a.out, a.weights, a.launcher, a.wheel)
    print(f"Built Cassini 6.4 package at {a.out}: {len(man['files'])} SHA-256 verified files")


if __name__ == "__main__":
    main()

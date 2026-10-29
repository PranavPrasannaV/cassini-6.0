"""Assemble the Cassini 6 package folder from the repository.

    python build_release.py --out DIR [--weights W.pt] [--launcher cassini.exe] [--wheel gmcore.whl ...]

DIR gets:
  cassini.py                     the UCI entry (gm/release/cassini.py)
  cassini.exe                    the Windows launcher (gm/release/launcher), if given
  src/gm/...  src/engine/...    exactly the modules the engine imports (MODULES; checked by test_release_layout)
  src/core_rs/                  the Rust tree core's sources (GPL-3.0 shakmaty inside: its source ships along)
  src/launcher/                 the launcher's sources
  weights/cassini-v6-1200000.pt  the network, if given
  wheels/                       gmcore wheels, if given
  README.txt  THIRD_PARTY.txt  selftest.py  selftest.bat
The Python runtime (python/) is added by relbuild.sh, not here.
"""
import argparse, hashlib, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
GM = os.path.dirname(HERE)
ROOT = os.path.dirname(GM)
# the import closure of puct_rs.PuctRS + cassini (triton_scan is imported lazily)
MODULES = ["gm/puct_rs.py", "gm/mars_gm.py", "gm/mars_tree.py", "gm/mars_wm.py", "gm/world_model.py", "gm/wm_kernels.py",
           "gm/eval_graph.py", "gm/uci_gm.py", "gm/model.py", "gm/loader.py", "gm/targets.py", "gm/data/chessbench_map.py",
           "engine/mamba.py", "engine/triton_scan.py", "gm/cmkern.py"]
OPTIONAL = ["gm/cmkern.ptx"]      # CM_FUSE 4's kernels (built by `python gm/cmkern.py build` on a CUDA machine)
DOCS = ["README.txt", "THIRD_PARTY.txt", "selftest.py", "selftest.bat"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build(out, weights="", launcher="", wheels=()):
    os.makedirs(out, exist_ok=True)
    man = {"files": {}}
    for m in MODULES + [m for m in OPTIONAL if os.path.exists(os.path.join(ROOT, m))]:
        d = os.path.join(out, "src", m)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, m), d)
        man["files"]["src/" + m] = sha(d)
    core = os.path.join(GM, "core_rs")
    dst = os.path.join(out, "src", "core_rs")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "src"))
    for f in ("Cargo.toml", "Cargo.lock", "pyproject.toml"):
        shutil.copy2(os.path.join(core, f), os.path.join(dst, f))
    for f in sorted(os.listdir(os.path.join(core, "src"))):
        if f.endswith(".rs"):
            shutil.copy2(os.path.join(core, "src", f), os.path.join(dst, "src", f))
    # the launcher's sources too: the whole program ships with its source
    lsrc, ldst = os.path.join(HERE, "launcher"), os.path.join(out, "src", "launcher")
    if os.path.isdir(ldst):
        shutil.rmtree(ldst)
    os.makedirs(os.path.join(ldst, "src"))
    for f in ("Cargo.toml", "Cargo.lock", os.path.join("src", "main.rs")):
        shutil.copy2(os.path.join(lsrc, f), os.path.join(ldst, f))
    shutil.copy2(os.path.join(HERE, "cassini.py"), os.path.join(out, "cassini.py"))
    man["files"]["cassini.py"] = sha(os.path.join(out, "cassini.py"))
    for f in DOCS:
        src = os.path.join(HERE, "pkg", f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out, f))
    if launcher:
        shutil.copy2(launcher, os.path.join(out, "cassini.exe"))
        man["files"]["cassini.exe"] = sha(os.path.join(out, "cassini.exe"))
    if weights:
        os.makedirs(os.path.join(out, "weights"), exist_ok=True)
        d = os.path.join(out, "weights", "cassini-v6-1200000.pt")
        shutil.copy2(weights, d)
        man["files"]["weights/cassini-v6-1200000.pt"] = sha(d)
    for w in wheels:
        os.makedirs(os.path.join(out, "wheels"), exist_ok=True)
        shutil.copy2(w, os.path.join(out, "wheels", os.path.basename(w)))
    json.dump(man, open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--launcher", default="")
    ap.add_argument("--wheel", action="append", default=[])
    a = ap.parse_args()
    man = build(a.out, a.weights, a.launcher, a.wheel)
    print(f"built {a.out}: {len(man['files'])} hashed files")


if __name__ == "__main__":
    main()

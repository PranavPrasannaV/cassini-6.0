"""Check a published Cassini 6 archive exactly as a tester downloads it (the verify step of relbuild.sh).

    python verify_archive.py ARCHIVE --published ARCHIVE.sha256 --weights-sha W.sha256 --json OUT.json

ARCHIVE is Cassini-X.Y-windows.zip or .7z (the root folder Cassini-X.Y/ from its name) (py7zr for the 7z). Checks: the archive's SHA-256 against the published
.sha256; every member's CRC (zip testzip / 7z test); the files a Windows start needs; the weights inside against the release
weights' SHA-256; every MANIFEST.json hash against the file in the archive; the embeddable Python's ._pth. Concurrent
builds can leave one build's archive beside another's .sha256, so if the contents pass but only the hash differs, it
writes ARCHIVE.sha256.new (the archive's real hash) for the caller to publish. Exit 1 if any content check fails.
"""
import argparse, hashlib, io, json, sys

ROOT = "Cassini-6.0/"      # set from the archive name in main()
NEED = ["cassini.exe", "cassini.py", "selftest.bat", "selftest.py", "README.txt", "COPYING.txt", "THIRD_PARTY.txt",
        "MANIFEST.json", "weights/cassini-v6-1200000.pt", "python/python.exe", "python/python312.dll",
        "python/python312._pth", "python/python312.zip", "python/Lib/site-packages/torch/__init__.py",
        "python/Lib/site-packages/torch/lib/torch_cuda.dll", "python/Lib/site-packages/torch/lib/cudart64_13.dll",
        "python/Lib/site-packages/chess/__init__.py", "python/Lib/site-packages/numpy/__init__.py",
        "python/Lib/site-packages/einops/__init__.py", "python/Lib/site-packages/gmcore"]


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--published", default="")
    ap.add_argument("--weights-sha", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    global ROOT
    import os, re
    m = re.match(r"(Cassini-[0-9.]+)-windows\.(zip|7z)$", os.path.basename(a.archive))
    if m:
        ROOT = m.group(1) + "/"
    out = {"archive": a.archive, "ok": False}
    out["sha256"] = file_sha(a.archive)
    try:
        out["published"] = open(a.published).read().split()[0]
    except Exception:
        out["published"] = None
    out["hash_matches"] = out["sha256"] == out["published"]
    wsha = open(a.weights_sha).read().split()[0]
    if a.archive.endswith(".zip"):
        import zipfile
        z = zipfile.ZipFile(a.archive)
        names = z.namelist()
        out["bad_member"] = z.testzip()
        read = lambda n: z.read(n)  # noqa: E731
    else:
        # extract to disk (py7zr checks every CRC while extracting and raises on a bad one; its read API changed across
        # versions, extractall did not)
        import os, shutil, py7zr
        x = a.archive + ".x"
        shutil.rmtree(x, ignore_errors=True)
        try:
            with py7zr.SevenZipFile(a.archive) as z:
                z.extractall(path=x)
            out["bad_member"] = None
        except Exception as e:
            out["bad_member"] = f"extract failed: {type(e).__name__} {e}"
        names = [os.path.relpath(os.path.join(d, f), x).replace(os.sep, "/") for d, _, fs in os.walk(x) for f in fs]
        read = lambda n: open(os.path.join(x, n), "rb").read()  # noqa: E731
    names_set = {n.rstrip("/") for n in names}
    out["members"] = len(names)
    out["missing"] = [n for n in NEED if ROOT + n not in names_set and not any(m.startswith(ROOT + n + "/") for m in names_set)]
    man = json.loads(read(ROOT + "MANIFEST.json"))
    bad = []
    for rel, h in man["files"].items():
        try:
            if hashlib.sha256(read(ROOT + rel)).hexdigest() != h:
                bad.append(rel)
        except KeyError:
            bad.append(rel + " (absent)")
    out["manifest_files"], out["manifest_bad"] = len(man["files"]), bad
    out["weights_sha_ok"] = man["files"].get("weights/cassini-v6-1200000.pt") == wsha and not any(
        b.startswith("weights/") for b in bad)
    out["pth"] = read(ROOT + "python/python312._pth").decode().splitlines()
    out["ok"] = (out["bad_member"] is None and not out["missing"] and not bad and out["weights_sha_ok"]
                 and "Lib\\site-packages" in out["pth"] and "import site" in out["pth"])
    if out["ok"] and not out["hash_matches"]:
        name = a.archive.replace("\\", "/").split("/")[-1]
        open(a.archive + ".sha256.new", "w").write(f"{out['sha256']}  {name}\n")
        out["republish"] = True
    json.dump(out, open(a.json, "w"), indent=1)
    print(json.dumps(out, indent=1))
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()

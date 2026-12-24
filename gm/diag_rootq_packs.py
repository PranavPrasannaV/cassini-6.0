"""Verify root_q vs best_q vs played_q vs result_q across merged Lc0 packs via HTTP Range requests.
Reproduces all pack tables in gm/VERDICTS.md (6:20 AM Dec 02 entry).
"""
import argparse, io, os, urllib.request
import numpy as np


def get_url(path=None):
    cands = [path] if path else [
        os.environ.get("GM_URL_FILE"),
        os.path.expanduser("~/.gm_url"),
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return open(p, encoding="utf-8").read().strip().split("?", 1)
    raise FileNotFoundError("Could not locate gm_url file (pass --url-file or set GM_URL_FILE)")


def peek_npy(base, sas, blob_path, max_bytes=1800000):
    req = urllib.request.Request(f"{base}/{blob_path}?{sas}", headers={"Range": f"bytes=0-{max_bytes - 1}"})
    raw = urllib.request.urlopen(req, timeout=30).read()
    bio = io.BytesIO(raw)
    ver = np.lib.format.read_magic(bio)
    shape, _, dtype = (
        np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
    )(bio)
    rem = raw[bio.tell():]
    n = len(rem) // dtype.itemsize
    return shape, np.frombuffer(rem[:n * dtype.itemsize], dtype=dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url-file", default=None)
    ap.add_argument("--packs", nargs="+", default=["e1_val", "e1s", "e2x", "t91a", "t91b", "t91c", "t91d", "t91e"])
    a = ap.parse_args()
    base, sas = get_url(a.url_file)

    print(f"{'pack':<7} {'total':>11} {'samp':>6} | {'root_q':>7} {'best_q':>7} {'r-b':>7} {'std(r-b)':>8} {'<-0.2':>6} | "
          f"{'mse_r':>6} {'mse_b':>6} | {'root_d':>6} {'best_d':>6}")
    print("-" * 110)
    for name in a.packs:
        sh, arr = peek_npy(base, sas, f"lc7merged/{name}.lc0.npy")
        rq, bq, pq, resq, rd, bd = [
            arr[k].astype(np.float64) for k in ("root_q", "best_q", "played_q", "result_q", "root_d", "best_d")
        ]
        ok = np.isfinite(rq) & np.isfinite(bq) & np.isfinite(resq) & np.isfinite(rd) & np.isfinite(bd)
        rq, bq, resq, rd, bd = rq[ok], bq[ok], resq[ok], rd[ok], bd[ok]
        d = rq - bq
        print(f"{name:<7} {sh[0]:11,d} {len(rq):6,d} | {rq.mean():+7.4f} {bq.mean():+7.4f} {d.mean():+7.4f} {d.std():8.4f} "
              f"{(d < -0.2).mean():6.3f} | {np.mean((rq - resq) ** 2):6.4f} {np.mean((bq - resq) ** 2):6.4f} | "
              f"{rd.mean():6.4f} {bd.mean():6.4f}")

    bins = [(-1.01, -0.50), (-0.50, -0.15), (-0.15, 0.15), (0.15, 0.50), (0.50, 1.01)]
    for name in ["e1s", "e2x", "t91c"]:
        _, lc = peek_npy(base, sas, f"lc7merged/{name}.lc0.npy", 1800000)
        _, off = peek_npy(base, sas, f"lc7merged/{name}.offsets.npy", 200000)
        _, mv = peek_npy(base, sas, f"lc7merged/{name}.moves.npy", 2000000)
        _, pol = peek_npy(base, sas, f"lc7merged/{name}.pol.npy", 2000000)
        max_pos = min(len(lc), len(off) - 1)
        while max_pos > 0 and off[max_pos] > len(mv):
            max_pos -= 1
        mb = mp = 0
        for i in range(max_pos):
            a0, c0 = int(off[i]), int(off[i + 1])
            if c0 <= a0:
                continue
            top_mv = int(mv[a0 + int(np.argmax(pol[a0:c0]))])
            mb += int(top_mv == int(lc["best_code"][i]))
            mp += int(top_mv == int(lc["played_code"][i]))
        rq, bq, pq, resq, rd, bd = [
            lc[k].astype(np.float64) for k in ("root_q", "best_q", "played_q", "result_q", "root_d", "best_d")
        ]
        ok = np.isfinite(rq) & np.isfinite(bq) & np.isfinite(pq) & np.isfinite(resq)
        rq, bq, pq, resq, rd, bd = rq[ok], bq[ok], pq[ok], resq[ok], rd[ok], bd[ok]
        print(f"\n=== {name} (best==argmax_pol {mb / max_pos:.3f}, played==argmax_pol {mp / max_pos:.3f}, n_pol={max_pos:,}) ===")
        for lo, hi in bins:
            m = (bq >= lo) & (bq < hi)
            if not m.any():
                continue
            d = rq[m] - bq[m]
            print(f"  best_q [{lo:+.2f},{hi:+.2f}) n={m.sum():6,d}: r-b={d.mean():+.4f} std={d.std():.4f} "
                  f"<-0.2={(d < -0.2).mean():.3f} b-p={(bq[m] - pq[m]).mean():+.4f} b-res={(bq[m] - resq[m]).mean():+.4f} "
                  f"rd-bd={(rd[m] - bd[m]).mean():+.4f}")


if __name__ == "__main__":
    main()

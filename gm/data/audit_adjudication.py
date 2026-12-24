"""Step 0 (Claude Opus): $0 False-Draw Adjudication Audit across sp_v8/p2v7, p3_v8p1, and p4_v8p3b (balanced vs skew)!
Replays draw_adjudication games to the start of the final 30-ply draw window and scores with local Stockfish at 2M nodes.
"""
import json, os, random, re, subprocess, time, urllib.request, xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import chess

SF_BIN = os.environ.get("SF_BIN", "stockfish")
u = open(os.environ["GM_URL_FILE"], encoding="utf-8").read().strip()
B, S = u.split("?", 1)

def ls(pfx):
    x = urllib.request.urlopen(f"{B}?restype=container&comp=list&prefix={pfx}&maxresults=5000&{S}", timeout=30).read()
    root = ET.fromstring(x)
    return sorted(b.findtext("Name") for b in root.findall(".//Blob") if b.findtext("Name").endswith(".jsonl"))

def fetch_lines(blob):
    raw = urllib.request.urlopen(f"{B}/{blob}?{S}", timeout=120).read().decode("utf-8", errors="replace")
    return [l for l in raw.splitlines() if l.strip()]

def score_chunk_with_sf(fens, nodes=2_000_000):
    """Run one persistent local Stockfish process on a list of FENs at fixed nodes; return list of signed cp (or +-10000 mate)."""
    p = subprocess.Popen(
        [SF_BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1,
    )
    p.stdin.write("uci\nsetoption name Threads value 1\nsetoption name Hash value 64\nisready\n")
    p.stdin.flush()
    while True:
        l = p.stdout.readline()
        if not l or "readyok" in l:
            break
    out = []
    for fen in fens:
        p.stdin.write(f"ucinewgame\nposition fen {fen}\ngo nodes {nodes}\n")
        p.stdin.flush()
        last_cp = 0
        while True:
            l = p.stdout.readline()
            if not l:
                break
            m = re.search(r"score (cp|mate) (-?\d+)", l)
            if m:
                kind, val = m.group(1), int(m.group(2))
                last_cp = val if kind == "cp" else (10000 if val > 0 else -10000)
            if l.startswith("bestmove"):
                break
        out.append(last_cp)
    p.stdin.write("quit\n")
    p.stdin.flush()
    p.wait(timeout=10)
    return out

def score_fens_parallel(fens, nodes=2_000_000, workers=8):
    if not fens:
        return []
    workers = min(workers, len(fens))
    chunks = [fens[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res_chunks = list(ex.map(lambda c: score_chunk_with_sf(c, nodes=nodes), chunks))
    merged = [0] * len(fens)
    for w, rc in enumerate(res_chunks):
        for j, val in enumerate(rc):
            merged[w + j * workers] = val
    return merged

def replay_window_start_fen(g):
    start_fen = g.get("start") or chess.STARTING_FEN
    b = chess.Board(start_fen)
    for u in g.get("book", []):
        b.push_uci(u)
    moves = g.get("moves", [])
    stop_ply = max(0, len(moves) - 30)
    for u in moves[:stop_ply]:
        b.push_uci(u)
    return b.fen(), len(b.piece_map()), stop_ply

rng = random.Random(42)
SHARDS_PER_GEN = {"p2v7": 5, "p3_v8p1": 5, "p4_v8p3b": 8}
MAX_SCORE_PER_BUCKET = 100
NODES = 2_000_000

t0 = time.time()
summary = {}
for gen, n_sh in SHARDS_PER_GEN.items():
    blobs = ls(f"sp_v8/{gen}/")
    pick = blobs[:n_sh]
    print(f"\nFetching {len(pick)} shards of sp_v8/{gen}...", flush=True)
    with ThreadPoolExecutor(max_workers=min(8, len(pick))) as ex:
        all_lines = [l for lines in ex.map(fetch_lines, pick) for l in lines]
    buckets = {}  # skew (0/1) -> {"ends": Counter, "da_games": []}
    for l in all_lines:
        try:
            g = json.loads(l)
        except Exception:
            continue
        sk = int(bool(g.get("skew")))
        bk = buckets.setdefault(sk, {"ends": Counter(), "da_games": []})
        end = g.get("end", "unknown")
        bk["ends"][end] += 1
        if end == "draw_adjudication":
            bk["da_games"].append(g)

    for sk, bk in sorted(buckets.items()):
        tot = sum(bk["ends"].values())
        da_n = bk["ends"]["draw_adjudication"]
        print(f"  [{gen} skew={sk}] total={tot} | draw_adj={da_n} ({100*da_n/max(tot,1):.1f}%) | top ends: {bk['ends'].most_common(5)}", flush=True)
        da = bk["da_games"]
        if not da:
            continue
        rng.shuffle(da)
        sample = da[:MAX_SCORE_PER_BUCKET]
        fens, men_list, ply_list = [], [], []
        for g in sample:
            try:
                fen, men, sp = replay_window_start_fen(g)
                fens.append(fen); men_list.append(men); ply_list.append(sp)
            except Exception:
                pass
        t1 = time.time()
        cps = score_fens_parallel(fens, nodes=NODES, workers=8)
        abs_cps = [abs(c) for c in cps]
        n_s = len(abs_cps)
        ge100 = sum(1 for c in abs_cps if c >= 100)
        ge150 = sum(1 for c in abs_cps if c >= 150)
        ge200 = sum(1 for c in abs_cps if c >= 200)
        ge300 = sum(1 for c in abs_cps if c >= 300)
        med_cp = sorted(abs_cps)[n_s // 2] if n_s else 0
        med_men = sorted(men_list)[len(men_list) // 2] if men_list else 0
        print(
            f"    SF 2M-node audit (n={n_s}, {time.time()-t1:.1f}s): "
            f"|SF|>=150cp = {ge150}/{n_s} ({100*ge150/n_s:.1f}%) | "
            f">=100cp: {100*ge100/n_s:.1f}% | >=200cp: {100*ge200/n_s:.1f}% | >=300cp: {100*ge300/n_s:.1f}% | "
            f"med|SF|={med_cp}cp | med_men={med_men}",
            flush=True,
        )
        # Show top 5 worst false draws
        worst = sorted(zip(abs_cps, cps, men_list, ply_list), reverse=True)[:5]
        print(f"    Worst 5 (|cp|, cp, men, window_start_ply): {worst}", flush=True)
        summary[(gen, sk)] = (ge150 / max(n_s, 1), ge150, n_s)

print(f"\n=== STEP 0 CONFIRMATION GATE ({time.time()-t0:.1f}s total) ===")
p4_sk = summary.get(("p4_v8p3b", 1))
p4_bal = summary.get(("p4_v8p3b", 0))
if p4_sk and p4_bal:
    r_sk, k_sk, n_sk = p4_sk
    r_bal, k_bal, n_bal = p4_bal
    ratio = r_sk / max(r_bal, 1e-6)
    confirmed = (r_sk >= 0.10) and (r_sk >= 2.0 * r_bal)
    print(f"  p4_v8p3b skew=1: {k_sk}/{n_sk} ({100*r_sk:.1f}%) vs skew=0: {k_bal}/{n_bal} ({100*r_bal:.1f}%) | ratio={ratio:.2f}x")
    print(f"  PRE-REGISTERED GATE (>=10% AND >=2x balanced): {'CONFIRMED!!' if confirmed else 'NOT CONFIRMED'}")

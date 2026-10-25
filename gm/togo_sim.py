# togo_sim.py DIR ENGINE: replay the clock rule over the real game lengths (engine moves after
# book) of ENGINE in DIR; per togo: mean seconds used, clock left at end, min clock seen,
# mean think time over moves 1-40 and after. Overhead per move calibrated from the PGN times.
import re, sys, glob, os
d, eng = sys.argv[1], sys.argv[2]
games = []   # list of (book_moves_of_engine, engine_move_times)
for f in sorted(glob.glob(os.path.join(d, 'chunk*.pgn'))):
    for g in open(f, encoding='utf-8', errors='replace').read().split('[Event ')[1:]:
        w = re.search(r'\[White "([^"]*)"', g).group(1); bl = re.search(r'\[Black "([^"]*)"', g).group(1)
        body = g.split(']\n\n', 1)[-1]; book = 0; ts = []
        for ply, c in enumerate(re.findall(r'\S+ \{([^}]*)\}', body)):
            if (w if ply % 2 == 0 else bl) != eng:
                continue
            x = re.match(r'[+-]?\S+/(\d+) ([\d.]+)s', c)
            if x: ts.append(float(x.group(2)))
            else: book += 1
        games.append((book, ts))
def run(togo, frac=0.9, over=0.0):
    used = left_end = 0.0; mins = []; early = []; late = []
    for book, ts in games:
        left = 120.0
        for k in range(len(ts)):
            t = max(0.05, min(left / togo + 0.8, 0.25 * left) - 0.15)
            s = frac * t + over
            (early if book + k + 1 <= 40 else late).append(s)
            left += 1.0 - s
            mins.append(left)
        used += 120 + len(ts) - left; left_end += left
    n = len(games)
    return used / n, left_end / n, min(mins), sum(early) / len(early), sum(late) / len(late)
real = [sum(ts) for _, ts in games]
print(f'{eng}: {len(games)} games, real used {sum(real)/len(real):.1f} s, mean engine moves {sum(len(t) for _, t in games)/len(games):.1f}')
for togo in (30, 25, 20, 18, 15, 12):
    u, l, m, e, la = run(togo)
    print(f'  togo {togo:2d}: used {u:6.1f} s  left at end {l:5.1f}  min clock {m:5.1f}  think moves<=40 {e:.2f} s  after {la:.2f} s')

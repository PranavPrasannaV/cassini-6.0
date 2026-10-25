# tgame.py DIR: per engine, mean total search seconds per game, mean engine moves per game,
# and the implied clock left at the end (120 + 1 s x moves - used)
import re, sys, glob, os
d = sys.argv[1]; U, M = {}, {}
for f in sorted(glob.glob(os.path.join(d, 'chunk*.pgn'))):
    for g in open(f, encoding='utf-8', errors='replace').read().split('[Event ')[1:]:
        w = re.search(r'\[White "([^"]*)"', g).group(1); bl = re.search(r'\[Black "([^"]*)"', g).group(1)
        body = g.split(']\n\n', 1)[-1]; u, m = {w: 0.0, bl: 0.0}, {w: 0, bl: 0}
        for ply, c in enumerate(re.findall(r'\S+ \{([^}]*)\}', body)):
            x = re.match(r'[+-]?\S+/(\d+) ([\d.]+)s', c)
            eng = w if ply % 2 == 0 else bl
            if x:
                u[eng] += float(x.group(2)); m[eng] += 1
        for e in u:
            U.setdefault(e, []).append(u[e]); M.setdefault(e, []).append(m[e])
for e in sorted(U):
    n = len(U[e]); used = sum(U[e]) / n; mv = sum(M[e]) / n
    left = sum(120 + mm - uu for uu, mm in zip(U[e], M[e])) / n
    print(f'{e}: {n} games, used {used:.1f} s over {mv:.1f} moves, clock left at end ~{left:.1f} s')

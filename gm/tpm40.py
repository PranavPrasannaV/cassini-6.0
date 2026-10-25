# tpm40.py DIR: mean seconds per move per engine over full moves 1-40 (engine moves only), and after 40
import re, sys, glob, os
d = sys.argv[1]; A, B = {}, {}
for f in sorted(glob.glob(os.path.join(d, 'chunk*.pgn'))):
    for g in open(f, encoding='utf-8', errors='replace').read().split('[Event ')[1:]:
        w = re.search(r'\[White "([^"]*)"', g).group(1); bl = re.search(r'\[Black "([^"]*)"', g).group(1)
        body = g.split(']\n\n', 1)[-1]
        for ply, c in enumerate(re.findall(r'\S+ \{([^}]*)\}', body)):
            m = re.match(r'[+-]?\S+/(\d+) ([\d.]+)s', c)
            if not m:
                continue
            eng = w if ply % 2 == 0 else bl
            (A if ply // 2 + 1 <= 40 else B).setdefault(eng, []).append(float(m.group(2)))
for e in sorted(A):
    print(f'{e}: moves 1-40 {sum(A[e])/len(A[e]):.3f} s (n={len(A[e])}); after 40 {sum(B.get(e,[0]))/max(len(B.get(e,[])),1):.3f} s (n={len(B.get(e,[]))})')

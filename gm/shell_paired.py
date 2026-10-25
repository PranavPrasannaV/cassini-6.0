import json, sys, numpy as np
R = json.load(open(sys.argv[1])); rows = R["rows"]
EST = ["Q0", "E1", "E1v", "E2", "W1", "W1v", "W2", "W3"]
def choice(r, e, d):
    v = r["est"].get(e)
    if v is None: return None
    pk = max(v, key=v.get)
    return pk if v[r["game_move"]] < v[pk] - d else r["game_move"]
def both(r, e1, e2, d):
    """Veto only when e1 vetoes and e2 also rates the game move more than d below e1's pick."""
    v1, v2 = r["est"].get(e1), r["est"].get(e2)
    if v1 is None or v2 is None: return None
    pk = max(v1, key=v1.get)
    gm = r["game_move"]
    return pk if (v1[gm] < v1[pk] - d and v2[gm] < v2[pk] - d) else gm
rules = {}
for e in EST:
    for d in (0.02, 0.05, 0.1, 0.2):
        rules[f"{e}@{d}"] = lambda r, e=e, d=d: choice(r, e, d)
for e1, e2 in (("W3", "E2"), ("W3", "E1"), ("E2", "W3"), ("W2", "E2"), ("E1", "E2")):
    for d in (0.02, 0.05, 0.1):
        rules[f"{e1}&{e2}@{d}"] = lambda r, e1=e1, e2=e2, d=d: both(r, e1, e2, d)
out = {}
for name, f in rules.items():
    res = {}
    for kind in ("surprise", "control"):
        dl, nv = [], 0
        for r in rows:
            if r["kind"] != kind: continue
            c = f(r)
            if c is None: continue
            dl.append(r["loss"][c] - r["loss"][r["game_move"]]); nv += c != r["game_move"]
        dl = np.array(dl)
        res[kind] = (dl.mean(), dl.std(ddof=1) / np.sqrt(len(dl)), nv, len(dl))
    out[name] = res
print(f"{'rule':14s} {'surprise dLoss':>22s} {'control dLoss':>22s}   net@2%   net@5%")
for name, res in out.items():
    s, c = res["surprise"], res["control"]
    n2 = 0.02 * s[0] + 0.98 * c[0]; n5 = 0.05 * s[0] + 0.95 * c[0]
    flag = " <" if s[0] + 2 * s[1] < 0 and c[0] < 0.0015 else ""
    print(f"{name:14s} {s[0]:+.4f}+-{s[1]:.4f} ({s[2]:3d}) {c[0]:+.4f}+-{c[1]:.4f} ({c[2]:3d})  {n2:+.5f} {n5:+.5f}{flag}")

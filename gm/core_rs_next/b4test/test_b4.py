# CPU tests for the gmcore cpuct-growth, collision and edge-export options. Run after both wheels are unpacked
# into lib_old/ (without the options) and lib_new/ (with them).
#  A  defaults: the patched gmcore == the repo's source, bit for bit (fresh, reused, vmean, rep rule), with and
#     without the new setters called at their off values
#  B  cpuct growth: every root choice of a select(1) loop == numpy's PUCT with c(N) = cpuct + f ln((N + b) / b)
#  C  collisions: one batch with collisions withdrawn == the same batch without them (root stats exact, vmean
#     within 1e-6); root visits == selections - collisions over whole searches; errors where they should be
#  E  edge export: edge_table agrees with node_edge_sums, node_edges and root_stats_w
import json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
# B4_OLD / B4_NEW: install directories of the two gmcore builds
OLD = os.environ.get("B4_OLD", os.path.join(HERE, "lib_old"))
NEW = os.environ.get("B4_NEW", os.path.join(HERE, "lib_new"))
py = sys.executable


def drive(lib, mode):
    out = os.path.join(os.environ.get("B4_TMP", HERE), f"drive_{os.path.basename(lib)}_{mode}.json")
    r = subprocess.run([py, os.path.join(HERE, "drive_tree.py"), lib, mode, out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.load(open(out))


# A
old, new, off = drive(OLD, "default"), drive(NEW, "default"), drive(NEW, "off")
assert old == new, [k for k in old if old[k] != new.get(k)]
for k in old:
    o = {x: y for x, y in off[k].items() if not x.startswith("collisions")}
    assert old[k] == o, k
print(f"A default == repo source bit for bit on {len(old)} searches (fresh / rerooted / vmean / rep rule), setters at off too")
g, c, b = drive(NEW, "growth"), drive(NEW, "collide"), drive(NEW, "both")
diff = sum(g[k]["n"] != old[k]["n"] for k in old)
print(f"  growth arm changes root visits in {diff}/{len(old)} searches; collide arm withdrew",
      sum(c[k].get("collisions", 0) for k in c if k != "rep2"), "selections")
for k, d in c.items():
    if k == "rep2":
        continue
    assert abs(sum(d["n"]) - (d["sel"] - d["collisions"])) < 1e-3, (k, sum(d["n"]), d["sel"], d["collisions"])
    if "after" in d:      # a reused root: its visits = the subtree's before + the new search's net selections
        assert d["collisions2"] >= d["collisions"]
print("C root visits == selections - collisions (fresh trees, every batch size, vmean too)")

sys.path.insert(0, NEW)
import gmcore  # noqa: E402
import chess  # noqa: E402
sys.path.insert(0, HERE)
from b4util import fake, unpack  # noqa: E402


def fresh(fen=chess.STARTING_FEN):
    t = gmcore.Tree(fen, [])
    rc = t.root_legal()
    p, q, _ = fake(np.frombuffer(t.root_key(), np.uint8), len(rc))
    t.expand_root(p.tolist(), q.tolist(), -1)
    return t, p.astype(np.float32), q.astype(np.float32)


def step(t, n):
    ids, counts, keys, codes = unpack(t.select(n, 1.8, 1.0, 65535))
    P, Q, V = [], [], []
    for i in range(len(ids)):
        p, q, v = fake(keys[i], int(counts[i]))
        P.append(p); Q.append(q); V.append(v)
    t.expand(ids.tolist(), (np.concatenate(P) if P else np.zeros(0)).tolist(),
             (np.concatenate(Q) if Q else np.zeros(0)).tolist(), [-1] * len(ids), V)
    return len(ids)


# B
for base, fac in ((60.0, 3.0), (38739.0, 3.894), (5.0, 1.0)):
    t, p, q0 = fresh()
    t.set_cpuct_growth(base, fac)
    checked = skipped = 0
    for it in range(600):
        _, n, w = t.root_stats()
        n = np.asarray(n, np.float32); w = np.asarray(w, np.float32)
        N = np.float32(n.sum())
        c = np.float32(1.8) + np.float32(fac) * np.log(np.float32((N + np.float32(base)) / np.float32(base)))
        qq = np.where(n > 0, w / np.maximum(n, np.float32(1e-30)), q0)
        s = qq + c * p * np.sqrt(np.maximum(N, np.float32(1.0))) / (np.float32(1.0) + n)
        top2 = np.sort(s)[-2:]
        want = int(np.argmax(s))
        ids, counts, keys, codes = unpack(t.select(1, 1.8, 1.0, 65535))
        _, n2, _ = t.root_stats()
        got = int(np.argmax(np.asarray(n2, np.float32) - n))
        if top2[1] - top2[0] > 1e-5:
            assert got == want, (base, fac, it, got, want, top2)
            checked += 1
        else:
            skipped += 1
        P, Q, V = [], [], []
        for i in range(len(ids)):
            pp, qv, v = fake(keys[i], int(counts[i]))
            P.append(pp); Q.append(qv); V.append(v)
        t.expand(ids.tolist(), (np.concatenate(P) if P else np.zeros(0)).tolist(),
                 (np.concatenate(Q) if Q else np.zeros(0)).tolist(), [-1] * len(ids), V)
    print(f"B growth base {base:g} factor {fac:g}: {checked} root choices == numpy's PUCT with c(N) ({skipped} near-ties skipped)")
try:
    fresh()[0].set_cpuct_growth(0.0, 1.0); raise SystemExit("base 0 must fail")
except ValueError:
    pass
try:
    fresh()[0].set_cpuct_growth(10.0, -1.0); raise SystemExit("factor < 0 must fail")
except ValueError:
    pass

# C: one batch, the same selections with collisions withdrawn (t1) and backed up (t0, the default): selection
# happens before expand, so both trees made the same selections; per root edge t0 has 1 + c visits, t1 has 1
for vmean in (False, True):
    t1, _, _ = fresh(); t0, _, _ = fresh()
    if vmean:
        t1.set_vmean(True); t0.set_vmean(True)
    t1.set_collide(1)
    e1 = step(t1, 64); e0 = step(t0, 64)
    _, n1, w1 = (np.asarray(x, np.float64) for x in t1.root_stats())
    _, n0, w0 = (np.asarray(x, np.float64) for x in t0.root_stats())
    ws1, w21 = (np.asarray(x, np.float64) for x in t1.root_stats_w())
    ws0, w20 = (np.asarray(x, np.float64) for x in t0.root_stats_w())
    assert e1 == e0 and set(np.unique(n1)) <= {0.0, 1.0} and np.array_equal(n1 > 0, n0 > 0), (n1, n0)
    assert int(n1.sum()) == e1 and t1.collisions() == 64 - e1 == int((n0 - n1).sum()), (e1, t1.collisions())
    v = np.where(n0 > 0, w0 / np.maximum(n0, 1), 0)              # each edge's backed-up value in t0
    tol = 1e-5 if vmean else 1e-6               # vmean adds and removes non-integer means: f32 rounding
    dmax = float(np.abs(w1 - v).max())
    assert dmax < tol and np.allclose(ws1, n1, atol=tol), ("withdrawn: one backup per evaluated edge", dmax)
    assert np.allclose(w21 * np.maximum(n0, 1), w20, atol=1e-5), "w2: one squared value per evaluated edge"
    print(f"C vmean={vmean}: {e1} evaluations, {t1.collisions()} collisions withdrawn; every evaluated edge 1 visit "
          f"with t0's per-visit value (max diff {dmax:.1e}; t0 counted {int(n0.sum())} visits)")
t, _, _ = fresh()
t.select(8, 1.8, 1.0, 65535)
try:
    t.set_collide(1); raise SystemExit("set_collide mid-batch must fail")
except ValueError:
    pass
try:
    fresh()[0].set_collide(2); raise SystemExit("mode 2 must fail")
except ValueError:
    pass
t, _, _ = fresh()
t.set_collide(1); t.set_collide(0)
step(t, 64)
assert t.collisions() == 0 and abs(sum(t.root_stats()[1]) - 64) < 1e-6
print("C errors: mid-batch / bad mode; mode back to 0 = collisions backed up as before")
# E: edge_table == node_edge_sums / node_edges of the parent / root_stats_w, every node, id order
t, _, _ = fresh("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
for _ in range(40):
    step(t, 32)
n, w, w2, q0, pr = (np.asarray(x) for x in t.edge_table())
ns, wsum = (np.asarray(x) for x in t.node_edge_sums())
par, code, _, _ = t.links()
assert len(n) == len(t) and np.array_equal(n, ns) and np.array_equal(w, wsum)
for i in range(1, len(t)):
    ec, ep, eq, en, ew = t.node_edges(par[i])
    j = list(ec).index(code[i])
    assert (ep[j], eq[j], en[j], ew[j]) == (pr[i], q0[i], n[i], w[i]), i
rc, rn, rw = t.root_stats()
rws, rw2 = t.root_stats_w()
kids = [i for i in range(1, len(t)) if par[i] == 0]
assert kids and all(w2[i] == rw2[list(rc).index(code[i])] for i in kids)
print(f"E edge_table == node_edge_sums / parents' node_edges / root_stats_w on all {len(t)} nodes")
print("B4 RUST TESTS PASS")

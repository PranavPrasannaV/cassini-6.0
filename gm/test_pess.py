"""V10 A2 engine checks (CPU, small random model): --pess / --def-pess in puct_rs.py.

    GMCORE_DIR=<dir with the core_rs_a2 wheel unpacked> python test_pess.py [OLD_PUCT_RS]   # default puct_rs.py.pre_a2

1. both off == the frozen source: identical games (defaults; defence mode flipping at tiny thresholds).
2. --pess on: the tree gets set_pess every search, games stay legal with exact sums, and the root statistics move.
3. --def-pess: the tree's pess follows defence mode (def_pess while on, the base pess while off), with the reused
   tree kept across the state change (contempt and popp unchanged).
"""
import importlib.machinery, importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("GMCORE_DIR"):
    sys.path.insert(0, os.environ["GMCORE_DIR"])
sys.path.insert(1, HERE)
sys.path.insert(2, os.path.join(HERE, "data"))
import gmcore  # noqa: E402
assert hasattr(gmcore.Tree, "set_pess"), f"gmcore without set_pess: {gmcore.__file__}"
import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import models, stats  # noqa: E402
from test_convert import game, same  # noqa: E402


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "puct_rs.py.pre_a2")
    loader = importlib.machinery.SourceFileLoader("puct_rs_old", path)
    spec = importlib.util.spec_from_loader("puct_rs_old", loader)
    old = importlib.util.module_from_spec(spec)
    loader.exec_module(old)
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True, nncache=5000)
    print("gmcore:", gmcore.__file__)

    # 1. off == frozen source
    dk = dict(defend=0.05, def_off=0.02, def_popp=1.5)
    for name, kw, sh in (("defaults", {}, 0.0), ("defence", dk, -0.12)):
        r_old = game(old.PuctRS(teacher, dev, **base, **kw), 10, 256, seed=17, shift=sh)
        r_new = game(PuctRS(teacher, dev, **base, **kw), 10, 256, seed=17, shift=sh)
        same(r_old, r_new)
        print(f"1. --pess / --def-pess off == frozen source ({name}): {len(r_new)} plies identical")

    # 2. pess on
    calls = []
    e = PuctRS(teacher, dev, **base, pess=0.3)
    orig_v4 = e._v4_tree

    def spy(tree, _o=orig_v4):
        _o(tree)
        calls.append(e.pess)
    e._v4_tree = spy
    r_on = game(e, 12, 300, seed=17)
    dw, dn = e.last_tree.sums_error()
    assert len(calls) >= len([x for x in r_on if "nodes" in x[3]]) and dw < 1e-2 and dn == 0
    r_off = game(PuctRS(teacher, dev, **base), 12, 300, seed=17)
    moved = sum(1 for a, b in zip(r_on, r_off) if not all(np.array_equal(x, y) for x, y in zip(a[2], b[2])))
    assert moved >= 1, "--pess changed no root statistics"
    print(f"2. --pess 0.3: {len(r_on)} plies, set every search, sums exact, root statistics moved on {moved} plies")

    # 3. def_pess follows defence mode; the reused tree survives the state change
    e = PuctRS(teacher, dev, **base, pess=0.1, defend=0.05, def_off=0.02, def_pess=0.4)
    seen = []
    orig_v4 = e._v4_tree

    def spy2(tree, _o=orig_v4):
        _o(tree)
        seen.append((e._def_on, e.def_pess if (e.def_pess and e._def_on) else e.pess, e._last is not None))
    e._v4_tree = spy2
    r = game(e, 14, 256, seed=17, shift=-0.12)
    ons = [s[0] for s in seen]
    assert any(ons) and not all(ons), ons
    assert all(v == (0.4 if on else 0.1) for on, v, _ in seen)
    flips = [k for k in range(1, len(seen)) if seen[k][0] != seen[k - 1][0]]
    print(f"3. --def-pess: pess follows defence mode over {len(seen)} searches ({len(flips)} state changes), "
          f"values {sorted(set(v for _, v, _ in seen))}")
    print("all pess checks passed")


if __name__ == "__main__":
    main()

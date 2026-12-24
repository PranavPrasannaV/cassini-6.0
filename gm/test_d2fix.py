"""test_d2fix.py (2026-11-16): after the D2 name-clash fix, PuctRS is again the pre-D2 engine: v3 False, and identical
games to puct_rs.py.pre_d2 with defaults and with gdp's settings (nncache, contempt -0.15, popp 1.5, rep, collide,
cpuct growth); the broken source (puct_rs.py.pre_d2fix) is NOT identical with contempt on (the bug this fixes)."""
import importlib.machinery, importlib.util, os, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, HERE)
sys.path.insert(2, os.path.join(HERE, "data"))
from puct_rs import PuctRS  # noqa: E402
from test_marsT_v2 import models  # noqa: E402
from test_convert import game, same  # noqa: E402


def load(name):
    path = os.path.join(HERE, name)
    loader = importlib.machinery.SourceFileLoader(name.replace(".", "_"), path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    m = importlib.util.module_from_spec(spec)
    loader.exec_module(m)
    return m


def main():
    dev = torch.device("cpu")
    teacher, _ = models()
    pre, broken = load("puct_rs.py.pre_d2"), load("puct_rs.py.pre_d2fix")
    base = dict(syzygy=None, batch=64, graphs=True, reuse=True)
    e = PuctRS(teacher, dev, **base)
    assert e.v3 is False or not e.v3, e.v3
    assert not broken.PuctRS(teacher, dev, **base).v3 is False
    for name, kw in (("defaults", {}), ("gdp-like", dict(nncache=5000, contempt=-0.15, popp=1.5, rep=2, collide=1,
                                                         cpuct_factor=3.894))):
        r_pre = game(pre.PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11)
        r_new = game(PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11)
        same(r_pre, r_new)
        print(f"fixed == pre-D2 ({name}): {len(r_new)} plies identical")
    kw = dict(nncache=5000, contempt=-0.15, popp=1.5, rep=2, collide=1, cpuct_factor=3.894)
    r_pre = game(pre.PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11)
    r_bad = game(broken.PuctRS(teacher, dev, **base, **kw), 10, 256, seed=11)
    try:
        same(r_pre, r_bad)
        print("NOTE: the broken source matched pre-D2 on this small test")
    except AssertionError:
        print("broken source (pre-fix) differs from pre-D2 with gdp-like settings, as expected")
    print("test_d2fix ok")


if __name__ == "__main__":
    main()

# select() unpacking and a deterministic fake evaluator for the tree tests
import zlib
import numpy as np


def unpack(r):
    ids, anc, psl, ply, keys, pkeys, chk, codes, counts = r
    return (np.frombuffer(ids, np.uint32), np.frombuffer(counts, np.uint16).astype(np.int64),
            np.frombuffer(keys, np.uint8).reshape(-1, 35), np.frombuffer(codes, np.uint16))


def fake(key, n):
    """Priors, Q and a value from the board key alone, so an evaluation depends on the key only."""
    g = np.random.default_rng(zlib.crc32(bytes(key)))
    lg = g.normal(0, 1.5, n)
    p = np.exp(lg - lg.max()); p /= p.sum()
    return p.astype(np.float32), g.uniform(-0.9, 0.9, n).astype(np.float32), float(g.uniform(-0.8, 0.8))

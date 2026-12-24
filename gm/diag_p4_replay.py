"""Claude Opus Round-2 Diagnostic (~3 min on 1 A100 GPU, ~$0.05):
1. Critical-Move Replay (24 positions from v8p4b's 14 & v8p4a's 10 worse games vs v8p3b):
   Compare raw prior P(sf_best), rank(sf_best), entropy, root Q/D AND 1600-sim PuctRS search (best move,
   N(sf_best), Q(sf_best), N(played), Q(played)) across v7 1M, v8p3b, v8p4a, and v8p4b!
2. Bad-Position Pessimism Check (145 positions where SF evaluates Cassini in [-1.00, -0.30]):
   Compare mean Q_net, W_net, D_net, L_net, policy entropy, top1 mass, and P(played_by_p3b) across all 4 nets!
"""
import argparse, json, math, os, sys
import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))

from uci_gm import load  # noqa: E402
from puct_rs import PuctRS  # noqa: E402
from mars_tree import _uci  # noqa: E402
from chessbench_map import board_key  # noqa: E402
from reanalyse_v8 import root_net_eval  # noqa: E402


def replay_board_and_hist(moves):
    b = chess.Board()
    hist_keys = []
    for u in moves:
        hist_keys.append(np.frombuffer(board_key(b.fen()), np.uint8).copy())
        b.push_uci(u)
    return b, hist_keys


def eval_net_on_suite(name, ckpt_path, data, sims=1600, syzygy=None):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eng = PuctRS(
        load(ckpt_path, dev), dev,
        sims=sims, batch=32,
        syzygy=syzygy if (syzygy and os.path.isdir(syzygy)) else None,
        reuse=False, graphs=(dev.type == "cuda"),
        leaf="wdl", q0="fpu", fpu=0.33, ptemp=1.0,
        nncache=65536, sel_mult=1.0,
        tb_tree=5 if (syzygy and os.path.isdir(syzygy)) else 0,
        rep=2, proven=True, hist_cache_k=0,
    )
    eng.warmup()

    # Part A: 24 critical loss positions (raw eval + 1600-sim search)
    crit_out = []
    for it in data["critical"]:
        b, hk = replay_board_and_hist(it["moves"])
        q_net, d_net, p_net = root_net_eval(eng, b, hk)
        sf_b = it["sf_best"]
        pl = it["played"]
        p_sfb = float(p_net.get(sf_b, 0.0))
        p_pl = float(p_net.get(pl, 0.0))
        sp = sorted(p_net.items(), key=lambda kv: -kv[1])
        rank_sfb = next((i + 1 for i, (m, _) in enumerate(sp) if m == sf_b), len(sp))
        probs = np.array(list(p_net.values()), dtype=np.float64)
        probs = probs[probs > 0]
        ent = float(-(probs * np.log(probs)).sum()) if len(probs) else 0.0

        eng._last = None
        mv, info = eng.search(b.copy(), sims=sims)
        n_map, q_map = {}, {}
        if getattr(eng, "last_tree", None) is not None:
            codes, nv, wv = (np.asarray(x) for x in eng.last_tree.root_stats())
            for c, n, w in zip(codes, nv, wv):
                if n > 0:
                    u = _uci(int(c))
                    n_map[u] = int(n)
                    q_map[u] = float(w / n)
        crit_out.append({
            "q_net": round(q_net, 4), "d_net": round(d_net, 4), "ent": round(ent, 4),
            "p_sfb": round(p_sfb, 5), "rank_sfb": rank_sfb, "p_pl": round(p_pl, 5),
            "best": mv.uci() if mv else "", "root_q": round(float(info.get("value", q_net)), 4),
            "n_sfb": n_map.get(sf_b, 0), "q_sfb": round(q_map.get(sf_b, float("nan")), 4) if sf_b in q_map else None,
            "n_pl": n_map.get(pl, 0), "q_pl": round(q_map.get(pl, float("nan")), 4) if pl in q_map else None,
            "tot_n": int(sum(n_map.values())),
        })

    # Part B: 145 bad-position pessimism calibration (raw eval only -> super fast!)
    q_list, d_list, w_list, l_list, ent_list, top1_list = [], [], [], [], [], []
    for it in data["bad_calib"]:
        b, hk = replay_board_and_hist(it["moves"])
        q_net, d_net, p_net = root_net_eval(eng, b, hk)
        w_net = 0.5 * (1.0 + q_net - d_net)
        l_net = 0.5 * (1.0 - q_net - d_net)
        q_list.append(q_net); d_list.append(d_net); w_list.append(w_net); l_list.append(l_net)
        probs = np.array(list(p_net.values()), dtype=np.float64)
        probs = probs[probs > 0]
        ent_list.append(float(-(probs * np.log(probs)).sum()) if len(probs) else 0.0)
        top1_list.append(float(probs.max()) if len(probs) else 0.0)

    bad_stats = {
        "n": len(q_list),
        "mean_q": round(float(np.mean(q_list)), 5),
        "med_q": round(float(np.median(q_list)), 5),
        "mean_w": round(float(np.mean(w_list)), 5),
        "mean_d": round(float(np.mean(d_list)), 5),
        "mean_l": round(float(np.mean(l_list)), 5),
        "mean_ent": round(float(np.mean(ent_list)), 4),
        "mean_top1": round(float(np.mean(top1_list)), 4),
    }
    del eng
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"crit": crit_out, "bad_stats": bad_stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True)
    ap.add_argument("--ckpts", required=True, help="comma-separated name=path pairs")
    ap.add_argument("--sims", type=int, default=1600)
    ap.add_argument("--syzygy", default="/mnt/syzygy")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args()

    data = json.load(open(a.positions, encoding="utf-8"))
    nets = [tuple(x.split("=", 1)) for x in a.ckpts.split(",") if "=" in x]
    res = {}
    for name, path in nets:
        print(f"\nEvaluating {name} ({path})...", flush=True)
        res[name] = eval_net_on_suite(name, path, data, sims=a.sims, syzygy=a.syzygy)
        bs = res[name]["bad_stats"]
        print(
            f"  [{name:6s}] BAD_CALIB (n={bs['n']}): Q={bs['mean_q']:+.4f} (med {bs['med_q']:+.4f}) "
            f"W={bs['mean_w']:.4f} D={bs['mean_d']:.4f} L={bs['mean_l']:.4f} | ent={bs['mean_ent']:.4f} top1={bs['mean_top1']:.4f}",
            flush=True,
        )

    print("\n=== SUMMARY 1: BAD-POSITION PESSIMISM CHECK (SF eval in [-1.00, -0.30]) ===")
    for name, _ in nets:
        bs = res[name]["bad_stats"]
        print(
            f"  {name:6s}: mean_Q={bs['mean_q']:+.4f} med_Q={bs['med_q']:+.4f} "
            f"W={bs['mean_w']:.4f} D={bs['mean_d']:.4f} L={bs['mean_l']:.4f} | ent={bs['mean_ent']:.4f} top1={bs['mean_top1']:.4f}"
        )

    print("\n=== SUMMARY 2: CRITICAL-MOVE REPLAY (v8p4b & v8p4a WORSE GAMES vs v8p3b, 1600 sims) ===")
    p3 = res["v8p3b"]["crit"]
    counts = {"prior_limited": 0, "value_wrong": 0, "both": 0, "other": 0}
    for i, it in enumerate(data["critical"]):
        arm = it["arm"]
        if arm not in res:
            continue
        r3, rx = p3[i], res[arm]["crit"][i]
        # Classify: prior-limited if P(sfb) dropped >=1.8x OR N(sfb) dropped >=2x while p3b gave >=50 visits
        prior_drop = (r3["p_sfb"] > 1e-4 and rx["p_sfb"] < r3["p_sfb"] / 1.8) or (r3["n_sfb"] >= 50 and rx["n_sfb"] < r3["n_sfb"] / 2.0)
        # Value-wrong if rx searched sf_best enough (>=50 visits) OR rated played higher / mis-evaluated root by >0.08
        val_diff = (rx["n_sfb"] >= 50 and rx["q_sfb"] is not None and rx["q_pl"] is not None and rx["q_pl"] > rx["q_sfb"]) or (abs(rx["q_net"] - r3["q_net"]) >= 0.08)
        if prior_drop and val_diff:
            lbl = "both"
        elif prior_drop:
            lbl = "prior_limited"
        elif val_diff:
            lbl = "value_wrong"
        else:
            lbl = "other"
        counts[lbl] += 1
        print(
            f"  {arm:5s} ({it['ch']:2d},{it['gi']}) {it['col']} ply={it['ply']:3d} sf={it['sf_best']:4s}({it['sf_cp_stm']:+4d}) | "
            f"p3b: P={r3['p_sfb']:.3f}(r{r3['rank_sfb']}) N={r3['n_sfb']:4d} best={r3['best']:4s} Qn={r3['q_net']:+.3f} | "
            f"{arm}: P={rx['p_sfb']:.3f}(r{rx['rank_sfb']}) N={rx['n_sfb']:4d} best={rx['best']:4s} Qn={rx['q_net']:+.3f} | [{lbl}]"
        )
    print(f"\nCRITICAL CLASSIFICATION COUNTS (n={len(data['critical'])}): {counts}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"positions": data, "results": res, "counts": counts}, f, indent=1)
    print("Saved:", a.out_json)


if __name__ == "__main__":
    main()

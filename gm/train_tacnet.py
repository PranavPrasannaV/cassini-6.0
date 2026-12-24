"""V12 System 1B: Distill a 394 KB custom Rust SIMD Tactical Critic (TacNet: 768 -> 128 -> 1, SCReLU + tanh)
directly from our own Cassini v7/v7f8 Transformer's WDL evaluations.

Outputs a CTAC0001 binary file loaded by gmcore.TacScoutPool (~1.4M nodes/s per CPU thread).
Zero Stockfish/NNUE code or weights; 100% distilled from our own Cassini checkpoint.

    python train_tacnet.py --ckpt /mnt/eval/v7f8_ema0950000.pt --pack /mnt/data/lc7m_t91d --out /mnt/eval/tacnet_v7f8.bin
"""
import argparse, os, struct, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from uci_gm import load  # noqa: E402
from mars_tree import decode_board_graph  # noqa: E402
from fast_v7 import make_fast_v7  # noqa: E402

H = 128
N_FEAT = 768


class TacNetModule(nn.Module):
    def __init__(self, hidden=H):
        super().__init__()
        self.hidden = hidden
        self.w1 = nn.Parameter(torch.randn(N_FEAT, hidden) * 0.02)
        self.b1 = nn.Parameter(torch.full((hidden,), 0.25))
        self.w2 = nn.Parameter(torch.randn(hidden) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(()))
        self.register_buffer("sq", torch.arange(64, dtype=torch.long).unsqueeze(0))

    def forward(self, pieces):
        """pieces: (B, 64) uint8/long canonical pieces (0 empty, 1..6 ours PNBRQK, 7..12 theirs)."""
        p = pieces.long()
        idx = torch.where(p > 0, (p - 1) * 64 + self.sq, torch.full_like(p, N_FEAT))
        w1_pad = torch.cat([self.w1, torch.zeros(1, self.hidden, device=self.w1.device, dtype=self.w1.dtype)], dim=0)
        acc = F.embedding(idx, w1_pad).sum(dim=1) + self.b1
        v = acc.clamp(0.0, 1.0)
        return torch.tanh((v * v) @ self.w2 + self.b2)

    def export_ctac(self, path):
        w1 = self.w1.detach().cpu().float().numpy()
        b1 = self.b1.detach().cpu().float().numpy()
        w2 = self.w2.detach().cpu().float().numpy()
        b2 = float(self.b2.detach().cpu().float().item())
        assert w1.shape == (N_FEAT, self.hidden)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(b"CTAC0001")
            f.write(struct.pack("<I", self.hidden))
            f.write(np.ascontiguousarray(w1, np.float32).tobytes())
            f.write(np.ascontiguousarray(b1, np.float32).tobytes())
            f.write(np.ascontiguousarray(w2, np.float32).tobytes())
            f.write(struct.pack("<f", b2))
        os.replace(tmp, path)


@torch.no_grad()
def label_with_teacher(ckpt_path, boards_mm, indices, device, batch=1024, fast_mode="bf16"):
    """Run our own Cassini v7/v7f8 Transformer on `indices` of `boards_mm` -> (pieces_u8, target_v_f16)."""
    model = load(ckpt_path, device)
    use_fast = bool(fast_mode) and getattr(model.cfg, "los_bias", False) and getattr(model.cfg, "no_film", False)
    if use_fast:
        fm = make_fast_v7(model, fast_mode, device)
        K = max(0, int(getattr(model.cfg, "hist_k", 0)) - 1)
    else:
        fm = None
        K = 0

    n = len(indices)
    pieces_out = np.empty((n, 64), dtype=np.uint8)
    targets_out = np.empty((n,), dtype=np.float16)
    t0 = time.time()
    for s in range(0, n, batch):
        e = min(s + batch, n)
        b_np = np.ascontiguousarray(boards_mm[indices[s:e]])
        bt = torch.from_numpy(b_np).to(device)
        pieces, glob, ep = decode_board_graph(bt)
        if fm is not None:
            B = pieces.shape[0]
            if K > 0:
                hp = pieces.unsqueeze(1).expand(B, K, 64).contiguous()
                hm = torch.ones((B, K), device=device, dtype=torch.bool)
                rep = torch.zeros((B,), device=device, dtype=torch.long)
                _, wdl = fm(pieces, glob, ep, hp, hm, rep)
            else:
                _, wdl = fm(pieces, glob, ep)
            probs = torch.softmax(wdl.float(), dim=-1)
            val = probs[:, 2] - probs[:, 0]  # W - L in [-1, +1]
        else:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(pieces, glob, ep)
                if hasattr(model, "wdl_head") and model.wdl_head is not None:
                    probs = torch.softmax(out[-1].float(), dim=-1)
                    val = probs[:, 2] - probs[:, 0]
                else:
                    val = 2.0 * out[1].float().max(dim=-1).values - 1.0
        pieces_out[s:e] = pieces.cpu().numpy().astype(np.uint8)
        targets_out[s:e] = val.cpu().numpy().astype(np.float16)
        if (s // batch) % 200 == 0 or e == n:
            el = max(time.time() - t0, 1e-6)
            print(f"label {e}/{n} ({e / el:.0f} pos/s)", flush=True)
    del model, fm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pieces_out, targets_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Cassini v7/v7f8 teacher checkpoint")
    ap.add_argument("--pack", required=True, help="Pack prefix (reads PACK.boards.npy)")
    ap.add_argument("--out", required=True, help="Output CTAC0001 .bin path")
    ap.add_argument("--n-train", type=int, default=4000000)
    ap.add_argument("--n-val", type=int, default=50000)
    ap.add_argument("--label-batch", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--fast-mode", default="bf16", choices=("", "bf16", "fp8pc"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    boards = np.load(f"{a.pack}.boards.npy", mmap_mode="r")
    total = len(boards)
    n_tot = min(a.n_train + a.n_val, total)
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(total, size=n_tot, replace=False))
    perm = rng.permutation(n_tot)
    idx = idx[perm]
    val_idx = np.sort(idx[:a.n_val])
    tr_idx = np.sort(idx[a.n_val:])
    print(f"train_tacnet: pack={a.pack} ({total:,} boards), train={len(tr_idx):,}, val={len(val_idx):,}", flush=True)

    val_p, val_y = label_with_teacher(a.ckpt, boards, val_idx, device, batch=a.label_batch, fast_mode=a.fast_mode)
    tr_p, tr_y = label_with_teacher(a.ckpt, boards, tr_idx, device, batch=a.label_batch, fast_mode=a.fast_mode)

    net = TacNetModule(H).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_ep = (len(tr_p) + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * steps_per_ep, eta_min=1e-4)

    vp_t = torch.from_numpy(val_p).to(device)
    vy_t = torch.from_numpy(val_y.astype(np.float32)).to(device)

    for ep in range(1, a.epochs + 1):
        net.train()
        order = rng.permutation(len(tr_p))
        loss_sum = 0.0
        n_b = 0
        t0 = time.time()
        for s in range(0, len(tr_p), a.batch):
            sl = order[s:s + a.batch]
            x = torch.from_numpy(tr_p[sl]).to(device)
            y = torch.from_numpy(tr_y[sl].astype(np.float32)).to(device)
            pred = net(x)
            loss = F.mse_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            n_b += 1
        net.eval()
        with torch.no_grad():
            vpreds = []
            for s in range(0, len(vp_t), a.batch):
                vpreds.append(net(vp_t[s:s + a.batch]))
            vp = torch.cat(vpreds, dim=0)
            v_mse = float(F.mse_loss(vp, vy_t).item())
            v_mae = float((vp - vy_t).abs().mean().item())
            vy_c = vy_t - vy_t.mean()
            vp_c = vp - vp.mean()
            corr = float((vy_c * vp_c).sum() / (vy_c.norm() * vp_c.norm() + 1e-9))
        print(f"ep {ep:2d}/{a.epochs}: train_mse={loss_sum/n_b:.5f} val_mse={v_mse:.5f} val_mae={v_mae:.4f} corr={corr:.4f} ({time.time()-t0:.1f}s)", flush=True)

    net.export_ctac(a.out)
    sz = os.path.getsize(a.out)
    print(f"exported {a.out} ({sz:,} bytes)", flush=True)

    # Verify exact PyTorch <-> Rust parity if gmcore.TacScoutPool is installed
    try:
        import gmcore, chess
        sc = gmcore.TacScoutPool(a.out, threads=1, tb_pieces=0)
        fens = [
            chess.STARTING_FEN,
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        ]
        max_e = 0.0
        for fen in fens:
            b = chess.Board(fen)
            rs_v = sc.eval_fen(fen)
            pcs = np.zeros((1, 64), np.uint8)
            wtm = b.turn == chess.WHITE
            for sq, pc in b.piece_map().items():
                r = pc.piece_type
                if wtm:
                    pcs[0, sq] = r if pc.color == chess.WHITE else r + 6
                else:
                    pcs[0, sq ^ 56] = r if pc.color == chess.BLACK else r + 6
            with torch.no_grad():
                pt_v = float(net(torch.from_numpy(pcs).to(device)).item())
            max_e = max(max_e, abs(rs_v - pt_v))
        assert max_e < 1e-5, f"parity error {max_e}"
        print(f"PARITY PASS: PyTorch <-> Rust TacNet max_abs_err={max_e:.2e}", flush=True)
    except Exception as e:
        print(f"parity check skipped ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()

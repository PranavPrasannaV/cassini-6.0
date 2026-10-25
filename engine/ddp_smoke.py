"""
DDP smoke test on CPU (gloo, 2 processes). Checks:
  1. process group init and per-rank device selection,
  2. eval path: DDP-wrapped ChessMamba forward/backward and the synchronized NaN skip,
  3. dynamics path: gradient sync through _DynamicsShim (DDP only syncs grads for
     calls routed through the wrapped module's forward),
  4. after an optimizer step on different per-rank batches, parameters are
     identical across ranks,
  5. rank-0-only checkpointing.

Run:  python ddp_smoke.py   (spawns 2 processes with a file-store rendezvous, which
                             avoids the Windows torchrun TCPStore/libuv issue;
                             real training uses torchrun + nccl)
Pass: prints "DDP SMOKE: ALL RANKS PASSED" (rank 0) and exits 0.
"""

import os
import sys
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as tmp_mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def param_fingerprint(module):
    with torch.no_grad():
        return float(sum(p.float().sum() for p in module.parameters()))


def assert_same_across_ranks(value, label):
    t = torch.tensor([value], dtype=torch.float64)
    gathered = [torch.zeros_like(t) for _ in range(ddp_world())]
    dist.all_gather(gathered, t)
    vals = [float(g) for g in gathered]
    assert max(vals) - min(vals) < 1e-6, f"{label} diverged across ranks: {vals}"


def worker(rank, world, store_path):
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["USE_LIBUV"] = "0"          # Windows torch builds lack libuv
    os.environ["MASTER_ADDR"] = "127.0.0.1"  # avoid hostname-based gloo device
    # import after the env is set so train.py's ddp_* helpers see the right world
    from train import (ddp_world, ddp_rank, is_main, ddp_wrap, ddp_all_skip,
                       make_warmup_cosine, hl_gauss_targets, _DynamicsShim)
    from mamba import MambaConfig
    from model import ChessMamba
    from search_mamba import SearchMamba, SearchMambaConfig
    from encoding import encoder, ACTION_SPACE
    globals().update(locals())   # expose imports to the module-level helpers

    dist.init_process_group("gloo", init_method=f"file:///{store_path}",
                            rank=rank, world_size=world)
    torch.manual_seed(1234)                    # same init on all ranks
    device = "cpu"
    vocab = encoder.vocab_size() + 100

    ecfg = MambaConfig(d_model=32, n_layer=1, d_state=8, n_track_state=2,
                       mimo_p=2, vocab_size=vocab, bidirectional=True)
    net = ChessMamba(ecfg, action_space=ACTION_SPACE).to(device)
    fwd = ddp_wrap(net, device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    sched = make_warmup_cosine(opt, total_steps=10, base_lr=1e-3)
    assert_same_across_ranks(param_fingerprint(net), "eval init")

    torch.manual_seed(4321 + rank)             # different per-rank batches
    x = torch.randint(1, vocab - 100, (2, 40))
    out = fwd(x, return_dict=True)
    tgt = hl_gauss_targets(torch.rand(2) * 2 - 1, out["value_logits"].shape[-1])
    loss = (-(tgt * torch.log_softmax(out["value_logits"].float(), -1)).sum(-1).mean()
            + out["policy"].float().pow(2).mean() * 1e-4)
    assert not ddp_all_skip(not torch.isfinite(loss).item(), device)
    loss.backward()
    opt.step(); sched.step()
    # different data, identical params after the step
    assert_same_across_ranks(param_fingerprint(net), "eval params after step")
    if is_main():
        print("  [PASS] eval DDP: grad sync + synced skip + identical params")

    # dynamics path, through the shim
    torch.manual_seed(1234)
    scfg = SearchMambaConfig(d_model=32, n_layer=1, d_state=8, n_track_state=2,
                             mimo_p=2, vocab_size=vocab, bidirectional=False)
    sm = SearchMamba(scfg, vocab_size=vocab, eval_dim=32, value_bins=64).to(device)
    shim = ddp_wrap(_DynamicsShim(sm), device)
    opt2 = torch.optim.AdamW(sm.parameters(), lr=1e-3)
    assert_same_across_ranks(param_fingerprint(sm), "search init")

    torch.manual_seed(8765 + rank)
    board = torch.randint(1, vocab - 100, (2, 30))
    moves = torch.randint(1, vocab - 100, (2, 4))
    v_raw, cont, feats, root_cont = shim(board, moves)
    assert v_raw.shape == (2, 4, 64), v_raw.shape
    assert root_cont.shape[0] == 2, root_cont.shape   # primed-state cont logits
    tgt = hl_gauss_targets(torch.rand(2, 4) * 2 - 1, 64)
    lp = torch.log_softmax(v_raw.float(), -1)
    loss2 = (-(tgt * lp).sum(-1).mean() + cont.float().pow(2).mean() * 1e-5
             + feats.float().pow(2).mean() * 1e-5
             + root_cont.float().pow(2).mean() * 1e-5)
    loss2.backward()
    # gradients on the value head show the shim carried the graph
    g = sum(p.grad.abs().sum() for p in sm.value_head.parameters()
            if p.grad is not None)
    assert float(g) > 0, "no gradient reached the value head through the shim"
    opt2.step()
    assert_same_across_ranks(param_fingerprint(sm), "search params after step")
    if is_main():
        print("  [PASS] dynamics DDP: shim grad sync + identical params")

    tmp = os.path.join(tempfile.gettempdir(), f"ddp_smoke_ckpt_{os.getppid()}.pt")
    if is_main():
        sm.save_pretrained(tmp)
    dist.barrier()
    assert os.path.exists(tmp), "rank-0 checkpoint missing"
    reloaded = SearchMamba.from_pretrained(tmp, device="cpu")
    assert reloaded.value_bins == 64
    if is_main():
        os.remove(tmp)
        cfg = tmp.replace(".pt", "_config.json")
        if os.path.exists(cfg):
            os.remove(cfg)
        print("  [PASS] rank-0 checkpoint save/reload (value_bins persisted)")
        print("DDP SMOKE: ALL RANKS PASSED")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    world = 2
    store = os.path.join(tempfile.gettempdir(),
                         f"ddp_smoke_store_{os.getpid()}").replace("\\", "/")
    if os.path.exists(store):
        os.remove(store)
    tmp_mp.spawn(worker, args=(world, store), nprocs=world, join=True)
    if os.path.exists(store):
        os.remove(store)

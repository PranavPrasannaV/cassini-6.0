"""Measure held-out top-1/top-5 move accuracy of the current checkpoint while training runs.

The training loop validates only after a full uninterrupted epoch, which spot preemptions can
postpone. This shares the GPU with training for a few minutes and uses the same seeded val split.
The default 300 batches x 512 = 153,600 positions puts top-1 within about +-0.2%.

    cd ~/cm && python3 val_gate.py --data ~/training70m_final --triton
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from mamba import MambaConfig
from model import ChessMamba
from encoding import ACTION_SPACE
from data.dataset import create_dataloaders


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", default="chess_mamba.pt")
    p.add_argument("--config", default="chess_mamba_config.json")
    p.add_argument("--batches", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--triton", action="store_true",
                   help="use the fused Triton scan kernel (omit on GPUs where it "
                        "has not been verified)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cd = json.load(open(args.config))
    cfg = MambaConfig(**{k: v for k, v in cd.items()
                         if k in MambaConfig.__dataclass_fields__})
    cfg.use_triton_scan = bool(args.triton and device == "cuda")

    model = ChessMamba(cfg, action_space=ACTION_SPACE).to(device)
    sd = torch.load(args.ckpt, map_location=device, weights_only=True)
    if any(k.startswith("_orig_mod.") for k in sd):     # compile-wrapper ckpts
        sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v
              for k, v in sd.items()}
    model.load_state_dict_compat(sd)
    model.eval()

    # same seeded split as training, so the same held-out positions
    _, val_loader = create_dataloaders(args.data, batch_size=args.batch_size,
                                       num_workers=4, val_split=0.02)
    c1 = c5 = npos = 0
    amp = device == "cuda"
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp,
                                             dtype=torch.bfloat16):
        for i, batch in enumerate(val_loader):
            if i >= args.batches:
                break
            inputs = batch["input_ids"].to(device)
            best = batch["best_move"].to(device)
            nonpad = (inputs != 0).any(dim=0)           # same trim as training
            if bool(nonpad.any()):
                inputs = inputs[:, :int(nonpad.nonzero().max().item()) + 1]
            logits = model(inputs)[0]
            c1 += (logits.argmax(-1) == best).sum().item()
            c5 += (logits.topk(5, dim=-1).indices
                   == best.unsqueeze(-1)).any(-1).sum().item()
            npos += inputs.shape[0]
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{args.batches} | top1 {c1/npos:.1%} "
                      f"| top5 {c5/npos:.1%}", flush=True)

    print("=" * 56)
    print(f"VAL GATE: top1 {c1/max(npos,1):.2%} | top5 {c5/max(npos,1):.2%} "
          f"| n={npos:,} held-out positions")
    print("  gate: >=30% proceed | >=35% strong (1 epoch may suffice)")
    print("=" * 56)


if __name__ == "__main__":
    main()

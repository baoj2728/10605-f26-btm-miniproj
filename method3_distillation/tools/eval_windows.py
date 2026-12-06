"""
Per-window losses for paired bootstrap intervals. Same computation as create_submission.file_loss
(non-overlapping 2,048-token windows, mean next-token cross-entropy in nats, bf16 autocast on CUDA), but it
keeps every window's loss instead of only the mean.

    python3 method3_distillation/tools/eval_windows.py runs/distill --out runs/distill/eval/dev.json             # an output dir
    python3 method3_distillation/tools/eval_windows.py models/generalist.bin --out runs/baselines/generalist.json  # a checkpoint
    python3 method3_distillation/tools/eval_windows.py runs/abl_a0.5 --split heldout --windows 128 --out ...      # held-out pool tail

Writes <out> (JSON: per-domain means and the mean over domains) and <out minus .json>.npz (per-window
losses, one array per domain). Run one model per process: it imports that model's model_def.py.
On MPS/CPU it runs in fp32 (bf16 autocast on MPS gives wrong losses).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
import create_submission as cs  # noqa: E402  reuse logits_of, T, VOCAB, DOMAINS
import data  # noqa: E402
import gpt  # noqa: E402


@torch.no_grad()
def window_losses(model, tokens, batch, device):
    """Mean next-token cross-entropy of each non-overlapping T-token window (one value per window)."""
    T, V = cs.T, cs.VOCAB
    n = (len(tokens) - 1) // T
    tokens = torch.from_numpy(tokens[:n * T + 1].astype("int64")).to(device)
    out = []
    for start in range(0, n, batch):
        b = min(batch, n - start)
        chunk = tokens[start * T:(start + b) * T + 1]
        x, y = chunk[:-1].view(b, T), chunk[1:].view(b, T)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = cs.logits_of(model, x)
        ce = F.cross_entropy(logits[..., :V].float().reshape(-1, V), y.reshape(-1), reduction="none")
        out.append(ce.view(b, T).mean(dim=1).cpu())
    return torch.cat(out).numpy()


def load(path, device):
    if path.endswith(".bin"):
        return gpt.load(path, device)
    sys.path.insert(0, os.path.abspath(path))
    import model_def  # the solution's own model definition
    return model_def.load_model(path, device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="an output directory with model_def.py, or a checkpoint .bin")
    parser.add_argument("--out", required=True, help="JSON path; the .npz of per-window losses goes next to it")
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev",
                        help="dev/<domain>.bin, or the last --holdout tokens of pool/<domain>.bin")
    parser.add_argument("--holdout", type=int, default=1_000_000)
    parser.add_argument("--windows", type=int, default=0, help="only the first N windows per domain (0: all)")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    model = load(args.model, args.device)
    losses = {}
    for d in cs.DOMAINS:
        if args.split == "dev":
            tokens = data.read_tokens(os.path.join(ROOT, "dev", f"{d}.bin"))
        else:
            tokens = data.read_tokens(os.path.join(ROOT, "pool", f"{d}.bin"))[-args.holdout:]
        if args.windows:
            tokens = tokens[:args.windows * cs.T + 1]
        losses[d] = window_losses(model, tokens, args.batch, args.device)
    means = {d: float(v.mean()) for d, v in losses.items()}
    result = {"model": args.model, "split": args.split, "windows": {d: len(v) for d, v in losses.items()},
              "losses": means, "mean": sum(means.values()) / len(means), "device": args.device}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    np.savez(args.out[:-5] if args.out.endswith(".json") else args.out, **losses)
    print(f"{args.split} {args.model}: " + " | ".join(f"{d} {v:.4f}" for d, v in means.items())
          + f" | mean {result['mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()

"""
Activation-Informed Merging (AIM) of the four domain experts. No gradient training.

    python3 method2_aim_merge/aim_merge.py --out runs/aim                 # merge with the default settings
    python3 method2_aim_merge/aim_merge.py --out runs/aim --eval holdout  # also score on held-out pool text
    python3 code/create_submission.py runs/aim                            # check and score on dev

Procedure:
  1. Domain-specific changes: each expert's weights minus the reference model's weights
     (the generalist by default; or the seed). Optionally balanced to equal size (--balance) and
     multiplied per expert (--expert-weights).
  2. Calibration: a fixed, seeded sample of pool windows (equal per domain) is run through the anchor
     model (or through each expert on its own domain); forward hooks record the mean absolute value of
     every input channel of every linear layer in the 12 blocks.
  3. Importance scores: each layer's channel averages divided by that layer's largest one (0..1),
     optionally raised to --power, applied to every weight that reads from that channel (a column).
  4. AIM relaxation on the hidden linear weights:
        merged = anchor + (1 - importance * (1 - omega)) * strength * sum of changes
     omega = 0 fully protects the most important channel; omega = 1 is the plain merge.
  5. Token embedding (wte, tied to the output layer). Its input is the one-hot token, so a row's
     activation is how often its token occurs. --emb-mode contrastive gives each expert's change to
     row v the weight p(domain | v) ** --emb-power, with p from token counts in the four pools (equal
     prior): an expert moves the tokens of its own domain and leaves shared tokens to the anchor.
     --emb-mode full adds the plain sum, none keeps the anchor's rows. Scaled by --emb-strength.
  6. Everything else (wpe, LayerNorms, biases): --other-strength * sum of changes.
  7. Save in the provided format under the seed header (keeps the muP fields), bf16.

Setting --emb-mode full and --emb-strength / --other-strength equal to --strength gives the original
AIM merge (one strength everywhere). Strength 0 everywhere is exactly the anchor.

Held-out data: the last --holdout-tokens of every pool are never used for calibration or token counts,
so --eval holdout can be used to choose settings without touching dev. --eval dev writes per-window dev
losses for the paired bootstrap; use dev only to compare and choose, never to train.
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "code"), os.path.join(ROOT, "solutions")]
import data  # noqa: E402
import gpt  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]
LINEARS = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")  # the hidden matrices in each block
VOCAB = 50257


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--root", default=ROOT, help="repository root (models/, pool/, dev/)")
    # the tuned settings
    p.add_argument("--strength", type=float, default=0.03,
                   help="multiplier on the summed expert changes in the hidden linear layers")
    p.add_argument("--omega", type=float, default=0.0, help="AIM protection: 0 = full, 1 = none (plain merge)")
    p.add_argument("--emb-mode", choices=["contrastive", "full", "none"], default="contrastive",
                   help="token embedding: per-token domain weights, plain sum, or anchor kept")
    p.add_argument("--emb-strength", type=float, default=0.25, help="multiplier on the token embedding changes")
    p.add_argument("--emb-power", type=float, default=2.0, help="p(domain | token) ** power (contrastive mode)")
    p.add_argument("--other-strength", type=float, default=0.0,
                   help="multiplier on the changes to wpe, LayerNorms and biases")
    p.add_argument("--balance", choices=["none", "norm", "norm-layer"], default="none",
                   help="scale each expert's change to the mean size of the four (whole model or per tensor)")
    p.add_argument("--expert-weights", default="1,1,0.25,1", help="per-expert multipliers: math,code,medicine,history")
    # ablations
    p.add_argument("--anchor", choices=["generalist", "seed"], default="generalist",
                   help="model whose weights are kept where channels are important")
    p.add_argument("--reference", choices=["generalist", "seed"], default="generalist",
                   help="model subtracted from each expert to get its change")
    p.add_argument("--saliency", choices=["anchor", "experts"], default="anchor",
                   help="anchor: anchor model on all domains; experts: each expert on its own domain")
    p.add_argument("--combine", choices=["mean", "max"], default="mean",
                   help="how expert importance scores are combined (with --saliency experts)")
    p.add_argument("--power", type=float, default=1.0, help="importance ** power (>1 sharpens)")
    p.add_argument("--aim-on", choices=["all", "mlp", "attn", "none"], default="all",
                   help="which linear layers get the AIM relaxation")
    # calibration
    p.add_argument("--calib-windows", type=int, default=128, help="calibration windows per domain")
    p.add_argument("--calib-len", type=int, default=2048, help="tokens per calibration window")
    p.add_argument("--holdout-tokens", type=int, default=1_000_000,
                   help="pool tail kept out of calibration and token counts")
    p.add_argument("--batch", type=int, default=8, help="windows per forward pass")
    p.add_argument("--seed", type=int, default=0)
    # evaluation (optional; not part of the recipe's output)
    p.add_argument("--eval", choices=["none", "holdout", "dev"], default="none")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


# ---- calibration ------------------------------------------------------------------------------------

def calibration_windows(pool, n, length, holdout, rng):
    """n random windows of `length` tokens from the pool, excluding its last `holdout` tokens."""
    usable = len(pool) - holdout
    assert usable > length, "pool too small for this window length and holdout"
    starts = rng.integers(0, usable - length, size=n)
    return np.stack([pool[s:s + length] for s in starts]).astype(np.int64)


@torch.no_grad()
def channel_magnitudes(model, windows, batch, device):
    """{linear name: mean |input| per input channel (float32, on CPU)} over every token of `windows`."""
    sums, counts, hooks = {}, {}, []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name.endswith(LINEARS) and name.startswith("transformer.h."):
            def hook(mod, inputs, _out, name=name):
                x = inputs[0].detach().float().abs()
                s = x.reshape(-1, x.shape[-1]).sum(0)
                sums[name] = sums.get(name, 0) + s
                counts[name] = counts.get(name, 0) + x.numel() // x.shape[-1]
            hooks.append(module.register_forward_hook(hook))
    use_autocast = device.startswith("cuda")
    for i in range(0, len(windows), batch):
        x = torch.from_numpy(windows[i:i + batch]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            model(x)
    for h in hooks:
        h.remove()
    return {name: (sums[name] / counts[name]).cpu() for name in sums}


def normalize(mags, power):
    """Each layer divided by its largest channel, then raised to `power`: scores in [0, 1]."""
    return {k: (v / v.max().clamp_min(1e-12)) ** power for k, v in mags.items()}


def token_domain_weights(pools, holdout, rows, power):
    """{domain: p(domain | token) ** power} per embedding row, from token counts in each pool (excluding
    the held-out tail), each domain's counts normalized to sum 1 (equal prior). Unseen tokens get 0."""
    freq = {d: torch.from_numpy(np.bincount(pool[:len(pool) - holdout].astype(np.int64), minlength=rows)
                                .astype(np.float64)) for d, pool in pools.items()}
    freq = {d: f / f.sum() for d, f in freq.items()}
    total = sum(freq.values()).clamp_min(1e-30)
    return {d: (f / total).float() ** power for d, f in freq.items()}


# ---- evaluation (same windows and loss as code/create_submission.py, but keeps every window) ---------

@torch.no_grad()
def window_losses(model, tokens, batch, device, T=2048):
    n = (len(tokens) - 1) // T
    tokens = torch.from_numpy(tokens[:n * T + 1].astype(np.int64)).to(device)
    out = []
    for start in range(0, n, batch):
        b = min(batch, n - start)
        chunk = tokens[start * T:(start + b) * T + 1]
        x, y = chunk[:-1].view(b, T), chunk[1:].view(b, T)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            logits = model(x)
        loss = F.cross_entropy(logits[..., :VOCAB].float().reshape(-1, VOCAB), y.reshape(-1), reduction="none")
        out.append(loss.view(b, T).mean(1).cpu())
    return torch.cat(out).numpy()


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check nvidia-smi, and install torch==2.10.0 as in the README")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "train.log"), "w")
    start = time.time()

    def log(msg):
        line = f"[{time.time() - start:7.1f}s] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"settings: {json.dumps(vars(args))}")
    models = os.path.join(args.root, "models")

    # ---- 1. Load every checkpoint as float32 tensors ---------------------------------------------------
    seed_header, seed = gpt.read_checkpoint(os.path.join(models, "seed.bin"))
    _, generalist = gpt.read_checkpoint(os.path.join(models, "generalist.bin"))
    experts = {d: gpt.read_checkpoint(os.path.join(models, f"expert_{d}.bin"))[1] for d in DOMAINS}
    by_name = {"seed": seed, "generalist": generalist}
    anchor, reference = by_name[args.anchor], by_name[args.reference]
    log(f"loaded seed, generalist and {len(experts)} experts; anchor={args.anchor} reference={args.reference}")

    # ---- 2. Per-expert coefficients: expert weights, times the balancing factor ----------------------
    weights = [float(w) for w in args.expert_weights.split(",")]
    assert len(weights) == len(DOMAINS), "--expert-weights needs 4 values: math,code,medicine,history"
    weights = dict(zip(DOMAINS, weights))
    delta = lambda d, name: experts[d][name] - reference[name]  # noqa: E731
    if args.balance == "norm":
        size = {d: sum(float(delta(d, n).double().pow(2).sum()) for n in seed) ** 0.5 for d in DOMAINS}
        mean = np.mean(list(size.values()))
        weights = {d: weights[d] * mean / size[d] for d in DOMAINS}
        log("balance norm: " + " ".join(f"{d} x{mean / size[d]:.3f}" for d in DOMAINS))

    def combined(name, strength, row_weights=None):
        """strength * sum over experts of coefficient * (expert - reference), for one tensor."""
        deltas = {d: delta(d, name) for d in DOMAINS}
        coef = dict(weights)
        if args.balance == "norm-layer":
            size = {d: float(deltas[d].norm()) for d in DOMAINS}
            mean = np.mean(list(size.values()))
            coef = {d: coef[d] * mean / max(size[d], 1e-12) for d in DOMAINS}
        if row_weights is None:
            return strength * sum(coef[d] * deltas[d] for d in DOMAINS)
        return strength * sum(coef[d] * row_weights[d][:, None] * deltas[d] for d in DOMAINS)

    # ---- 3. Calibration and importance scores; token counts for the embedding --------------------------
    importance, emb_weights = {}, None
    need_calib = args.aim_on != "none" and args.omega < 1.0 and args.strength != 0
    need_counts = args.emb_mode == "contrastive" and args.emb_strength != 0
    if need_calib or need_counts:
        pools = {d: data.read_tokens(os.path.join(args.root, "pool", f"{d}.bin")) for d in DOMAINS}
    if need_counts:
        rows = seed["transformer.wte.weight"].shape[0]
        emb_weights = token_domain_weights(pools, args.holdout_tokens, rows, args.emb_power)
        seen = int((sum(emb_weights.values()) > 0).sum())
        log(f"token counts: {seen} of {rows} embedding rows seen in the pools; p(domain | token) ** {args.emb_power}")
    if need_calib:
        windows = {d: calibration_windows(pools[d], args.calib_windows, args.calib_len, args.holdout_tokens, rng)
                   for d in DOMAINS}
        if args.saliency == "anchor":
            model = gpt.load(os.path.join(models, f"{args.anchor}.bin"), args.device)
            importance = normalize(channel_magnitudes(model, np.concatenate([windows[d] for d in DOMAINS]),
                                                      args.batch, args.device), args.power)
            del model
        else:
            per_expert = []
            for d in DOMAINS:
                model = gpt.load(os.path.join(models, f"expert_{d}.bin"), args.device)
                per_expert.append(normalize(channel_magnitudes(model, windows[d], args.batch, args.device), args.power))
                del model
            stack = lambda k: torch.stack([s[k] for s in per_expert])  # noqa: E731
            importance = {k: stack(k).mean(0) if args.combine == "mean" else stack(k).amax(0) for k in per_expert[0]}
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"calibration: {args.calib_windows} x {args.calib_len} tokens per domain, {len(importance)} layers")

    # ---- 4-6. AIM on the chosen linear weights; embedding and the rest as configured -----------------
    wanted = {"all": LINEARS, "mlp": LINEARS[2:], "attn": LINEARS[:2], "none": ()}[args.aim_on]
    merged, kept = {}, []
    for name in seed:
        layer = name[:-len(".weight")] if name.endswith(".weight") else None
        if name == "transformer.wte.weight":
            merged[name] = anchor[name] if args.emb_mode == "none" else \
                anchor[name] + combined(name, args.emb_strength, emb_weights)
        elif layer is not None and layer.startswith("transformer.h.") and layer.endswith(LINEARS):
            change = combined(name, args.strength)
            if layer in importance and layer.endswith(wanted):
                scale = 1.0 - importance[layer] * (1.0 - args.omega)  # one value per input channel
                change = scale[None, :] * change  # weights are [out, in]: columns
                kept.append(float(1.0 - scale.mean()))
            merged[name] = anchor[name] + change
        else:
            merged[name] = anchor[name] + combined(name, args.other_strength)
    if kept:
        log(f"AIM on {len(kept)} matrices; mean share of change held back {np.mean(kept):.3f}")

    # ---- 6. Save in the provided format, and the model definition -------------------------------------
    gpt.write_checkpoint(os.path.join(args.out, "model.bin"), seed_header, merged)
    shutil.copy(os.path.join(args.root, "solutions", "gpt_model_def.py"), os.path.join(args.out, "model_def.py"))
    with open(os.path.join(args.out, "settings.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    log(f"saved {args.out}/model.bin and model_def.py")

    # ---- optional: per-window losses for choosing settings (holdout) or the bootstrap (dev) -----------
    if args.eval != "none":
        model = gpt.load(os.path.join(args.out, "model.bin"), args.device)
        scores = {}
        for d in DOMAINS:
            if args.eval == "holdout":
                tokens = data.read_tokens(os.path.join(args.root, "pool", f"{d}.bin"))[-args.holdout_tokens:]
            else:
                tokens = data.read_tokens(os.path.join(args.root, "dev", f"{d}.bin"))
            losses = window_losses(model, tokens, args.batch, args.device)
            np.save(os.path.join(args.out, f"{args.eval}_window_losses_{d}.npy"), losses)
            scores[d] = float(losses.mean())
        scores["mean"] = float(np.mean([scores[d] for d in DOMAINS]))
        log(f"{args.eval} loss: " + " ".join(f"{k} {v:.4f}" for k, v in scores.items()))
        with open(os.path.join(args.out, f"{args.eval}_scores.json"), "w") as f:
            json.dump(scores, f, indent=1)


if __name__ == "__main__":
    main()

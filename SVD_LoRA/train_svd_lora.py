"""
End-to-end training script for Top-1 Causal-EMA Routed SVD-LoRA.

    python3 solutions/train_svd_lora.py --out runs/svd_lora
    python3 code/create_submission.py runs/svd_lora
"""

import argparse
import os
import shutil
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "code"), os.path.join(ROOT, "solutions")]
import data  # noqa: E402
import gpt  # noqa: E402
from svd_lora_model_def import SVDLoRAConfig, SVDLoRAGPT  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]
ADAPTED_SUFFIXES = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--rank", type=int, default=128, help="SVD-LoRA rank per expert")
    p.add_argument("--ema-alpha", type=float, default=0.9, help="causal EMA decay for router")
    p.add_argument("--router-steps", type=int, default=150, help="Stage 1: router-only warmup steps")
    p.add_argument("--joint-steps", type=int, default=1200, help="Stage 2: joint fine-tuning steps")
    p.add_argument("--batch-size", type=int, default=32, help="sequences of 2,048 tokens per step")
    p.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass")
    p.add_argument("--router-lr", type=float, default=2e-3, help="Stage 1 router LR")
    p.add_argument("--lora-lr", type=float, default=2e-4, help="Stage 2 LoRA + router peak LR")
    p.add_argument("--base-lr-scale", type=float, default=0.1, help="base LR multiplier (0.0 freezes base)")
    p.add_argument("--router-aux-weight", type=float, default=0.1, help="supervised domain CE weight on router")
    p.add_argument("--weight-decay", type=float, default=0.3816, help="muP weight decay for base model")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def init_from_checkpoints(model: SVDLoRAGPT, device: str, log):
    """Load generalist into base, then initialize 4 LoRA experts via truncated SVD of (W_expert - W_generalist)."""
    _, gen_params = gpt.read_checkpoint(os.path.join(ROOT, "models", "generalist.bin"))
    expert_params = [gpt.read_checkpoint(os.path.join(ROOT, "models", f"expert_{d}.bin"))[1] for d in DOMAINS]

    # 1. Load shared base weights from generalist
    model.transformer.wte.weight.copy_(gen_params["transformer.wte.weight"][:model.config.vocab_size])
    model.transformer.wpe.weight.copy_(gen_params["transformer.wpe.weight"])
    model.transformer.ln_f.weight.copy_(gen_params["transformer.ln_f.weight"])
    model.transformer.ln_f.bias.copy_(gen_params["transformer.ln_f.bias"])

    rank = model.config.lora_rank
    t0 = time.time()
    for i, block in enumerate(model.transformer.h):
        prefix = f"transformer.h.{i}"
        block.ln_1.weight.copy_(gen_params[f"{prefix}.ln_1.weight"])
        block.ln_1.bias.copy_(gen_params[f"{prefix}.ln_1.bias"])
        block.ln_2.weight.copy_(gen_params[f"{prefix}.ln_2.weight"])
        block.ln_2.bias.copy_(gen_params[f"{prefix}.ln_2.bias"])

        for suffix in ADAPTED_SUFFIXES:
            submod_name, layer_name = suffix.split(".")
            layer = getattr(getattr(block, submod_name), layer_name)
            w_key, b_key = f"{prefix}.{suffix}.weight", f"{prefix}.{suffix}.bias"
            w_base = gen_params[w_key].to(device)
            layer.base.weight.copy_(w_base)
            layer.base.bias.copy_(gen_params[b_key])

            # Truncated SVD for each expert delta
            for k in range(len(DOMAINS)):
                delta = expert_params[k][w_key].to(device) - w_base
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                s_sqrt = S[:rank].sqrt()
                # B: [out, r], A: [r, in] so B @ A approximates delta
                layer.lora_B[k].copy_(U[:, :rank] * s_sqrt.unsqueeze(0))
                layer.lora_A[k].copy_(s_sqrt.unsqueeze(1) * Vh[:rank, :])

    log(f"SVD-LoRA init (rank={rank}) finished in {time.time() - t0:.1f}s")


def build_optimizer_groups(model: SVDLoRAGPT, weight_decay: float, base_lr_scale: float, train_lora: bool):
    """Separate muP groups for base weights, plus dedicated groups for LoRA and routers."""
    w = model.config.width_mult
    base_hidden, base_emb, base_vec, lora_params, router_params = [], [], [], [], []

    for name, p in model.named_parameters():
        if ".router." in name:
            router_params.append(p)
        elif ".lora_" in name:
            lora_params.append(p)
        elif p.dim() < 2:
            base_vec.append(p)
        elif name.startswith(("transformer.wte", "transformer.wpe")):
            base_emb.append(p)
        else:
            base_hidden.append(p)

    # Set requires_grad cleanly
    for p in router_params:
        p.requires_grad = True
    for p in lora_params:
        p.requires_grad = train_lora
    train_base = train_lora and (base_lr_scale > 0.0)
    for p in base_hidden + base_emb + base_vec:
        p.requires_grad = train_base

    groups = [{"params": router_params, "lr_mult": 1.0, "weight_decay": 0.0}]
    if train_lora:
        groups.append({"params": lora_params, "lr_mult": 1.0, "weight_decay": 0.01})
    if train_base:
        groups.append({"params": base_hidden, "lr_mult": base_lr_scale / w, "weight_decay": weight_decay * w})
        groups.append({"params": base_emb, "lr_mult": base_lr_scale, "weight_decay": weight_decay})
        groups.append({"params": base_vec, "lr_mult": base_lr_scale, "weight_decay": 0.0})
    return groups


def main():
    args = parse_args()
    assert args.batch_size % args.micro_batch == 0
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check nvidia-smi and torch==2.10.0")
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "train.log"), "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"settings: {vars(args)}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1. Build model & run SVD initialization
    gen_cfg = gpt.config_from_header(gpt.read_header(os.path.join(ROOT, "models", "generalist.bin")))
    cfg = SVDLoRAConfig(**asdict(gen_cfg), n_experts=len(DOMAINS), lora_rank=args.rank, ema_alpha=args.ema_alpha)
    model = SVDLoRAGPT(cfg).to(device)
    init_from_checkpoints(model, device, log)
    total_params = sum({(p.data_ptr(), p.numel()): p.numel() for p in model.state_dict().values()}.values())
    log(f"model: {total_params:,} total parameters on {device}")

    # 2. Load training pools
    pools = [data.read_tokens(os.path.join(ROOT, "pool", f"{d}.bin")) for d in DOMAINS]
    rng = np.random.default_rng(args.seed)
    seq_len = cfg.block_size

    def get_batch(n):
        rows, dom_ids = [], []
        for _ in range(n):
            d = int(rng.integers(len(pools)))
            start = int(rng.integers(len(pools[d]) - seq_len - 1))
            rows.append(pools[d][start:start + seq_len + 1])
            dom_ids.append(d)
        xy = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        d_tensor = torch.tensor(dom_ids, dtype=torch.long, device=device)
        return xy[:, :-1], xy[:, 1:], d_tensor

    accum = args.batch_size // args.micro_batch
    t_start = time.time()

    def run_stage(stage_name, steps, peak_lr, warmup, train_lora):
        if steps <= 0:
            return
        groups = build_optimizer_groups(model, args.weight_decay, args.base_lr_scale, train_lora)
        opt = torch.optim.AdamW(groups, lr=peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
        model.train()

        for step in range(steps):
            lr = peak_lr * (step + 1) / warmup if step < warmup else peak_lr * (1 - (step - warmup) / max(1, steps - warmup))
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]

            lm_acc, aux_acc = 0.0, 0.0
            for _ in range(accum):
                x, y, dom = get_batch(args.micro_batch)
                with torch.autocast(device, dtype=torch.bfloat16):
                    logits, router_logits_list = model(x, return_router_logits=True)
                lm_loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
                # Supervised domain routing auxiliary loss across all 12 layers
                dom_targets = dom[:, None].expand(x.shape[0], x.shape[1]).reshape(-1)
                aux_loss = sum(
                    F.cross_entropy(rl.float().reshape(-1, cfg.n_experts), dom_targets)
                    for rl in router_logits_list
                ) / len(router_logits_list)
                loss = lm_loss + args.router_aux_weight * aux_loss
                (loss / accum).backward()
                lm_acc += lm_loss.item() / accum
                aux_acc += aux_loss.item() / accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

            if (step + 1) % args.log_every == 0 or step + 1 == steps:
                log(f"[{stage_name}] step {step + 1}/{steps} | lm {lm_acc:.4f} | aux {aux_acc:.4f} | lr {lr:.2e} | {time.time() - t_start:.0f}s")

    # Stage 1: Router warmup (base + LoRA frozen)
    run_stage("router", args.router_steps, args.router_lr, warmup=20, train_lora=False)
    # Stage 2: Joint fine-tuning (LoRA + router + optional slow base)
    run_stage("joint", args.joint_steps, args.lora_lr, warmup=60, train_lora=True)

    # 3. Save weights in bf16 to keep checkpoint compact, plus model_def.py
    state_bf16 = {k: v.to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    torch.save({"config": asdict(cfg), "state_dict": state_bf16}, os.path.join(args.out, "model.pt"))
    shutil.copy(os.path.join(ROOT, "solutions", "svd_lora_model_def.py"), os.path.join(args.out, "model_def.py"))
    log(f"saved {args.out}/model.pt and model_def.py ({time.time() - t_start:.0f}s total)")


if __name__ == "__main__":
    main()

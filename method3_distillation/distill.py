"""
Distillation from the four domain experts into one GPT-2 small, initialized from the generalist, with
soft logits. Every micro-batch is drawn from one domain's pool (round-robin, so each optimizer step is an
equal four-way mix) and the student is pulled toward that domain's expert:

    loss = alpha * CE(next token, student) + (1 - alpha) * KL(expert_d || student)      (temperature 1)

alpha = 1 is plain next-token training on the same data (the compute-matched control); the experts are
then not loaded. The last --holdout tokens of each pool file are never trained on, so they can be used to
choose alpha without touching dev.

    python3 method3_distillation/distill.py --out runs/distill      # the final recipe: ~100 min on a g5.xlarge (A10G)
    python3 code/create_submission.py runs/distill

The defaults are the final recipe's settings, chosen in earlier experiments: alpha = 0 (pure distillation;
lowest held-out pool loss of alpha in {0, 0.5, 1} at 20 minutes), and 2,222 steps (100 minutes at the
measured 24.3K tokens/s with torch.compile, leaving ~20 minutes of the 2-hour budget as margin).

Writes <out>/model.bin (the provided format, under the generalist's header so the muP fields are kept),
<out>/model_def.py (a copy of gpt_model_def.py), <out>/train.log, and with --ckpt-every intermediate
checkpoints in <out>/ckpt/. The last line of train.log is SUMMARY {json}: steps, tokens, wall-clock
(from process start, so model loading and compilation count), throughput and peak memory.
"""

import argparse
import json
import os
import shutil
import sys
import time

T0 = time.time()  # the 2-hour rule counts everything, so the clock starts before the imports

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import data  # noqa: E402
import gpt  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--alpha", type=float, default=0.0, help="weight of the next-token CE; 1 - alpha goes to the KL")
    parser.add_argument("--steps", type=int, default=2222, help="optimizer steps (fixed, so a re-run reproduces the result)")
    parser.add_argument("--batch-size", type=int, default=32, help="sequences of 2,048 tokens per step")
    parser.add_argument("--micro-batch", type=int, default=4, help="sequences per forward pass (lower it if out of memory)")
    parser.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    parser.add_argument("--warmup", type=int, default=20, help="steps of linear warmup, then linear decay to zero")
    parser.add_argument("--weight-decay", type=float, default=0.3816, help="the provided models' own weight decay")
    parser.add_argument("--holdout", type=int, default=1_000_000, help="tokens at the end of each pool file never trained on")
    parser.add_argument("--ckpt-every", type=int, default=0, help="save an intermediate checkpoint every N steps (0: never)")
    parser.add_argument("--max-minutes", type=float, default=112.0,
                        help="safety stop: if the wall-clock since start passes this, stop training and save")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="torch.compile the student (--no-compile to turn off)")
    parser.add_argument("--no-save", action="store_true", help="skip saving (throughput probes)")
    parser.add_argument("--device", default="cuda", help="cuda for real runs; mps/cpu (fp32) only for smoke tests")
    parser.add_argument("--log-every", type=int, default=10, help="steps between log lines")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    # ---- 1. Settings ---------------------------------------------------------------------------------
    args = parse_args()
    accum = args.batch_size // args.micro_batch  # forward passes per step
    assert args.batch_size % args.micro_batch == 0 and accum % len(DOMAINS) == 0, \
        "--batch-size / --micro-batch must be a multiple of 4 (one share per domain)"
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU: check nvidia-smi, and install torch==2.10.0 as in the README")
    bf16 = device == "cuda"  # bf16 autocast as in create_submission.py; on MPS it gives wrong losses, so fp32 there
    distill = args.alpha < 1
    os.makedirs(args.out, exist_ok=True)
    log_file = open(os.path.join(args.out, "train.log"), "w")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    log(f"settings: {vars(args)}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # ---- 2. Models: the student starts as the generalist; the experts are frozen teachers -------------
    header = gpt.read_header(os.path.join(ROOT, "models", "generalist.bin"))
    student = gpt.load(os.path.join(ROOT, "models", "generalist.bin"), device).train()
    model = torch.compile(student) if args.compile else student  # `student` keeps the plain parameter names
    teachers = [gpt.load(os.path.join(ROOT, "models", f"expert_{d}.bin"), device).requires_grad_(False)
                for d in DOMAINS] if distill else None
    seq_len, vocab = student.config.block_size, student.config.vocab_size
    log(f"student: {sum(p.numel() for p in student.parameters()):,} parameters on {device}; "
        f"teachers: {'the 4 experts' if distill else 'none (alpha = 1)'}; loaded at {time.time() - T0:.0f}s")

    # ---- 3. Data: micro-batch k of a step comes from domain k % 4; the pool tails are held out ---------
    pools = [data.read_tokens(os.path.join(ROOT, "pool", f"{d}.bin")) for d in DOMAINS]

    def get_batch(d, n):
        """n random windows of seq_len + 1 tokens from domain d's training part: inputs and targets."""
        pool = pools[d]
        starts = rng.integers(0, len(pool) - args.holdout - seq_len - 1, size=n)
        xy = torch.from_numpy(np.stack([pool[s:s + seq_len + 1] for s in starts]).astype(np.int64)).to(device)
        return xy[:, :-1], xy[:, 1:]

    # ---- 4. Optimizer: AdamW with the muP groups, linear warmup then linear decay to zero --------------
    optimizer = torch.optim.AdamW(gpt.optimizer_groups(student, args.weight_decay), lr=args.lr, betas=(0.9, 0.95),
                                  eps=1e-8, fused=device == "cuda")

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr * (1 - (step - args.warmup) / max(1, args.steps - args.warmup))

    def save(path):
        gpt.save(student, path, header)

    # ---- 5. Train loop ----------------------------------------------------------------------------------
    if args.ckpt_every and not args.no_save:
        os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
    train_start = time.time()
    steady_start, steady_steps, steps_done = None, 0, 0
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step) * group["lr_mult"]  # muP: hidden matrices get lr / width_mult
        ce_sum = kl_sum = 0.0
        for k in range(accum):
            d = k % len(DOMAINS)
            x, y = get_batch(d, args.micro_batch)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                logits = model(x)
            log_p = F.log_softmax(logits.float(), dim=-1).view(-1, vocab)
            ce = F.nll_loss(log_p, y.reshape(-1))
            loss = ce
            if distill:
                with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                    teacher_logits = teachers[d](x)
                log_q = F.log_softmax(teacher_logits.float(), dim=-1).view(-1, vocab)
                del teacher_logits
                kl = F.kl_div(log_p, log_q, log_target=True, reduction="batchmean")  # mean over tokens
                loss = args.alpha * ce + (1 - args.alpha) * kl
                kl_sum += kl.item() / accum
            (loss / accum).backward()
            ce_sum += ce.item() / accum
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps_done = step + 1
        if step == 2:  # throughput is measured after the first steps (compilation, allocator warmup)
            if device == "cuda":
                torch.cuda.synchronize()
            steady_start = time.time()
        elif step > 2:
            steady_steps += 1
        if steps_done % args.log_every == 0 or steps_done == args.steps:
            log(f"step {steps_done}/{args.steps} | ce {ce_sum:.4f}" + (f" | kl {kl_sum:.4f}" if distill else "")
                + f" | lr {lr_at(step):.2e} | {time.time() - T0:.0f}s")
        if args.ckpt_every and not args.no_save and steps_done % args.ckpt_every == 0 and steps_done < args.steps:
            save(os.path.join(args.out, "ckpt", f"step{steps_done:05d}.bin"))
        if (time.time() - T0) / 60 > args.max_minutes:
            log(f"WARNING: wall-clock passed --max-minutes {args.max_minutes} at step {steps_done}; stopping early")
            break

    if device == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.time() - train_start
    tokens_per_step = args.batch_size * seq_len
    steady = steady_steps * tokens_per_step / (time.time() - steady_start) if steady_steps else None

    # ---- 6. Save: the weights in the provided format, and the model definition as model_def.py ---------
    if not args.no_save:
        save(os.path.join(args.out, "model.bin"))
        shutil.copy(os.path.join(ROOT, "solutions", "gpt_model_def.py"), os.path.join(args.out, "model_def.py"))
        log(f"saved {args.out}/model.bin and model_def.py")
    summary = {"alpha": args.alpha, "steps": steps_done, "planned_steps": args.steps, "tokens": steps_done * tokens_per_step,
               "train_seconds": round(train_seconds, 1), "total_seconds": round(time.time() - T0, 1),
               "steady_tokens_per_s": round(steady) if steady else None, "micro_batch": args.micro_batch,
               "compile": args.compile,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None}
    log("SUMMARY " + json.dumps(summary))


if __name__ == "__main__":
    main()

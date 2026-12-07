# Method 1: Top-1 Causal-EMA Routed SVD-LoRA

Combines the four domain experts (`math`, `code`, `medicine`, `history`) into a sparse routed model built on `models/generalist.bin`. Each of the 48 transformer block linear layers (`attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`) holds four rank-128 LoRA adapters initialized via truncated SVD of $(W_{\text{expert}} - W_{\text{generalist}})$, dispatched per token by a per-block causal EMA-smoothed top-1 router ($\alpha_{\text{EMA}} = 0.98$) with a straight-through estimator (~200M total parameters, ~142.4M active per token).

## Folder Layout

```text
method1_svd_lora/
├── README.md              # Overview and run/eval commands
├── svd_lora_model_def.py  # Routed SVD-LoRA GPT-2 architecture and load_model()
├── train_svd_lora.py      # SVD init + 2-stage training (router warmup, then joint fine-tuning)
└── submission_log.py      # Log File for Submission training run
```

## Training Stages

1. **SVD initialization:** loads `models/generalist.bin` as the shared base and initializes each expert's $(B_k, A_k)$ adapters via rank-128 truncated SVD of $(W_{\text{expert}_k} - W_{\text{generalist}})$.
2. **Stage 1 (router warmup):** freezes base and LoRA weights and trains per-block causal EMA routers (`--router-steps 150`, `--router-lr 2e-3`) with LM loss + supervised domain routing auxiliary CE (`--router-aux-weight 0.1`).
3. **Stage 2 (joint fine-tuning):** trains LoRA adapters, routers (`--lora-lr 2e-4`), and slow base weights (`--base-lr-scale 0.1`) for `--joint-steps 1200` steps on `pool/`.

## Reproduce & Score (from repository root)

```bash
# Train the routed SVD-LoRA model (writes runs/svd_lora/model.pt and runs/svd_lora/model_def.py)
python3 method1_svd_lora/train_svd_lora.py --out runs/svd_lora

# Validate constraints and score on dev with the official course scorer
python3 code/create_submission.py runs/svd_lora
```

Run `python3 method1_svd_lora/train_svd_lora.py --help` to inspect all hyperparameters (`--rank`, `--ema-alpha`, `--router-steps`, `--joint-steps`, `--base-lr-scale`, `--router-aux-weight`).

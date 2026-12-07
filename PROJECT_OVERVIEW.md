# 10-605 Mini-Project: Combining Branch-Train-Merge Domain Experts

This repository contains the course starter kit (verified by `MANIFEST.sha256`; see [`README`](README)) together with three team methods for combining the four domain experts (`math`, `code`, `medicine`, `history`) into a single model under the 300M total / 150M active parameter limits.

## Repository Layout

```text
.
├── README                   # Original course instructions (protected by MANIFEST.sha256)
├── MANIFEST.sha256          # Integrity hashes for provided course files
├── PROJECT_OVERVIEW.md      # This file
├── code/                    # Provided GPT-2 code, data loader, downloader, and scorer
├── dev/                     # Provided dev evaluation sets (math, code, medicine, history)
├── models/                  # Provided checkpoints (seed, generalist, 4 domain experts; gitignored)
├── pool/                    # Provided training pools (gitignored)
├── solutions/               # Provided starter baselines (protected by MANIFEST.sha256)
├── runs/                    # Output model directories and tracked dev evaluation artifacts
│   ├── aim_final/           # Method 2 dev scores, window losses, settings, and logs
│   └── generalist_dev/      # Generalist dev scores and window losses (bootstrap baseline)
├── method1_svd_lora/        # Method 1: Top-1 Causal-EMA Routed SVD-LoRA
├── method2_aim_merge/       # Method 2: Activation-Informed Merging (training-free)
└── method3_distillation/    # Method 3: Domain-Matched Multi-Teacher Distillation
```

## Summary of Methods & Dev Results

All dev scores are mean cross-entropy (nats/token) across the four dev domains (`math`, `code`, `medicine`, `history`), evaluated by `code/create_submission.py`.

| Method / Baseline | Directory | Dev Mean CE | Δ vs Generalist | Params (Active) | Training Compute | Notes |
|---|---|---:|---:|---|---|---|
| Generalist (baseline) | `models/generalist.bin` | 3.1555 | 0.0000 | 125.2M (123.5M) | 0 | Provided baseline |
| Best single expert (`math`) | `models/expert_math.bin` | 3.3309 | +0.1755 | 125.2M (123.5M) | 0 | Provided baseline |
| Expert average | `solutions/average_experts.py` | 3.516 | +0.360 | 125.2M (123.5M) | 0 | Provided baseline |
| Per-domain oracle (4 models) | `models/expert_*.bin` | 2.7789 | −0.3766 | 4 × 125.2M | 0 | Reference upper bound |
| **Method 1: Routed SVD-LoRA** | [`method1_svd_lora/`](method1_svd_lora/README.md) | *(see run commands)* | — | ~200M (~142.4M) | 2-stage GPU | Rank-128 SVD-init LoRA + causal EMA top-1 router |
| **Method 2: AIM Merge** | [`method2_aim_merge/`](method2_aim_merge/README.md) | **3.1449** | **−0.0106** | 125.2M (123.5M) | ~0.007 A10G-h (25 s) | Training-free AIM + contrastive embedding merge |
| **Method 3: Multi-Teacher Distillation** | [`method3_distillation/`](method3_distillation/README.md) | **3.0174** | **−0.1381** | 125.2M (123.5M) | 1.67 A10G-h (100 min) | Domain-matched pure forward KL ($\alpha = 0, T = 1$) |

## Quickstart Commands (from repository root)

### 1. Verify Provided Course Files

```bash
shasum -a 256 -c MANIFEST.sha256
```

### 2. Method 1 — Top-1 Causal-EMA Routed SVD-LoRA ([`method1_svd_lora/README.md`](method1_svd_lora/README.md))

```bash
python3 method1_svd_lora/train_svd_lora.py --out runs/svd_lora
python3 code/create_submission.py runs/svd_lora
```

### 3. Method 2 — Activation-Informed Merging ([`method2_aim_merge/README.md`](method2_aim_merge/README.md))

```bash
# Build merged model (~25 s on A10G) and score on dev
python3 method2_aim_merge/aim_merge.py --out runs/aim_final
python3 code/create_submission.py runs/aim_final

# Summarize logged AIM sweeps and inspect expert weight diagnostics
python3 method2_aim_merge/summarize_runs.py --sort holdout --domains method2_aim_merge/logs/run_*.log
python3 method2_aim_merge/expert_change_sizes.py
```

### 4. Method 3 — Domain-Matched Multi-Teacher Distillation ([`method3_distillation/README.md`](method3_distillation/README.md))

```bash
# Train distilled student (~1 h 40 m on g5.xlarge / A10G) and score on dev
python3 method3_distillation/distill.py --out runs/distill
python3 code/create_submission.py runs/distill

# Evaluate per-window dev losses and regenerate summary reports
python3 method3_distillation/tools/eval_windows.py runs/distill --out runs/distill/eval/dev.json
python3 method3_distillation/tools/report.py
```

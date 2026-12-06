# Method 3: Domain-Matched Multi-Teacher Distillation

Distills the four frozen domain experts (`math`, `code`, `medicine`, `history`) into a single dense GPT-2 small student initialized from `models/generalist.bin`, using domain-matched soft logits ($\alpha = 0$, pure forward KL at $T = 1$). Achieves **3.0174** dev CE (**−0.1381** nats vs. generalist; **−0.0472** nats vs. compute-matched CE control) in 1.67 A10G-hours.

## Folder Layout

```text
method3_distillation/
├── distill.py                 # Main distillation / CE-control training recipe
├── aws/
│   ├── setup_remote.sh        # One-time venv + data setup on a fresh g5.xlarge
│   ├── plan.py                # Throughput probes, step sizing, and held-out alpha selection
│   └── run_all.sh             # End-to-end experiment driver (baselines, ablations, final, control, scoring)
├── tools/
│   ├── eval_windows.py        # Per-window dev/held-out evaluation for paired bootstrap CIs
│   └── report.py              # Regenerates results.md, results.json, and dev_loss_vs_compute.png from runs/
└── reports/
    ├── distillation.md        # Full methodology, results, ablations, and reflection
    ├── results.md             # Generated summary table
    ├── results.json           # Generated machine-readable results and compute curves
    └── dev_loss_vs_compute.png
```

## Reproduce & Score (from repository root)

```bash
# Train the final distillation recipe (~1 h 40 m on one AWS g5.xlarge / A10G)
.venv/bin/python method3_distillation/distill.py --out runs/distill

# Score with the official course scorer (expected dev mean CE: 3.0174)
.venv/bin/python code/create_submission.py runs/distill

# Compute per-window dev losses (for paired bootstrap CIs)
.venv/bin/python method3_distillation/tools/eval_windows.py runs/distill --out runs/distill/eval/dev.json

# Regenerate summary tables and plot from runs/
.venv/bin/python method3_distillation/tools/report.py

# Or run the entire experiment suite unattended on a g5.xlarge
nohup setsid bash method3_distillation/aws/run_all.sh > runs/run_all.log 2>&1 &
```

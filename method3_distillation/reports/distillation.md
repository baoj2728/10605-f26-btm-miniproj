# Distilling four domain experts into one model (Isaac's method)

All numbers come from real runs on one AWS g5.xlarge (NVIDIA A10G, torch 2.10.0+cu128) on 2026-11-29,
scored with the course's `code/create_submission.py`. Δ is always measured against the generalist; 95%
intervals are paired bootstraps over dev windows (10,000 resamples within each domain, averaged over
the 4 domains).

## Methodology

**Objective.** A dense GPT-2 small student, initialized from the generalist, is trained on the pool to
match the output distribution of the expert for each sequence's domain:

$$\mathcal{L} = \alpha\,\mathrm{CE}(y, p_s) + (1-\alpha)\,\mathrm{KL}\!\left(p_{e_d}\,\|\,p_s\right),\qquad T = 1$$

- **How it uses the experts:** as frozen teachers. Each micro-batch of 4 sequences comes from one
  domain's pool, round-robin, so every optimizer step is an equal 4-way mix. Only that domain's expert
  runs a forward pass (bf16 autocast). Teacher outputs are computed inside the recipe, never cached (rule 4).
- **How it uses the pool:** every training token comes from `pool/`. The last 1M tokens of each pool
  file (1.7%) are held out and never trained on. They're used only to choose α, so dev is never used
  for a decision (rule 5).
- **Constraints:** the student has the provided architecture: 125.2M parameters, 123.5M active per
  token, causal. The scorer reports it as valid.
- **Training:** the starter's settings, unchanged: AdamW with muP groups, peak learning rate 3e-4,
  20-step warmup then linear decay, batch 32 × 2,048 tokens, weight decay 0.3816, gradient clip 1.0,
  `torch.compile`, seed 0.
- **Control:** the same script with α = 1, which is plain next-token training on the same data
  pipeline. It runs for the **same wall-clock**, i.e. the same A10G-hours.
- **Recipe:** `method3_distillation/distill.py`, one script from the provided files to the output directory. Its
  defaults are the final settings (α = 0, 2,222 steps).

## Results

| model | math | code | medicine | history | mean CE | ppl | Δ vs generalist [95% CI] | params | active | train A10G-h | tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| generalist (provided) | 3.1415 | 3.1689 | 2.7868 | 3.5248 | **3.1555** | 23.46 | 0 | 125.2M | 123.5M | 0 | – |
| best single expert: math (provided) | 2.6749 | 3.2659 | 3.4463 | 3.9367 | **3.3309** | 27.96 | +0.1755 [+0.1683, +0.1824] | 125.2M | 123.5M | 0 | – |
| each domain scored by its own expert (reference, 4 models) | 2.6749 | 2.7095 | 2.5865 | 3.1448 | **2.7789** | 16.10 | −0.3766 [−0.3840, −0.3692] | – | – | 0 | – |
| control: CE only, 100 min | 2.9744 | 3.0083 | 2.8108 | 3.4649 | **3.0646** | 21.43 | −0.0909 [−0.0941, −0.0877] | 125.2M | 123.5M | 1.67 | 240M |
| **distillation, α = 0 (final recipe)** | 2.9347 | 2.9626 | 2.7712 | 3.4012 | **3.0174** | 20.44 | **−0.1381 [−0.1419, −0.1343]** | 125.2M | 123.5M | 1.67 | 146M |

- **Distillation minus control, at equal compute: −0.0472 nats [−0.0482, −0.0462].** The interval
  excludes zero by a wide margin.
- **Share of the gap closed.** The generalist is 0.377 nats behind scoring each domain with its own
  expert. Distillation closes **36.7%** of that gap, the control 24.1%.
- **Timing.** The final recipe took **6,012 s (1 h 40 m)** of wall-clock, including model loading and
  compilation, which is within the 2-hour rule with 20 minutes to spare. The control took 6,007 s.

![dev loss vs training compute](dev_loss_vs_compute.png)

*Dev loss against training compute. The middle points are checkpoints of the same run, taken while the
learning rate was still decaying. They are not separate shorter runs.*

**Per domain** (Δ vs generalist; percentages are the share of that domain's expert gap that was closed):

| domain | expert gap | distillation | control |
|---|---|---|---|
| math | 0.467 | −0.207 (44%) | −0.167 |
| code | 0.459 | −0.206 (45%) | −0.161 |
| history | 0.380 | −0.124 (33%) | −0.060 |
| medicine | 0.200 | −0.016 (8%) | **+0.024 (worse than the generalist)** |

## Ablations

Each ablation trained for 20 minutes (0.33 A10G-h) with the same seed and data order. α was chosen on
the held-out pool, never dev.

| α (weight on CE) | tokens | held-out pool CE | dev mean | Δ vs generalist [95% CI] |
|---|---|---|---|---|
| 1 (CE only) | 48M | 3.1911 | 3.1221 | −0.0334 [−0.0353, −0.0315] |
| 0.5 | 29M | 3.1646 | 3.0971 | −0.0584 [−0.0603, −0.0566] |
| **0 (pure KL)** | 29M | **3.1497** | **3.0827** | **−0.0728 [−0.0751, −0.0706]** |

- **More weight on the teacher is better, monotonically.** Pure KL won on held-out and on dev, so the
  CE term only adds noise once a teacher that's stronger in-domain is available.
- **Cost per token.** Distillation runs at 24.3K tokens/s against 40.0K for CE, so the teacher pass
  makes each token **1.65×** as expensive. It still wins at equal compute: it sees 39% fewer tokens and
  ends up better.
- **Compile and memory.** `torch.compile` gave +5% throughput (24.3K vs 23.1K tokens/s). Peak memory was
  15.0 GB for distillation and 10.1 GB for CE, both well within the A10G's 23 GB.

## Reflection

- **Did it match expectations?** Mostly, yes. I expected distillation to beat plain training per token.
  It beat it **per unit of compute** too, despite costing 1.65× per token, which I hadn't been sure of.
- **Something I didn't expect: distillation stabilizes training.** At peak learning rate the control
  first gets *worse* than the generalist (3.198 at 0.42 A10G-h) and only recovers as the rate decays.
  The distilled run improves monotonically. Matching the experts' full distributions anchors the student
  near models it is already close to, while hard labels at a high learning rate push it away.
- **Medicine is the weak spot.** Its expert gap is the smallest (0.20), and only 8% of it was closed.
  CE training made medicine worse than the generalist, and distillation only held it roughly level.
- **What this says about combining experts.** One dense 124M model can absorb a good part of what the
  experts know (36.7% of the gap in 1.67 A10G-h). The loss is still falling at the end of the run (KL
  0.43 → 0.25), so this run was limited by compute rather than by the model's capacity.
- **Limitations:**
  - one training seed;
  - the bootstrap intervals cover dev-window sampling, not run-to-run variation (the README puts that
    at about 0.001);
  - α was chosen at a 20-minute horizon, though the trend was monotone;
  - the learning rate wasn't tuned for distillation;
  - the middle points of the compute curve are mid-schedule checkpoints, not separate shorter runs.
- **Overfitting is unlikely.** Dev was never used for training or for any decision, the student sees
  about 0.6 passes over the pool, and held-out pool loss and dev loss agreed on every comparison.
- **Follow-up experiment:** use this loss to train the mixture-of-experts built from the expert MLPs
  (idea 2) instead of a dense model, or reweight the domain mix toward the domains with the most KL
  left (medicine, history).

## Reproducing

```
python3 method3_distillation/distill.py --out runs/distill     # final recipe, ~1 h 40 m on a g5.xlarge
python3 code/create_submission.py runs/distill                 # dev 3.0174
python3 method3_distillation/tools/report.py                   # this table and plot (needs eval/*.npz from method3_distillation/tools/eval_windows.py)
```

`method3_distillation/aws/run_all.sh` runs the whole experiment (baselines, probes, ablations, final, control, scoring). The
instance was up from 06:09 to 10:59 UTC: 4.83 on-demand g5.xlarge hours, about $4.90.

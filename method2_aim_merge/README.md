# Activation-Informed Merging (AIM): full overview

Method 2 of the group: training-free, a standalone merge of the four domain experts. One script,
`method2_aim_merge/aim_merge.py`, builds the model in about 25 s on one A10G.

## Contents
1. Result
2. Background and starting point
3. Final recipe
4. How we got there (diagnostics, screening, held-out runs)
5. Ablations
6. Comparison with the generalist (paired bootstrap)
7. Cost, rules and reproducibility
8. Limitations and lessons
9. Files and commands

---

## 1. Result

| Model | Dev CE | Perplexity | Δ vs generalist | 95% CI (dev, paired bootstrap) | Params | Active params | A10G-hours |
|---|---|---|---|---|---|---|---|
| Generalist (baseline) | 3.1555 | 23.47 | 0 | | 125.2M | 123.5M | 0 |
| **AIM, final recipe** | **3.1449** | **23.22** | **−0.0106** | **[−0.0110, −0.0103]** | 125.2M | 123.5M | ≈0.007 (25 s) |
| Best single expert (math) | 3.331 | 27.97 | +0.175 | | 125.2M | 123.5M | 0 |
| Average of the experts | 3.516 | 33.65 | +0.360 | | 125.2M | 123.5M | 0 |
| Oracle (each domain scored by its own expert) | 2.78 | | −0.38 | | | | |

Per domain on dev (Δ vs the generalist): math −0.0138, code −0.0202, medicine +0.0073, history −0.0159.
The method recovers about 3% of the generalist-to-oracle gap. Exploration in total used roughly one A10G-hour
(estimate: about 35 full runs of 1-2 min each, plus screening).

## 2. Background and starting point

- Models: GPT-2 small (124M, muP, context 2,048). `seed`; `generalist` = seed trained further on the general mix;
  four experts = seed trained the same amount on one domain each (math, code, medicine, history).
- AIM (Nobari et al., NeurIPS 2025, arXiv 2502.02421): when merging task changes into a base model, scale down the
  change on weights that read from input channels the base model uses strongly. For a linear layer with input
  channel j:  `W = W_base + (1 − I_j · (1 − ω)) · ΔW`, with importance `I_j` from mean |activation| on calibration
  data, normalized to [0, 1]. ω = 1 is the plain merge; ω = 0 fully protects the most active channel. The paper
  protects the pretrained base and recommends ω ≈ 0.4.
- First implementation: anchor and reference = generalist, one strength on every tensor, AIM on the 48 block
  linears only. Every nonzero strength was worse than the generalist (section 4.1).

## 3. Final recipe

Notation: `G` = generalist, `E_d` = expert d, `Δ_d = E_d − G`, expert weights `c = (1, 1, 0.25, 1)`
(math, code, medicine, history).

1. **Block linears (48 matrices: `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`), AIM.**
   Calibration: 128 windows × 2,048 tokens per domain, sampled with seed 0 from `pool/`, excluding the last 1M
   tokens of each pool. The generalist is run on them (bf16 autocast); forward hooks record mean |x_j| for every
   input channel j. `I_j = mean|x_j| / max_k mean|x_k|` per layer.
   `W = W_G + (1 − I_j) · 0.03 · Σ_d c_d Δ_d` (ω = 0, power 1), applied per column (weights are [out, in]).
   On average 25.6% of the change is held back.
2. **Token embedding (`wte`, tied to the output layer), contrastive AIM.** The embedding's input is the one-hot
   token, so a row's activation is how often its token occurs. Token counts per domain over each pool (held-out
   tail excluded), each normalized to sum 1, give `p(d | v)` with an equal domain prior.
   `wte_v = wte_G,v + 0.25 · Σ_d c_d · p(d | v)^2 · Δ_d,v`.
   A token used only by one domain moves 25% of the way to that expert; a token shared evenly (p ≈ 0.25 each)
   gets 0.0625 of that per expert; tokens never seen in the pools keep the generalist's row.
3. **Everything else** (`wpe`, LayerNorms, biases): the generalist's values (strength 0).
4. **Save** in bf16 with `gpt.write_checkpoint` under the seed header (keeps the muP fields; without them the
   model scores about 9). `model_def.py` is `solutions/gpt_model_def.py`; the architecture is unchanged.

Settings (all are the defaults of `method2_aim_merge/aim_merge.py`):

| Flag | Value | Meaning |
|---|---|---|
| `--anchor` / `--reference` | generalist / generalist | model kept where protected / model subtracted from the experts |
| `--strength` | 0.03 | multiplier on the summed changes, block linears |
| `--omega` | 0 | AIM protection on the linears (0 = full) |
| `--saliency` / `--power` / `--aim-on` | anchor / 1 / all | importance from the generalist, not sharpened, on all 48 linears |
| `--emb-mode` / `--emb-strength` / `--emb-power` | contrastive / 0.25 / 2 | embedding rule of step 2 |
| `--other-strength` | 0 | wpe, LayerNorms, biases |
| `--expert-weights` | 1,1,0.25,1 | math, code, medicine, history |
| `--balance` | none | no size balancing |
| `--calib-windows` / `--calib-len` / `--holdout-tokens` / `--seed` | 128 / 2048 / 1,000,000 / 0 | calibration and held-out tail |

## 4. How we got there

Tuning used the last 1M tokens of each pool (held-out, never used for calibration or token counts). It ranks
runs the same way as dev. Dev was used only to score.

### 4.1 First sweep: one strength everywhere (anchor = reference = generalist)

| Strength | ω | Held-out | Dev | Δ dev vs generalist |
|---|---|---|---|---|
| 0 (= generalist) | | 3.1507 | 3.1555 | 0 |
| 0.05 | 0 | 3.1650 | 3.1689 | +0.0134 |
| 0.05 | 0.4 | 3.1668 | 3.1706 | +0.0151 |
| 0.05 | 1 | 3.1725 | 3.1763 | +0.0208 |
| 0.1 | 0 | 3.2111 | 3.2137 | +0.0582 |
| 0.1 | 0.4 | 3.2179 | 3.2204 | +0.0649 |
| 0.1 | 1 | 3.2368 | 3.2391 | +0.0836 |
| 0.15 | 0 | 3.2838 | 3.2844 | +0.1289 |
| 0.5 | 0.4 | 3.9853 | 3.9757 | +0.82 |

Lower ω was always better (AIM removes about a third of the damage), but no setting beat the generalist.
The reason is algebraic: with reference = anchor = G, `G + s Σ_d (E_d − G) = (1 − 4s) G + s Σ_d E_d`, a point on
the line from the generalist to the expert average (3.516). (The strength 0.15 runs at ω 0.4 / 1 and the 0.25
runs failed when the disk filled.)

### 4.2 Diagnostics: where the experts' changes live (`method2_aim_merge/expert_change_sizes.py`)

Relative to the generalist:

| Expert | Change norm | Share of total | Attention | MLP | Embeddings | Norms + biases |
|---|---|---|---|---|---|---|
| math | 139.1 | 27.3% | 3% | 4% | 93% | 1% |
| code | 149.6 | 31.5% | 2% | 3% | 94% | 1% |
| medicine | 115.2 | 18.7% | 3% | 4% | 93% | 0% |
| history | 126.2 | 22.5% | 3% | 4% | 93% | 0% |

(Part columns are shares of each expert's squared change norm.) Cosine similarity between experts' changes: 0.24-0.54.
Relative to the seed, changes are large (47-52% of the seed's own norm) and point the same way: 0.64-0.77 between
experts, 0.70-0.79 with the generalist's change. **The embedding holds 76-94% of every change, and the original
AIM never protected it.**

### 4.3 Screening (64 held-out windows per domain; generalist = 3.1020 on this subset)

Done in-process to test ideas in seconds. Paired standard error of a mean difference ≈ 0.0005.

- **Interpolation G → one expert** (mean over domains; own-domain loss in brackets):

  | t | → math | → code | → medicine | → history |
  |---|---|---|---|---|
  | 0.1 | 3.1033 (3.001) | 3.1145 (3.005) | 3.1139 (2.748) | 3.1092 (3.515) |
  | 0.25 | 3.1328 (2.948) | 3.1807 (2.959) | 3.1537 (2.720) | 3.1474 (3.466) |
  | 0.5 | 3.1966 (2.831) | 3.3272 (2.844) | 3.2431 (2.668) | 3.2354 (3.366) |
  | 1.0 | 3.2803 (2.556) | 3.4896 (2.595) | 3.4225 (2.568) | 3.3924 (3.155) |

  The own-domain loss falls steadily with no barrier, but the other three domains rise about as fast:
  a uniform merge trades domains against each other.
- **Seed as reference** (G + s Σ (E_d − seed)): s = 0.05 → 3.281, s = 0.1 → 5.32, s = 0.2 → 11.55. Ruled out:
  the experts' seed-relative changes repeat the general progress the generalist already contains.
- **Average of all five models:** 3.379.
- **Which parameters carry the effect:** applying `G → math` at t = 0.25 to the embedding only or to the block
  linears only gives almost none of the math gain (3.054 / 3.055 vs 2.948 for the full step). The change works as
  a coordinated whole.
- **AIM vs plain shrinkage** (strength 0.05): plain 3.1251, uniform shrink holding back the same 25.6% 3.1191,
  AIM ω 0 3.1173. About a quarter of AIM's gain comes from the activation scores, the rest from shrinkage.
- **Balancing** changes to equal size (whole model or per tensor): no effect (3.1173 vs 3.1173 at s = 0.05, ω 0).
- **Embedding rules at strength 0.1** (linears at AIM ω 0): plain sum 3.1642, frequency-protected
  (`I_v` = global token frequency) 3.1658, **contrastive `p(d | v)` 3.1240**. Contrastive embedding alone (linears
  unchanged, wpe/norms/biases at the same strength): 3.1013 at 0.05 (ties the generalist); with wpe/norms/biases
  kept at the generalist: 3.0974 at 0.1, 3.0960 at 0.25 with power 2.
- **Contrastive weighting of the linears** (per-domain channel activations from the generalist, power 4): 3.1132 at
  s = 0.05, worse than plain AIM (3.1050) and than leaving the linears unchanged (3.1013). Per-domain channel
  activations differ too little (median largest domain share 0.26).
- Embedding 0.25 / power 2 plus linears at 0.03 with AIM ω 0: 3.0937; medicine expert weight 0.25: 3.0921
  (medicine weight 0 gives the same 3.0921).

### 4.4 Full held-out and dev runs

| Run | Held-out | Dev | Δ dev |
|---|---|---|---|
| **final** (medicine weight 0.25) | **3.1402** | **3.1449** | **−0.0106** |
| equal expert weights | 3.1419 | 3.1465 | −0.0090 |
| linears 0.02 | 3.1420 | 3.1466 | −0.0089 |
| ω 0.4 | 3.1423 | 3.1469 | −0.0086 |
| balance norm-layer | 3.1427 | 3.1474 | −0.0081 |
| embedding strength 0.15 | 3.1432 | 3.1479 | −0.0076 |
| embedding power 3 | 3.1436 | 3.1484 | −0.0071 |
| linears 0.05 | 3.1438 | 3.1483 | −0.0072 |
| ω 1 (no AIM on the linears) | 3.1441 | 3.1487 | −0.0068 |
| embedding only (linears 0) | 3.1443 | 3.1491 | −0.0064 |
| embedding only, 0.1, power 1 | 3.1457 | 3.1504 | −0.0051 |
| plain embedding sum (0.03) instead of contrastive | 3.1545 | 3.1588 | +0.0033 |
| old recipe, s 0.05 ω 0 (regression check) | 3.1650 | 3.1689 | +0.0134 |

Rows other than the first use equal expert weights. The regression run produces a model byte-identical to the
original implementation's.

Contribution of each part (held-out): contrastive instead of plain embedding ≈ −0.013; adding the linears −0.0024;
AIM on the linears (ω 0 vs 1) −0.0022; medicine weight 0.25 −0.0017.

## 5. Ablations at the final settings

| Ablation | Held-out | Dev | Δ dev vs final | Held back | Δ dev medicine vs generalist |
|---|---|---|---|---|---|
| final | 3.1402 | 3.1449 | 0 | 0.256 | +0.0073 |
| AIM on MLP only | 3.1400 | 3.1447 | −0.0002 | 0.342 | +0.0078 |
| saliency from each expert on its domain, mean | 3.1401 | 3.1448 | −0.0001 | 0.264 | +0.0069 |
| saliency from each expert, max | 3.1402 | 3.1449 | 0.0000 | 0.286 | +0.0065 |
| power 0.5 | 3.1406 | 3.1454 | +0.0005 | 0.447 | +0.0050 |
| AIM on attention only | 3.1414 | 3.1460 | +0.0011 | 0.169 | +0.0138 |

All lie within the 0.001 run-to-run noise except attention-only. Protection matters in the MLP layers (removing
it doubles the medicine loss increase); the source of the importance scores does not. Defaults were kept.

## 6. Comparison with the generalist (paired bootstrap)

10,000 resamples over windows, mean of the four domains.

| Run | Data | Δ vs generalist | 95% CI | Δ math | Δ code | Δ medicine | Δ history |
|---|---|---|---|---|---|---|---|
| final | dev (512 windows/domain) | −0.0106 | [−0.0110, −0.0103] | −0.0138 | −0.0202 | +0.0073 | −0.0159 |
| final | held-out (488/domain) | −0.0105 | [−0.0108, −0.0101] | −0.0134 | −0.0192 | +0.0076 | −0.0169 |
| AIM on MLP only | held-out | −0.0106 | [−0.0110, −0.0103] | −0.0139 | −0.0196 | +0.0082 | −0.0171 |
| saliency experts, mean | held-out | −0.0106 | [−0.0109, −0.0102] | −0.0133 | −0.0192 | +0.0073 | −0.0170 |
| saliency experts, max | held-out | −0.0105 | [−0.0108, −0.0101] | −0.0131 | −0.0189 | +0.0068 | −0.0168 |
| power 0.5 | held-out | −0.0100 | [−0.0104, −0.0097] | −0.0118 | −0.0175 | +0.0053 | −0.0161 |
| AIM on attention only | held-out | −0.0092 | [−0.0096, −0.0089] | −0.0145 | −0.0203 | +0.0142 | −0.0164 |

## 7. Cost, rules and reproducibility

- Build: about 25 s on an A10G (load 6 checkpoints, about 12 s calibration, token counts, merge, save), about
  0.007 A10G-hours; with dev scoring about 65 s. No gradient steps.
- Data: only `pool/` (calibration windows and token counts), held-out tail excluded; no dev tokens enter the model.
  Settings were chosen on the held-out pool tail.
- Model: provided architecture, 125,226,240 parameters, about 123.5M active, causal (checked by `create_submission.py`).
- Determinism: seed 0; two runs produced byte-identical `model.bin` and the same dev score 3.1449.

## 8. Limitations and lessons

- The gain is small (−0.0106, about 3% of the gap to the oracle). Medicine is always slightly worse than the
  generalist; the merge trades it for math, code and history.
- The experts are far from their common starting point (seed-relative changes are 47-52% of the seed's norm), so
  weight-space merging behaves like interpolation between distinct models rather than task arithmetic on small
  fine-tuning changes. Uniform merges lose on every domain except the one an expert was trained on.
- Most of the usable signal is in the tied embedding/output layer. Activation-informed weighting works there
  because token frequency gives a sharp, per-domain signal; per-channel activations in the hidden layers are
  nearly identical across domains, so AIM on the linears acts mostly as shrinkage (about a quarter of its gain is
  from the activation scores).
- Selection risk: settings were picked from a few dozen held-out runs and a 64-window screen; the held-out and
  dev differences agree to 0.0001, so overfitting to held-out appears small.
- Follow-up: untie the output layer and merge input embedding and output head with separate contrastive weights
  (adds about 38M parameters, within the 300M limit).

## 9. Files and commands

| File | Purpose |
|---|---|
| `method2_aim_merge/aim_merge.py` | the recipe; defaults = final settings; `--eval holdout\|dev` writes per-window losses |
| `method2_aim_merge/run_and_shutdown.sh` | runs the `RUNS` list, scores each with `create_submission.py`, logs to `method2_aim_merge/logs/`; `SHUTDOWN_MINUTES=none` keeps the instance up |
| `method2_aim_merge/summarize_runs.py` | table of runs from the logs (`--sort holdout`, `--domains`, `--csv`) |
| `method2_aim_merge/expert_change_sizes.py` | change sizes, per-part shares and cosine similarities (`--reference seed` adds the generalist) |
| `method2_aim_merge/logs/change_sizes_*.txt` | diagnostic output |
| `runs/aim_final/` | final model, `dev_window_losses_*.npy`, `submission.log` |
| `runs/generalist_dev/` | generalist with per-window dev losses (bootstrap baseline) |

```bash
python3 method2_aim_merge/aim_merge.py --out runs/aim_final              # build (about 25 s)
python3 code/create_submission.py runs/aim_final                         # check and score on dev
python3 method2_aim_merge/aim_merge.py --out runs/x --eval dev           # also write per-window dev losses
python3 method2_aim_merge/summarize_runs.py --sort holdout --domains method2_aim_merge/logs/run_*.log
```

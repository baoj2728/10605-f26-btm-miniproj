"""
Results of the distillation experiment from the synced runs/ directory: a table (cross-entropy per domain,
mean, perplexity, loss difference vs the generalist with a paired bootstrap 95% interval over dev windows,
parameters, active parameters, training A10G-hours), the alpha ablations, distill vs control, and a plot
of dev loss against training compute.

    python3 method3_distillation/tools/report.py            # reads runs/, writes method3_distillation/reports/results.json, results.md, dev_loss_vs_compute.png
"""

import glob
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS, OUT = os.path.join(ROOT, "runs"), os.path.join(ROOT, "method3_distillation", "reports")
DOMAINS = ["math", "code", "medicine", "history"]
B = 10_000  # bootstrap resamples


def windows(path):
    """Per-window dev losses {domain: array} from an eval_windows .npz (or None if missing)."""
    if not os.path.exists(path):
        return None
    z = np.load(path)
    return {d: z[d] for d in DOMAINS}


def tagged(path, tag):
    """The JSON after `tag` on the last line of a log that has one (SUMMARY in train.log, RESULT in submission.log)."""
    if not os.path.exists(path):
        return None
    lines = [l for l in open(path).read().splitlines() if l.startswith(tag + " ")]
    return json.loads(lines[-1][len(tag) + 1:]) if lines else None


def mean_ce(w):
    return float(np.mean([w[d].mean() for d in DOMAINS]))


def paired_bootstrap(a, b, seed=0):
    """Mean over domains of (a - b), with a 95% interval from resampling dev windows within each domain."""
    rng = np.random.default_rng(seed)
    samples = np.zeros(B)
    for d in DOMAINS:
        diff = a[d] - b[d]
        samples += diff[rng.integers(0, len(diff), size=(B, len(diff)))].mean(axis=1)
    samples /= len(DOMAINS)
    point = float(np.mean([(a[d] - b[d]).mean() for d in DOMAINS]))
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    os.makedirs(OUT, exist_ok=True)
    base = {m: windows(os.path.join(RUNS, "baselines", f"{m}.dev.npz"))
            for m in ["generalist"] + [f"expert_{d}" for d in DOMAINS]}
    gen = base["generalist"]
    gen_result = tagged(os.path.join(RUNS, "generalist", "submission.log"), "RESULT")
    oracle = {d: base[f"expert_{d}"][d] for d in DOMAINS} if all(base.values()) else None

    rows = [("generalist (provided)", gen, gen_result, 0.0, 0, None),
            ("best single expert: math (provided)", base["expert_math"], gen_result, 0.0, 0, None),
            ("each domain scored by its own expert (reference, 4 models)", oracle, None, 0.0, 0, None)]
    for a, label in (("1", "ablation: CE only, 20 min"), ("0", "ablation: KD alpha=0, 20 min"),
                     ("0.5", "ablation: KD alpha=0.5, 20 min")):
        run = os.path.join(RUNS, f"abl_a{a}")
        s = tagged(os.path.join(run, "train.log"), "SUMMARY")
        ho = os.path.join(run, "eval", "heldout.json")
        rows.append((label, windows(os.path.join(run, "eval", "dev.npz")), gen_result,
                     s["train_seconds"] / 3600 if s else None, s["tokens"] if s else None,
                     json.load(open(ho))["mean"] if os.path.exists(ho) else None))
    finals = {}
    for run, label in (("control", "control: CE only, ~100 min"), ("distill", "distillation (final recipe)")):
        s = tagged(os.path.join(RUNS, run, "train.log"), "SUMMARY")
        r = tagged(os.path.join(RUNS, run, "submission.log"), "RESULT")
        w = windows(os.path.join(RUNS, run, "eval", "dev.npz"))
        finals[run] = (w, s, r)
        rows.append((label + (f" (alpha={s['alpha']})" if s and run == "distill" else ""), w, r,
                     s["train_seconds"] / 3600 if s else None, s["tokens"] if s else None, None))

    # ---- table ---------------------------------------------------------------------------------------
    gen_ho = os.path.join(RUNS, "baselines", "generalist.heldout.json")
    gen_ho = json.load(open(gen_ho))["mean"] if os.path.exists(gen_ho) else None
    results, md = [], []
    md.append("| model | " + " | ".join(DOMAINS) + " | mean CE | ppl | Δ vs generalist [95% CI] | params | active | train A10G-h | tokens | held-out pool CE |")
    md.append("|" + "---|" * (len(DOMAINS) + 9))
    for label, w, r, hours, tokens, heldout in rows:
        if w is None:
            continue
        ce = {d: float(w[d].mean()) for d in DOMAINS}
        m = mean_ce(w)
        delta = paired_bootstrap(w, gen) if w is not gen else (0.0, 0.0, 0.0)
        params = r["parameters"] if r and "reference" not in label else None
        active = r["active_parameters"] if r and "reference" not in label else None
        if label.startswith("generalist"):
            heldout = gen_ho
        results.append({"model": label, "losses": ce, "mean": m, "ppl": math.exp(m), "delta_vs_generalist": delta,
                        "parameters": params, "active_parameters": active, "train_a10g_hours": hours,
                        "tokens": tokens, "heldout_pool_mean": heldout})
        cells = [label, *(f"{ce[d]:.4f}" for d in DOMAINS), f"**{m:.4f}**", f"{math.exp(m):.2f}",
                 f"{delta[0]:+.4f} [{delta[1]:+.4f}, {delta[2]:+.4f}]" if w is not gen else "0",
                 f"{params / 1e6:.1f}M" if params else "–", f"{active / 1e6:.1f}M" if active else "–",
                 f"{hours:.2f}" if hours is not None else "–", f"{tokens / 1e6:.0f}M" if tokens else "–",
                 f"{heldout:.4f}" if heldout else "–"]
        md.append("| " + " | ".join(cells) + " |")

    # ---- distill vs control, compute plot data ----------------------------------------------------------
    extra = {}
    (wd, sd, rd), (wc, sc, rc) = finals["distill"], finals["control"]
    if wd is not None and wc is not None:
        extra["distill_minus_control"] = paired_bootstrap(wd, wc)
        md.append("")
        p, lo, hi = extra["distill_minus_control"]
        md.append(f"Distillation minus control (paired bootstrap over dev windows): {p:+.4f} nats [{lo:+.4f}, {hi:+.4f}]")
    curves = {}
    for run, (w, s, _) in finals.items():
        if s is None:
            continue
        pts = [(0.0, mean_ce(gen))]
        for f in sorted(glob.glob(os.path.join(RUNS, run, "eval", "step*.dev.json"))):
            step = int(os.path.basename(f)[4:9])
            if step > 0.98 * s["steps"]:  # a checkpoint a few steps before the end duplicates the final point
                continue
            pts.append((s["train_seconds"] / 3600 * step / s["steps"], json.load(open(f))["mean"]))
        if w is not None:
            pts.append((s["train_seconds"] / 3600, mean_ce(w)))
        curves[run] = pts
    extra["curves"] = curves
    json.dump({"rows": results, **extra}, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    if curves:
        plot(curves, mean_ce(gen), mean_ce(oracle) if oracle else None, results)


def plot(curves, gen_mean, oracle_mean, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"distill": "#257de0", "control": "#f47230"}  # validated categorical slots 1 and 2 (light)
    names = {"distill": "Distillation", "control": "Control (CE only)"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=200)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for ref, label in ((gen_mean, f"generalist {gen_mean:.3f}"), (oracle_mean, f"own-domain experts {oracle_mean:.3f}")):
        if ref is not None:
            ax.axhline(ref, color=ink2, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate(label, (1.0, ref), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", ha="right", va="bottom", color=ink2, fontsize=8)
    for run, pts in curves.items():
        x, y = zip(*pts)
        ax.plot(x, y, color=colors[run], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=1.2, label=names[run], zorder=3)
        ax.annotate(f"{names[run]}  {y[-1]:.3f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=ink, fontsize=8)
    xmax = max(p[0] for pts in curves.values() for p in pts)
    ax.set_xlim(-0.03 * xmax, xmax * 1.45)
    ax.set_xlabel("training compute (A10G-hours)")
    ax.set_ylabel("dev loss (mean CE over 4 domains, nats)")
    ax.legend(frameon=False, loc="lower left", fontsize=8, bbox_to_anchor=(0.0, 0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "dev_loss_vs_compute.png"))
    print(f"wrote {os.path.join(OUT, 'dev_loss_vs_compute.png')}")


if __name__ == "__main__":
    main()

"""
CPU diagnostic for merging: how big each model's change from a reference is, where it lives, and how
the changes point relative to each other.

    python3 method2_aim_merge/expert_change_sizes.py                      # experts minus the generalist
    python3 method2_aim_merge/expert_change_sizes.py --reference seed     # experts and the generalist minus the seed

Prints, per model: the norm of its whole change and of its attention / MLP / embedding / norm+bias parts,
its share of the summed squared norms, then the pairwise cosine similarity of the whole changes (and of
the hidden linear matrices alone, which is what AIM touches).
"""

import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import gpt  # noqa: E402

DOMAINS = ["math", "code", "medicine", "history"]
LINEARS = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def part(name):
    if name.startswith("transformer.w"):
        return "embed"
    if name.endswith(LINEARS[:2]):
        return "attn"
    if name.endswith(LINEARS[2:]):
        return "mlp"
    return "norm+bias"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", choices=["generalist", "seed"], default="generalist")
    p.add_argument("--root", default=ROOT)
    args = p.parse_args()

    load = lambda n: gpt.read_checkpoint(os.path.join(args.root, "models", f"{n}.bin"))[1]  # noqa: E731
    ref = load(args.reference)
    names = [f"expert_{d}" for d in DOMAINS] + (["generalist"] if args.reference == "seed" else [])
    labels = DOMAINS + (["generalist"] if args.reference == "seed" else [])
    keys = list(ref)
    parts = ["attn", "mlp", "embed", "norm+bias"]
    deltas_by, rows = {}, []
    ref_norm = sum(float(t.double().pow(2).sum()) for t in ref.values()) ** 0.5
    for label, n in zip(labels, names):
        m = load(n)
        deltas = {k: m[k] - ref[k] for k in keys}
        del m
        sq = {q: 0.0 for q in parts}
        for k, d in deltas.items():
            sq[part(k)] += float(d.double().pow(2).sum())
        deltas_by[label] = deltas
        rows.append((label, sum(sq.values()) ** 0.5, sum(sq.values()) ** 0.5 / ref_norm, sq))

    total = sum(r[1] ** 2 for r in rows if r[0] in DOMAINS)
    print(f"changes relative to the {args.reference}")
    hdr = f"{'model':<11} {'norm':>8} {'rel':>7} {'share':>6} " + " ".join(f"{q:>16}" for q in parts)
    print(hdr)
    print("-" * len(hdr))
    for label, norm, rel, sq in rows:
        tot = sum(sq.values())
        share = f"{norm ** 2 / total:6.1%}" if label in DOMAINS else f"{'':>6}"
        cells = " ".join(f"{sq[q] ** 0.5:8.3f} ({sq[q] / tot:4.0%})" for q in parts)
        print(f"{label:<11} {norm:8.3f} {rel:7.4f} {share} {cells}")
    print("rel = change norm / reference norm; share = share of the experts' summed squared norms;"
          " parts: norm (share of the model's squared norm)")

    for title, wanted in (("whole model", keys), ("hidden linear matrices only", [k for k in keys if k.endswith(LINEARS)])):
        dot = {}
        for i, a in enumerate(labels):
            for b in labels[i:]:
                dot[a, b] = dot[b, a] = sum(float((deltas_by[a][k].double() * deltas_by[b][k].double()).sum())
                                            for k in wanted)
        print(f"\ncosine similarity, {title}")
        print(f"{'':<11} " + " ".join(f"{b:>10}" for b in labels))
        for a in labels:
            print(f"{a:<11} " + " ".join(f"{dot[a, b] / (dot[a, a] * dot[b, b]) ** 0.5:10.3f}" for b in labels))


if __name__ == "__main__":
    main()

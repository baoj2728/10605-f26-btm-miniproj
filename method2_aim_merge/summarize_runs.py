"""
Summarize the runs in a run_and_shutdown.sh log: one row per run, best dev score first.

    python3 method2_aim_merge/summarize_runs.py                                         # the newest method2_aim_merge/logs/run_*.log
    python3 method2_aim_merge/summarize_runs.py method2_aim_merge/logs/run_20261130_*.log # one or more logs (later runs of a name win)
    python3 method2_aim_merge/summarize_runs.py --sort holdout --csv results.csv

For each run it reads the command (settings), the build time (the "saved" line), the share of the
change AIM held back, the held-out pool losses and the RESULT line from create_submission.py.
Settings missing from the command are taken from <out>/settings.json when the run directory exists.
"""

import argparse
import csv
import glob
import json
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOMAINS = ["math", "code", "medicine", "history"]
GENERALIST = 3.1555  # measured: aim_merge.py --strength 0 (the generalist), dev
BASELINES = {"generalist": 3.156, "best expert": 3.331, "expert average": 3.516}
DEFAULTS = {"strength": 0.03, "omega": 0.0, "emb_mode": "contrastive", "emb_strength": 0.25, "emb_power": 2.0,
            "other_strength": 0.0, "balance": "none", "expert_weights": "1,1,0.25,1", "anchor": "generalist",
            "reference": "generalist", "saliency": "anchor", "combine": "mean", "power": 1.0, "aim_on": "all",
            "calib_windows": 128}  # aim_merge.py defaults
NOISE = 0.001  # run-to-run noise from the README
SETTINGS = ["strength", "omega", "emb_mode", "emb_strength", "emb_power", "other_strength", "balance",
            "expert_weights", "anchor", "reference", "saliency", "combine", "power", "aim_on", "calib_windows"]

RUN_RE = re.compile(r"^=== \S+ \S+ run: (.*) ===$")
TIME_RE = re.compile(r"^\[\s*([\d.]+)s\] (.*)$")
LOSS_RE = re.compile(r"(\w+) ([\d.]+)")


def parse_command(cmd):
    """{setting: value} from the command's --flags (dashes become underscores)."""
    args, tokens = {}, shlex.split(cmd)
    for i, tok in enumerate(tokens):
        if tok.startswith("--"):
            key = tok[2:].replace("-", "_")
            nxt = tokens[i + 1] if i + 1 < len(tokens) else None
            args[key] = nxt if nxt is not None and not nxt.startswith("--") else True
    return args


def parse_log(path):
    runs, cur = [], None
    for raw in open(path, errors="replace"):
        line = raw.rstrip("\n")
        m = RUN_RE.match(line)
        if m:
            cur = {"command": m.group(1), "log": path, "status": "incomplete"}
            cur.update(parse_command(m.group(1)))
            runs.append(cur)
            continue
        if cur is None:
            continue
        t = TIME_RE.match(line)
        if t:
            seconds, msg = float(t.group(1)), t.group(2)
            if msg.startswith("saved "):
                cur["build_s"] = seconds
            elif msg.startswith("AIM on "):
                held = re.search(r"held back ([\d.]+)", msg)
                cur["held_back"] = float(held.group(1)) if held else None
            elif msg.startswith("holdout loss:"):
                vals = dict((k, float(v)) for k, v in LOSS_RE.findall(msg.split(":", 1)[1]))
                cur["holdout"] = vals
        elif line.startswith("RESULT "):
            try:
                result = json.loads(line[len("RESULT "):])
                cur["dev"] = {**result["losses"], "mean": result["mean"]}
                cur["valid"] = result.get("valid")
                cur["status"] = "ok" if result.get("valid") else "invalid"
            except (json.JSONDecodeError, KeyError):
                cur["status"] = "bad RESULT line"
        elif line.startswith("!!! solution failed"):
            cur["status"] = "failed (solution)"
        elif line.startswith("!!! create_submission failed"):
            cur["status"] = "failed (submission)"
    return runs


def fill_from_settings(run):
    out_dir = str(run.get("out", ""))
    path = os.path.join(out_dir, "settings.json")
    if not os.path.isfile(path):
        path = os.path.join(ROOT, out_dir, "settings.json")
    if os.path.isfile(path):
        saved = json.load(open(path))
        for k, v in saved.items():
            run.setdefault(k, v)
        if "emb_mode" not in saved:  # written before the embedding options: one strength everywhere
            run.setdefault("emb_mode", "full")
            run.setdefault("emb_strength", run.get("strength"))
            run.setdefault("other_strength", run.get("strength"))
    if "aim_merge.py" in run.get("command", ""):
        for k, v in DEFAULTS.items():
            run.setdefault(k, v)


def fmt(x, digits=4):
    return "" if x is None else f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*", help="log files (default: the newest method2_aim_merge/logs/run_*.log)")
    p.add_argument("--sort", choices=["dev", "holdout", "order"], default="dev")
    p.add_argument("--domains", action="store_true", help="also show per-domain dev losses")
    p.add_argument("--csv", help="also write every field to this CSV file")
    args = p.parse_args()

    logs = args.logs or sorted(glob.glob(os.path.join(HERE, "logs", "run_*.log")), key=os.path.getmtime)[-1:]
    if not logs:
        sys.exit("no logs found: pass a log file, or check method2_aim_merge/logs/")

    by_out = {}
    for path in logs:
        for run in parse_log(path):
            fill_from_settings(run)
            by_out[run.get("out", run["command"])] = run  # a later run of the same directory wins
    runs = list(by_out.values())

    key = {"dev": lambda r: r.get("dev", {}).get("mean", float("inf")),
           "holdout": lambda r: r.get("holdout", {}).get("mean", float("inf")),
           "order": lambda r: 0}[args.sort]
    runs.sort(key=key)

    # Columns: the run, the settings that vary across runs, then the results.
    varying = [s for s in SETTINGS if len({str(r.get(s)) for r in runs}) > 1] or ["strength", "omega"]
    cols = ["run"] + varying + ["holdout", "dev", "vs gen", "held back", "build s", "status"]
    if args.domains:
        cols[-1:-1] = [f"dev {d}" for d in DOMAINS]
    rows = []
    for r in runs:
        dev = r.get("dev", {}).get("mean")
        row = {"run": os.path.basename(str(r.get("out", "?")).rstrip("/")),
               **{s: fmt(r.get(s)) for s in varying},
               "holdout": fmt(r.get("holdout", {}).get("mean")), "dev": fmt(dev),
               "vs gen": "" if dev is None else f"{dev - GENERALIST:+.4f}",
               "held back": fmt(r.get("held_back"), 3), "build s": fmt(r.get("build_s"), 1),
               "status": r["status"]}
        for d in DOMAINS:
            row[f"dev {d}"] = fmt(r.get("dev", {}).get(d))
        rows.append(row)

    widths = {c: max(len(c), *(len(row[c]) for row in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for row in rows:
        print("  ".join(row[c].ljust(widths[c]) for c in cols))

    print("\nbaselines (dev): " + ", ".join(f"{k} {v:.3f}" for k, v in BASELINES.items()))
    best = next((r for r in runs if "dev" in r), None)
    if best:
        gap = best["dev"]["mean"] - GENERALIST
        verdict = ("ties the generalist (within noise)" if abs(gap) <= NOISE else
                   f"beats the generalist by {-gap:.4f}" if gap < 0 else f"is {gap:.4f} worse than the generalist")
        print(f"best dev: {os.path.basename(str(best.get('out')))} {best['dev']['mean']:.4f} {verdict}")
    print(f"logs: {', '.join(logs)}")

    if args.csv:
        fields = ["out", "command", "status", "build_s", "held_back"] + SETTINGS + \
                 [f"holdout_{d}" for d in DOMAINS + ["mean"]] + [f"dev_{d}" for d in DOMAINS + ["mean"]]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in runs:
                flat = {**r, **{f"holdout_{k}": v for k, v in r.get("holdout", {}).items()},
                        **{f"dev_{k}": v for k, v in r.get("dev", {}).items()}}
                w.writerow(flat)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()

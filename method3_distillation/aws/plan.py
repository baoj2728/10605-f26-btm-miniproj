"""
Helper for method3_distillation/aws/run_all.sh: throughput probes, step sizing from measured throughput, and choosing alpha.

    python3 method3_distillation/aws/plan.py probe              # short no-save runs of distill.py -> runs/plan.json
    python3 method3_distillation/aws/plan.py flags              # --micro-batch N --[no-]compile, as chosen by the probes
    python3 method3_distillation/aws/plan.py steps 0.5 100      # optimizer steps that fill 100 minutes of training at alpha 0.5
    python3 method3_distillation/aws/plan.py pick               # the distillation alpha (0 or 0.5) with the lowest held-out loss

Choosing alpha uses only the held-out tail of the pool (never dev).
"""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLAN = os.path.join(ROOT, "runs", "plan.json")
TOKENS_PER_STEP = 32 * 2048
PROBE_STEPS = 25


def run_probe(alpha, compile_, micro_batch):
    """Steady tokens/s of a short no-save run, or None if it failed (for example out of memory)."""
    out = os.path.join(ROOT, "runs", f"probe_a{alpha}_c{int(compile_)}_mb{micro_batch}")
    cmd = [sys.executable, os.path.join(ROOT, "method3_distillation", "distill.py"), "--out", out, "--alpha", str(alpha),
           "--steps", str(PROBE_STEPS), "--micro-batch", str(micro_batch), "--no-save", "--log-every", "5",
           "--compile" if compile_ else "--no-compile"]
    try:
        subprocess.run(cmd, check=True, timeout=600, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"probe alpha={alpha} compile={compile_} mb={micro_batch}: failed ({type(e).__name__})", flush=True)
        return None
    summary = json.loads(open(os.path.join(out, "train.log")).read().strip().splitlines()[-1][len("SUMMARY "):])
    print(f"probe alpha={alpha} compile={compile_} mb={micro_batch}: {summary['steady_tokens_per_s']} tok/s, "
          f"peak {summary['peak_mem_gb']} GB", flush=True)
    return summary["steady_tokens_per_s"]


def probe():
    results = {}
    for compile_ in (True, False):  # distillation is the expensive case: choose compile and micro-batch there
        for mb in (4, 2):
            tps = run_probe(0.5, compile_, mb)
            if tps:
                results[(compile_, mb)] = tps
                break
    if not results:
        raise SystemExit("every distillation probe failed")
    (compile_, mb), kd_tps = max(results.items(), key=lambda kv: kv[1])
    ce_tps = run_probe(1.0, compile_, mb) or run_probe(1.0, False, mb)
    plan = {"compile": compile_, "micro_batch": mb, "tokens_per_s": {"distill": kd_tps, "ce": ce_tps},
            "probes": {f"compile={c},mb={m}": t for (c, m), t in results.items()}}
    json.dump(plan, open(PLAN, "w"), indent=1)
    print(json.dumps(plan), flush=True)


def main():
    cmd = sys.argv[1]
    if cmd == "probe":
        return probe()
    plan = json.load(open(PLAN))
    if cmd == "flags":
        print(f"--micro-batch {plan['micro_batch']} {'--compile' if plan['compile'] else '--no-compile'}")
    elif cmd == "steps":
        alpha, minutes = float(sys.argv[2]), float(sys.argv[3])
        tps = plan["tokens_per_s"]["ce" if alpha >= 1 else "distill"]
        print(int(minutes * 60 * tps / TOKENS_PER_STEP))
    elif cmd == "pick":
        scores = {a: json.load(open(os.path.join(ROOT, "runs", f"abl_a{a}", "eval", "heldout.json")))["mean"]
                  for a in ("0", "0.5")}
        print(min(scores, key=scores.get))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()

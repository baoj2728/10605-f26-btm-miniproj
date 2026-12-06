#!/bin/bash
# Every stage of the distillation experiment on one g5.xlarge, in order, unattended:
#   nohup setsid bash method3_distillation/aws/run_all.sh > runs/run_all.log 2>&1 &
# Each stage start/end goes to runs/stages.log with a UTC timestamp; the last line is DONE or FAILED <stage>.
# Every command has a timeout, and the final recipe runs under `timeout 2h` (the 2-hour rule).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
mkdir -p runs/baselines
stage() { echo "$(date -u +%FT%TZ) $*" | tee -a runs/stages.log; }
fail() { stage "FAILED $*"; exit 1; }

stage "START 0 environment"
{ nvidia-smi; $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"; } \
  > runs/env.txt 2>&1 || fail "0 environment"
stage "END 0 environment"

# ---- 1. Baselines: per-window dev losses of the provided models, and the official scorer on the generalist
stage "START 1 baselines"
for m in generalist expert_math expert_code expert_medicine expert_history; do
  timeout 15m $PY method3_distillation/tools/eval_windows.py models/$m.bin --out runs/baselines/$m.dev.json || fail "1 eval $m"
done
timeout 15m $PY method3_distillation/tools/eval_windows.py models/generalist.bin --split heldout --windows 128 \
  --out runs/baselines/generalist.heldout.json || fail "1 heldout"
mkdir -p runs/generalist && cp solutions/gpt_model_def.py runs/generalist/model_def.py \
  && ln -sf ../../models/generalist.bin runs/generalist/model.bin
timeout 15m $PY code/create_submission.py runs/generalist || fail "1 create_submission"
stage "END 1 baselines"

# ---- 2. Throughput probes: choose compile / micro-batch, measure tokens/s for sizing the runs
stage "START 2 probes"
timeout 40m $PY method3_distillation/aws/plan.py probe || fail "2 probes"
FLAGS=$($PY method3_distillation/aws/plan.py flags)
stage "END 2 probes ($FLAGS)"

# ---- 3. Alpha ablations: 20 minutes of training each, same seed and data order; alpha chosen on held-out pool
for a in 1 0 0.5; do
  stage "START 3 ablation alpha=$a"
  steps=$($PY method3_distillation/aws/plan.py steps $a 20)
  timeout 35m $PY method3_distillation/distill.py --out runs/abl_a$a --alpha $a --steps $steps --max-minutes 30 $FLAGS \
    > /dev/null || fail "3 ablation alpha=$a"
  timeout 15m $PY method3_distillation/tools/eval_windows.py runs/abl_a$a --split heldout --windows 128 \
    --out runs/abl_a$a/eval/heldout.json || fail "3 heldout alpha=$a"
  timeout 15m $PY method3_distillation/tools/eval_windows.py runs/abl_a$a --out runs/abl_a$a/eval/dev.json || fail "3 dev alpha=$a"
  rm -f runs/abl_a$a/model.bin  # the ablation weights are not needed after scoring
  stage "END 3 ablation alpha=$a ($steps steps)"
done
ALPHA=$($PY method3_distillation/aws/plan.py pick)
stage "CHOSE alpha=$ALPHA (lowest held-out pool loss among 0, 0.5)"

# ---- 4. The final recipe (timed, capped) and 5. the compute-matched CE control (same wall-clock)
for run in distill control; do
  a=$ALPHA; [ $run = control ] && a=1
  steps=$($PY method3_distillation/aws/plan.py steps $a 100)
  stage "START $([ $run = distill ] && echo 4 || echo 5) $run alpha=$a steps=$steps"
  start=$(date +%s)
  timeout 2h $PY method3_distillation/distill.py --out runs/$run --alpha $a --steps $steps --ckpt-every $((steps / 4)) \
    --max-minutes 112 $FLAGS > /dev/null || fail "$run (exit $?)"
  stage "END $run: $(( $(date +%s) - start )) s wall-clock"
done

# ---- 6. Official scorer on both, and per-window dev losses of the finals and their checkpoints
stage "START 6 scoring"
for run in distill control; do
  timeout 15m $PY code/create_submission.py runs/$run || fail "6 create_submission $run"
  timeout 15m $PY method3_distillation/tools/eval_windows.py runs/$run --out runs/$run/eval/dev.json || fail "6 dev $run"
  for c in runs/$run/ckpt/*.bin; do
    timeout 15m $PY method3_distillation/tools/eval_windows.py $c --out runs/$run/eval/$(basename $c .bin).dev.json || fail "6 $c"
  done
done
stage "END 6 scoring"
stage "DONE"

#!/usr/bin/env bash
# Run the solutions, score each with create_submission.py, then shut the instance down 3 minutes later.
#
#   cd ~/10605-f26-btm-miniproj
#   tmux new -s run './method2_aim_merge/run_and_shutdown.sh'          # survives an SSH disconnect
#   sudo shutdown -c                                                   # cancel the shutdown during the 3-minute window
#
# Edit the RUNS list below: each entry is "<output directory>|<command that writes it>".
# The shutdown happens whether the runs succeed or fail (and if you Ctrl-C), so a broken run never
# leaves the instance billing. Everything is logged to method2_aim_merge/logs/run_<timestamp>.log.

set -uo pipefail

SHUTDOWN_MINUTES=${SHUTDOWN_MINUTES:-3}  # SHUTDOWN_MINUTES=none ./method2_aim_merge/run_and_shutdown.sh keeps the instance up
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

A="python3 method2_aim_merge/aim_merge.py --eval holdout"
RUNS=(
  "runs/abl_saliency_experts_mean|$A --out runs/abl_saliency_experts_mean --saliency experts --combine mean"
  "runs/abl_saliency_experts_max|$A --out runs/abl_saliency_experts_max --saliency experts --combine max"
  "runs/abl_power0.5|$A --out runs/abl_power0.5 --power 0.5"
  "runs/abl_aim_mlp|$A --out runs/abl_aim_mlp --aim-on mlp"
  "runs/abl_aim_attn|$A --out runs/abl_aim_attn --aim-on attn"
)

mkdir -p method2_aim_merge/logs
LOG="method2_aim_merge/logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

schedule_shutdown() {
  [ "$SHUTDOWN_MINUTES" = none ] && return
  echo
  echo "=== $(date '+%F %T') shutting down in ${SHUTDOWN_MINUTES} minutes (cancel: sudo shutdown -c) ==="
  sudo shutdown -h "+${SHUTDOWN_MINUTES}"
}
trap schedule_shutdown EXIT

# Use the virtual environment if there is one (see the AMI setup notes).
if [ -f "$HOME/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$HOME/venv/bin/activate"
fi

echo "=== $(date '+%F %T') start in $REPO ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
if ! python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "PyTorch sees no GPU: check nvidia-smi and torch==2.10.0. Not running anything."
  exit 1
fi

# Fetch models/ and pool/ the first time (download_data.py checks them against MANIFEST.sha256).
if [ ! -f models/seed.bin ] || [ ! -d pool ]; then
  echo "=== downloading data ==="
  python3 code/download_data.py || { echo "download failed"; exit 1; }
fi

failed=0
summary=()
for entry in "${RUNS[@]}"; do
  out="${entry%%|*}"
  cmd="${entry#*|}"
  echo
  echo "=== $(date '+%F %T') run: $cmd ==="
  start=$(date +%s)
  if ! bash -c "$cmd"; then
    echo "!!! solution failed: $out"
    summary+=("$out  FAILED (solution)")
    failed=1
    continue
  fi
  echo "=== $(date '+%F %T') submission: $out ($(( $(date +%s) - start ))s to build) ==="
  if python3 code/create_submission.py "$out"; then
    result=$(grep '^RESULT' "$out/submission.log" | tail -1)
    summary+=("$out  ${result:-no RESULT line}")
  else
    echo "!!! create_submission failed: $out"
    summary+=("$out  FAILED (submission)")
    failed=1
  fi
done

echo
echo "=== summary ==="
printf '%s\n' "${summary[@]}"
echo "log: $LOG"
exit $failed

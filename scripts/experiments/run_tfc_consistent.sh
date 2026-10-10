#!/usr/bin/env bash
set -euo pipefail
source /root/autodl-tmp/env.sh

experiment_root=/root/autodl-tmp/tfc-consistent-20261010
experiment_source=/root/autodl-tmp/tfc-rescue-sources/consistent-v2
(set -o noclobber; echo "$$" > "$experiment_root/status/queue.pid")
trap 'echo $? > "$experiment_root/status/queue.exit"' EXIT

for experiment_holdout in 0 1; do
  experiment_name="prcc-448-e10-tfc-consistent-s0-h${experiment_holdout}"
  uv run --project /root/autodl-tmp/T2C-ReID --frozen --no-sync python \
    "$experiment_root/scripts/run_tfc_rescue.py" consistent \
    --seed 0 --holdout-seed "$experiment_holdout" \
    --source "$experiment_source" --artifacts "$experiment_root" \
    --checkpoint-root "$experiment_root/checkpoints" \
    > "$experiment_root/logs/$experiment_name.log" 2>&1
  uv run --project /root/autodl-tmp/T2C-ReID --frozen --no-sync python \
    "$experiment_root/scripts/audit_consistent_run.py" \
    --artifacts "$experiment_root" --holdout-seed "$experiment_holdout" \
    > "$experiment_root/logs/$experiment_name.audit.log" 2>&1
done
echo "Completed both predeclared holdouts and independent verification"

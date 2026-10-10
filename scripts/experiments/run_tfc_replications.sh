#!/usr/bin/env bash
set -euo pipefail
source /root/autodl-tmp/env.sh

replication_root=/autodl-fs/data/t2c-tfc-followup-20261010
restart_root=/autodl-fs/data/t2c-tfc-restart-20261010
baseline_root=/autodl-fs/data/t2c-reid-20261009
replication_source=/root/autodl-tmp/tfc-rescue-sources/control
replication_work=/root/autodl-tmp/tfc-followup-checkpoints
(set -o noclobber; echo "$$" > "$replication_root/status/queue.pid")
trap 'echo $? > "$replication_root/status/queue.exit"' EXIT

for replication_gate in \
  "$restart_root/status/prcc-448-e10-tfc-no-cross-modal-s0.exit" \
  "$restart_root/status/prcc-448-e10-tfc-no-cross-modal-s0.verify.exit" \
  "$restart_root/status/duplicate-best-cleanup.exit"; do
  echo "Waiting for successful gate: $replication_gate"
  while [[ ! -f "$replication_gate" ]]; do sleep 30; done
  [[ $(cat "$replication_gate") == 0 ]] || exit 1
done

replication_python() {
  uv run --project /root/autodl-tmp/T2C-ReID --frozen --no-sync python "$@"
}

run_case() {
  local experiment_variant=$1 experiment_seed=$2 experiment_holdout=$3
  local experiment_name="prcc-448-e10-tfc-$1-s$2-h$3"
  echo "Running and verifying: $experiment_name"
  replication_python "$replication_root/scripts/run_tfc_rescue.py" \
    "$experiment_variant" --seed "$experiment_seed" --holdout-seed "$experiment_holdout" \
    --source "$replication_source" --checkpoint-root "$replication_work" \
    --artifacts "$replication_root" > "$replication_root/logs/$experiment_name.log" 2>&1
  replication_python "$replication_root/scripts/verify_tfc_runs.py" \
    --artifacts "$replication_root" "$experiment_name"
}

run_case weak 1 0
replication_python "$replication_root/scripts/compare_stage1_models.py" \
  --baseline "$baseline_root/stage1-checkpoints/prcc-cos-lr2e6-448-e10-s1-lld09-ema997-20261009/stage1_last.pth" \
  --candidate "$replication_root/checkpoints/prcc-448-e10-tfc-weak-s1-h0/stage1_last.pth" \
  --output "$replication_root/weak-s1-h0-stage1-comparison.json"
replication_python "$replication_root/scripts/summarize_tfc_pair.py" \
  --baseline "$baseline_root/checkpoints/prcc-cos-lr2e6-448-e10-notfc-s1-lld09-ema997-20261009/last.pth" \
  --candidate "$replication_root/checkpoints/prcc-448-e10-tfc-weak-s1-h0/last.pth" \
  --variant weak-vs-no-tfc --expected-epoch 70 \
  --output "$replication_root/weak-s1-h0-final-comparison.json"

run_case no-tfc 0 1
run_case weak 0 1
replication_python "$replication_root/scripts/compare_stage1_models.py" \
  --baseline "$replication_root/checkpoints/prcc-448-e10-tfc-no-tfc-s0-h1/stage1_last.pth" \
  --candidate "$replication_root/checkpoints/prcc-448-e10-tfc-weak-s0-h1/stage1_last.pth" \
  --output "$replication_root/weak-s0-h1-stage1-comparison.json"
replication_python "$replication_root/scripts/summarize_tfc_pair.py" \
  --baseline "$replication_root/checkpoints/prcc-448-e10-tfc-no-tfc-s0-h1/last.pth" \
  --candidate "$replication_root/checkpoints/prcc-448-e10-tfc-weak-s0-h1/last.pth" \
  --variant weak-vs-no-tfc --expected-epoch 70 \
  --output "$replication_root/weak-s0-h1-final-comparison.json"
echo "Completed all predeclared replications"

#!/usr/bin/env bash
# Run on the AutoDL host. Keep the September checkpoints unchanged.
set -euo pipefail

source /root/autodl-tmp/env.sh
cd /root/autodl-tmp/T2C-ReID
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1

artifact_root=/autodl-fs/data/t2c-reid-20261009
checkpoint_root=$artifact_root/checkpoints
case "${1:?Choose 448-s0, 392-s1, or a 448-e10[-notfc]-s[01] experiment}" in
  448-s0)
    original_run=prcc-cos-lr2e6-e20-448-lld09-ema997-s0
    run_name=${original_run}-resume-20261009
    variant=(seed=0 image_height=448 image_width=224 epochs=20 "resume=checkpoints/$original_run/last.pth")
    ;;
  392-s1)
    original_run=prcc-cos-lr2e6-e20-lld09-ema997-s1
    run_name=${original_run}-resume-20261009
    variant=(seed=1 image_height=392 image_width=196 epochs=20 "resume=checkpoints/$original_run/last.pth")
    ;;
  448-e10-s0|448-e10-s1|448-e10-notfc-s0|448-e10-notfc-s1)
    experiment=$1
    seed=${experiment##*-s}
    run_name=prcc-cos-lr2e6-${experiment}-lld09-ema997-20261009
    checkpoint_root=${T2C_CHECKPOINT_ROOT:-/root/autodl-tmp/t2c-reid-20261009/checkpoints}
    variant=("seed=$seed" image_height=448 image_width=224 epochs=10 resume=null)
    if [[ "$experiment" == *-notfc-* ]]; then
      variant+=(tfc_weight=0.0)
    fi
    ;;
  *)
    echo "Unsupported experiment: $1" >&2
    exit 2
    ;;
esac
output_dir=$checkpoint_root/$run_name
archive_dir=$artifact_root/checkpoints/$run_name
if [[ -e "$output_dir" ]]; then
  echo "Output already exists; inspect it before restarting: $output_dir" >&2
  exit 1
fi
mkdir -p "$output_dir" "$artifact_root/configs" "$artifact_root/status"
# An exit record is written only when the whole run, including archiving, ends.
trap 'printf "%s\n" "$?" > "$artifact_root/status/$run_name.exit"' EXIT
args=(
  "${variant[@]}"
  triplet_metric=cosine image_encoder_lr=0.000002
  validation_interval=1
  model_ema_decay=0.997 image_encoder_layer_decay=0.9
  validation_holdout_ids=20 validation_holdout_seed=0
  "run_name=$run_name" "checkpoint_dir=$output_dir"
  "hydra.run.dir=$artifact_root/hydra/$run_name"
)
uv run --frozen --no-sync train --cfg job "${args[@]}" > "$artifact_root/configs/$run_name.yaml"
printf '%q ' uv run --frozen --no-sync train "${args[@]}"
printf '\n'
date --iso-8601=seconds
set +e
uv run --frozen --no-sync train "${args[@]}"
exit_code=$?
set -e
printf '%s\n' "$exit_code" > "$artifact_root/status/$run_name.train.exit"
if [[ "$exit_code" -eq 0 && "$output_dir" != "$archive_dir" ]]; then
  if [[ -e "$archive_dir" ]]; then
    echo "Archive already exists; refusing to overwrite: $archive_dir" >&2
    exit 1
  fi
  cp -a -- "$output_dir" "$archive_dir"
  (cd "$output_dir" && sha256sum ./*.pth) > "$artifact_root/configs/$run_name.sha256"
  (cd "$archive_dir" && sha256sum -c "$artifact_root/configs/$run_name.sha256")
fi
date --iso-8601=seconds
exit "$exit_code"

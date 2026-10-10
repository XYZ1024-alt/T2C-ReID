#!/usr/bin/env bash
# Queue one explicit experiment after a successful, archived predecessor.
set -euo pipefail
predecessor_pid=${1:?Missing predecessor PID}
predecessor_name=${2:?Missing predecessor run name}
next_experiment=${3:?Missing next experiment}
artifact_root=/autodl-fs/data/t2c-reid-20261009
status_file=$artifact_root/status/$predecessor_name.exit
printf 'Waiting for %s (PID %s) before %s\n' "$predecessor_name" "$predecessor_pid" "$next_experiment"
while [[ ! -f "$status_file" ]]; do
  if ! kill -0 "$predecessor_pid" 2>/dev/null; then
    echo "Predecessor disappeared without an exit record: $predecessor_name" >&2
    exit 1
  fi
  sleep 30
done
if [[ "$(cat "$status_file")" != 0 ]]; then
  echo "Predecessor failed; not starting $next_experiment" >&2
  exit 1
fi
exec bash "$artifact_root/scripts/run_prcc_20261009.sh" "$next_experiment"

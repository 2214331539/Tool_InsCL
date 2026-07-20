#!/usr/bin/env bash
set -euo pipefail

INSCL_ROOT="${INSCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/InsCL}"
MIN_FREE_MIB="${MIN_FREE_MIB:-30000}"
MAX_UTIL="${MAX_UTIL:-20}"
POLL_SECONDS="${POLL_SECONDS:-60}"

while true; do
  selected=""
  while IFS=',' read -r index free util; do
    index="${index// /}"
    free="${free// /}"
    util="${util// /}"
    if (( free >= MIN_FREE_MIB && util <= MAX_UTIL )); then
      selected="$index"
      break
    fi
  done < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)

  if [[ -n "$selected" ]]; then
    echo "[gpu-waiter] selected GPU $selected at $(date --iso-8601=seconds)"
    export GPU="$selected"
    exec "$INSCL_ROOT/scripts/run_classifier_aligned_last_nonpad_trend.sh"
  fi
  echo "[gpu-waiter] no eligible GPU; waiting ${POLL_SECONDS}s at $(date --iso-8601=seconds)"
  sleep "$POLL_SECONDS"
done

#!/usr/bin/env bash
set -euo pipefail

INSCL_ROOT="${INSCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/InsCL}"
PYTHON="${PYTHON:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL/.venv/bin/python}"
SOURCE_RUN_ROOT="${SOURCE_RUN_ROOT:-${INSCL_ROOT}/tool_inscl_runs_faithful}"
OUTPUT_RUN_ROOT="${OUTPUT_RUN_ROOT:-${INSCL_ROOT}/tool_inscl_runs_faithful_converged}"
GPU="${GPU:-0}"

cd "$INSCL_ROOT"
export PYTHONPATH="$INSCL_ROOT:${PYTHONPATH:-}"
export TOOL_INSCL_FAITHFUL_RUN_ROOT="$OUTPUT_RUN_ROOT"
export TOKENIZERS_PARALLELISM=false

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_faithful.long_run \
  --inscl_root "$INSCL_ROOT" \
  --source_run_root "$SOURCE_RUN_ROOT" \
  --output_run_root "$OUTPUT_RUN_ROOT" \
  --device cuda:0 \
  --base_min_epochs 5 \
  --base_max_epochs 10 \
  --incremental_min_epochs 2 \
  --incremental_max_epochs 10 \
  --early_stopping_patience 1 \
  --early_stopping_abs_delta 0 \
  --early_stopping_relative_delta 0.05 \
  --early_stopping_mode relative_loss_decrease

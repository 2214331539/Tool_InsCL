#!/usr/bin/env bash
set -euo pipefail

INSCL_ROOT="${INSCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/InsCL}"
TOOLHCL_ROOT="${TOOLHCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL}"
TRANSACTION_ROOT="${TRANSACTION_ROOT:-/data/ptf/Toolret/Transaction}"
PYTHON="${PYTHON:-${TOOLHCL_ROOT}/.venv/bin/python}"
MODEL_PATH="${LLAMA_PATH:-/data/ptf/models_hf/Meta-Llama-3-8B}"
GPU="${GPU:?Set GPU to one physical GPU index}"
DATA_ROOT="${DATA_ROOT:-/data/ptf/tool_inscl_classifier_unified_transaction_leaky_multiepoch}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${DATA_ROOT}/checkpoints}"
ASSET_ROOT="${ASSET_ROOT:-${DATA_ROOT}/assets}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
MIN_EPOCHS="${MIN_EPOCHS:-10}"
EARLY_STOP_RELATIVE="${EARLY_STOP_RELATIVE:-0.05}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-1}"
MIN_GPU_MEMORY_MIB="${MIN_GPU_MEMORY_MIB:-40000}"
RESUME="${RESUME:-0}"
STAGES=(base task1 task2 task3 task4)

cd "$INSCL_ROOT"
mkdir -p "$RUN_ROOT" "$CHECKPOINT_ROOT" "$ASSET_ROOT"
export PYTHONPATH="$INSCL_ROOT:$TOOLHCL_ROOT:${PYTHONPATH:-}"
export TOOL_INSCL_STAGES="base,task1,task2,task3,task4"
export TOOL_INSCL_DATASET_ROOT="$TRANSACTION_ROOT"
export TOOL_INSCL_CLASSIFIER_UNIFIED_RUN_ROOT="$RUN_ROOT"
export TOOL_INSCL_CLASSIFIER_UNIFIED_CHECKPOINT_ROOT="$CHECKPOINT_ROOT"
export TOOL_INSCL_ASSET_ROOT="$ASSET_ROOT"
export TOKENIZERS_PARALLELISM=false

LOG_PATH="$RUN_ROOT/full_pipeline.log"
EXIT_PATH="$RUN_ROOT/pipeline.exit"
rm -f "$EXIT_PATH"
exec > >(tee -a "$LOG_PATH") 2>&1

finalize() {
  status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$EXIT_PATH"
  echo "[classifier-unified-transaction-multiepoch][pipeline] finished status=$status time=$(date --iso-8601=seconds)"
  exit "$status"
}
trap finalize EXIT

read -r gpu_free gpu_util < <(
  nvidia-smi --id="$GPU" --query-gpu=memory.free,utilization.gpu \
    --format=csv,noheader,nounits | tr -d ','
)
echo "[classifier-unified-transaction-multiepoch][pipeline] started=$(date --iso-8601=seconds) gpu=$GPU free=${gpu_free}MiB util=${gpu_util}%"
echo "[classifier-unified-transaction-multiepoch][pipeline] source=$TRANSACTION_ROOT"
echo "[classifier-unified-transaction-multiepoch][pipeline] data_policy=original-train-with-eval-query-overlap-retained"
echo "[classifier-unified-transaction-multiepoch][pipeline] stages=${STAGES[*]}"
echo "[classifier-unified-transaction-multiepoch][pipeline] run_root=$RUN_ROOT"
echo "[classifier-unified-transaction-multiepoch][pipeline] checkpoint_root=$CHECKPOINT_ROOT"
echo "[classifier-unified-transaction-multiepoch][pipeline] asset_root=$ASSET_ROOT"
echo "[classifier-unified-transaction-multiepoch][pipeline] max_epochs=$MAX_EPOCHS min_epochs=$MIN_EPOCHS early_stop_relative=$EARLY_STOP_RELATIVE patience=$EARLY_STOP_PATIENCE"
if (( gpu_free < MIN_GPU_MEMORY_MIB || gpu_util > 10 )); then
  echo "[classifier-unified-transaction-multiepoch][pipeline] GPU $GPU is not sufficiently free"
  exit 2
fi
if [[ "$RESUME" != "1" ]]; then
  for stage in "${STAGES[@]}"; do
    if [[ -e "$CHECKPOINT_ROOT/$stage.pt" ]]; then
      echo "[classifier-unified-transaction-multiepoch][pipeline] refusing to overwrite $CHECKPOINT_ROOT/$stage.pt"
      exit 3
    fi
  done
fi

COMMON=(
  --inscl_root "$INSCL_ROOT"
  --toolhcl_root "$TOOLHCL_ROOT"
  --model_path "$MODEL_PATH"
  --device cuda:0
  --base_epochs "$MAX_EPOCHS"
  --incremental_epochs "$MAX_EPOCHS"
  --min_epochs "$MIN_EPOCHS"
  --early_stopping_relative_improvement "$EARLY_STOP_RELATIVE"
  --early_stopping_patience "$EARLY_STOP_PATIENCE"
  --allow_eval_query_overlap
  --learning_rate 1e-4
)

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.test_unified_classifier
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.test_early_stopping
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.smoke_model \
  --model_path "$MODEL_PATH" --device cuda:0
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" prepare
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" train
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" diagnose-inheritance
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" evaluate
"$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" report

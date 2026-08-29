#!/usr/bin/env bash
set -euo pipefail

SEED="${1:?seed required}"
GPU="${2:?physical GPU index required}"
INSCL_ROOT="${INSCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/InsCL}"
TOOLHCL_ROOT="${TOOLHCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL}"
PYTHON="${PYTHON:-${TOOLHCL_ROOT}/.venv/bin/python}"
MODEL_PATH="${LLAMA_PATH:-/data/ptf/models_hf/Meta-Llama-3-8B}"
DATA_ROOT="${DATA_ROOT:-/data/ptf/tool_inscl_classifier_unified_toolbench_seed${SEED}}"
RUN_ROOT="${RUN_ROOT:-${DATA_ROOT}/runs}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${DATA_ROOT}/checkpoints}"
ASSET_ROOT="${ASSET_ROOT:-${DATA_ROOT}/assets}"
REFERENCE_ASSETS="${REFERENCE_ASSETS:-/data/ptf/tool_inscl_classifier_unified_trend1/assets}"
MIN_GPU_MEMORY_MIB="${MIN_GPU_MEMORY_MIB:-35000}"
STAGES=(base task1 task2 task3)

cd "$INSCL_ROOT"
mkdir -p "$RUN_ROOT" "$CHECKPOINT_ROOT" "$ASSET_ROOT"
export PYTHONPATH="$INSCL_ROOT:$TOOLHCL_ROOT:${PYTHONPATH:-}"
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
  echo "[classifier-unified-toolbench][pipeline] finished status=$status time=$(date --iso-8601=seconds)"
  exit "$status"
}
trap finalize EXIT

read -r gpu_free gpu_util < <(
  nvidia-smi --id="$GPU" --query-gpu=memory.free,utilization.gpu \
    --format=csv,noheader,nounits | tr -d ','
)
echo "[classifier-unified-toolbench][pipeline] started=$(date --iso-8601=seconds) seed=$SEED gpu=$GPU free=${gpu_free}MiB util=${gpu_util}%"
echo "[classifier-unified-toolbench][pipeline] run_root=$RUN_ROOT"
echo "[classifier-unified-toolbench][pipeline] schedule=full-data-one-epoch-each-stage"
if (( gpu_free < MIN_GPU_MEMORY_MIB || gpu_util > 10 )); then
  echo "[classifier-unified-toolbench][pipeline] GPU $GPU is not sufficiently free"
  exit 2
fi
for stage in "${STAGES[@]}"; do
  if [[ -e "$CHECKPOINT_ROOT/$stage.pt" ]]; then
    echo "[classifier-unified-toolbench][pipeline] refusing to overwrite $CHECKPOINT_ROOT/$stage.pt"
    exit 3
  fi
done

# Embeddings are deterministic across seeds. Reuse them without copying the
# 100 MB cache; data, tags, replay, checkpoints, and metrics remain seed-local.
if [[ ! -e "$ASSET_ROOT/embeddings" && -d "$REFERENCE_ASSETS/embeddings" ]]; then
  ln -s "$REFERENCE_ASSETS/embeddings" "$ASSET_ROOT/embeddings"
fi

COMMON=(
  --inscl_root "$INSCL_ROOT"
  --toolhcl_root "$TOOLHCL_ROOT"
  --model_path "$MODEL_PATH"
  --device cuda:0
  --seed "$SEED"
  --base_epochs 1
  --incremental_epochs 1
  --learning_rate 1e-4
)

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.test_unified_classifier
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.smoke_model \
  --model_path "$MODEL_PATH" --device cuda:0
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" prepare
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" train
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" diagnose-inheritance
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" evaluate
"$PYTHON" -u -m tool_inscl_classifier_unified.cli "${COMMON[@]}" report

#!/usr/bin/env bash
set -euo pipefail

INSCL_ROOT="${INSCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/InsCL}"
TOOLHCL_ROOT="${TOOLHCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL}"
PYTHON="${PYTHON:-${TOOLHCL_ROOT}/.venv/bin/python}"
MODEL_PATH="${LLAMA_PATH:-/data/ptf/models_hf/Meta-Llama-3-8B}"
GPU="${GPU:?Set GPU to one physical GPU index}"
RUN_ROOT="${RUN_ROOT:-${INSCL_ROOT}/tool_inscl_runs_classifier_aligned_last_nonpad_full}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${INSCL_ROOT}/checkpoints/tool_inscl_classifier_aligned_last_nonpad_full}"
SHARED_ASSETS="${SHARED_ASSETS:-${INSCL_ROOT}/tool_inscl_runs_faithful_converged/shared}"
REPLAY_ASSETS="${REPLAY_ASSETS:-${INSCL_ROOT}/tool_inscl_runs_faithful_converged/inscl/replay}"

cd "$INSCL_ROOT"
mkdir -p "$RUN_ROOT" "$CHECKPOINT_ROOT"
export PYTHONPATH="$INSCL_ROOT:$TOOLHCL_ROOT:${PYTHONPATH:-}"
export TOOL_INSCL_CLASSIFIER_ALIGNED_RUN_ROOT="$RUN_ROOT"
export TOOL_INSCL_CLASSIFIER_ALIGNED_CHECKPOINT_ROOT="$CHECKPOINT_ROOT"
export TOOL_INSCL_SHARED_ASSET_ROOT="$SHARED_ASSETS"
export TOOL_INSCL_REPLAY_ASSET_ROOT="$REPLAY_ASSETS"
export TOKENIZERS_PARALLELISM=false

LOG_PATH="$RUN_ROOT/full_pipeline.log"
EXIT_PATH="$RUN_ROOT/pipeline.exit"
rm -f "$EXIT_PATH"
exec > >(tee -a "$LOG_PATH") 2>&1

finalize() {
  status=$?
  trap - EXIT
  printf '%s\n' "$status" > "$EXIT_PATH"
  echo "[classifier-aligned-last-nonpad-full][pipeline] finished status=$status time=$(date --iso-8601=seconds)"
  exit "$status"
}
trap finalize EXIT

read -r gpu_free gpu_util < <(
  nvidia-smi --id="$GPU" --query-gpu=memory.free,utilization.gpu \
    --format=csv,noheader,nounits | tr -d ','
)
echo "[classifier-aligned-last-nonpad-full][pipeline] started=$(date --iso-8601=seconds) gpu=$GPU free=${gpu_free}MiB util=${gpu_util}%"
echo "[classifier-aligned-last-nonpad-full][pipeline] run_root=$RUN_ROOT"
echo "[classifier-aligned-last-nonpad-full][pipeline] checkpoint_root=$CHECKPOINT_ROOT"
echo "[classifier-aligned-last-nonpad-full][pipeline] shared_assets=$(readlink -f "$SHARED_ASSETS")"
echo "[classifier-aligned-last-nonpad-full][pipeline] replay_assets=$(readlink -f "$REPLAY_ASSETS")"
if (( gpu_free < 40000 || gpu_util > 10 )); then
  echo "[classifier-aligned-last-nonpad-full][pipeline] GPU $GPU is not sufficiently free"
  exit 2
fi

for stage in base task1 task2 task3; do
  if [[ -e "$CHECKPOINT_ROOT/$stage.pt" ]]; then
    echo "[classifier-aligned-last-nonpad-full][pipeline] refusing to overwrite $CHECKPOINT_ROOT/$stage.pt"
    exit 3
  fi
done

COMMON=(
  --inscl_root "$INSCL_ROOT"
  --toolhcl_root "$TOOLHCL_ROOT"
  --model_path "$MODEL_PATH"
  --device cuda:0
  --learning_rate 1e-4
)

echo "[classifier-aligned-last-nonpad-full][schedule] base=fixed-10 task1-3=max-10,min-2,relative-loss-delta-5%,patience-1"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_aligned.test_pooling
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_aligned.test_inheritance
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_aligned.smoke_model --device cuda:0

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_aligned.cli \
  "${COMMON[@]}" --base_epochs 10 --incremental_epochs 10 --minimum_epochs 10 \
  --early_stopping_relative_delta 0.05 --early_stopping_patience 1 \
  train-stage --stage base

for stage in task1 task2 task3; do
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_aligned.cli \
    "${COMMON[@]}" --base_epochs 10 --incremental_epochs 10 --minimum_epochs 2 \
    --early_stopping_relative_delta 0.05 --early_stopping_patience 1 \
    train-stage --stage "$stage"
done

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_aligned.cli \
  "${COMMON[@]}" diagnose-inheritance
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u -m tool_inscl_classifier_aligned.cli \
  "${COMMON[@]}" evaluate
"$PYTHON" -u -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" report

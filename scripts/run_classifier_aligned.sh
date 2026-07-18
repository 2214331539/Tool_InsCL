#!/usr/bin/env bash
set -euo pipefail

INSCL_ROOT="${INSCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/InsCL}"
TOOLHCL_ROOT="${TOOLHCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL}"
MODEL_PATH="${LLAMA_PATH:-/data/ptf/models_hf/Meta-Llama-3-8B}"
DEVICE="${DEVICE:-cuda:0}"

cd "$INSCL_ROOT"
export PYTHONPATH="$INSCL_ROOT:$TOOLHCL_ROOT:${PYTHONPATH:-}"

COMMON=(--inscl_root "$INSCL_ROOT" --toolhcl_root "$TOOLHCL_ROOT" --model_path "$MODEL_PATH" --device "$DEVICE")

python -m tool_inscl_classifier_aligned.test_inheritance
python -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" prepare-metadata
python -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" build-embeddings
python -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" build-replay
python -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" train
python -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" diagnose-inheritance
python -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" evaluate
python -m tool_inscl_classifier_aligned.cli "${COMMON[@]}" report

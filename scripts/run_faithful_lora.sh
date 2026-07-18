#!/usr/bin/env bash
set -euo pipefail

INSCL_ROOT="${INSCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/InsCL}"
TOOLHCL_ROOT="${TOOLHCL_ROOT:-/home/PTF/ScienceSpace/ToolHCL/ToolHCHL}"
MODEL_PATH="${LLAMA_PATH:-/data/ptf/models_hf/Meta-Llama-3-8B}"
DEVICE="${DEVICE:-cuda:0}"

cd "$INSCL_ROOT"
export PYTHONPATH="$INSCL_ROOT:$TOOLHCL_ROOT:${PYTHONPATH:-}"

COMMON=(--inscl_root "$INSCL_ROOT" --toolhcl_root "$TOOLHCL_ROOT" --model_path "$MODEL_PATH" --device "$DEVICE")

python -m tool_inscl_faithful.cli "${COMMON[@]}" prepare-metadata
python -m tool_inscl_faithful.cli "${COMMON[@]}" build-embeddings
python -m tool_inscl_faithful.cli "${COMMON[@]}" build-replay
python -m tool_inscl_faithful.cli "${COMMON[@]}" smoke
python -m tool_inscl_faithful.cli "${COMMON[@]}" train-base
python -m tool_inscl_faithful.cli "${COMMON[@]}" train-method --method inscl
python -m tool_inscl_faithful.cli "${COMMON[@]}" evaluate --method inscl

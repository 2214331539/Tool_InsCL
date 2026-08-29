#!/usr/bin/env bash
set -euo pipefail

SEED="${1:?seed required}"
DEVICE="${2:?device required}"
RUN_ROOT="/data/ptf/tool_inscl_faithful_lora_toolret_seed${SEED}"
INSCL_ROOT="/home/PTF/ScienceSpace/ToolHCL/InsCL"
TOOLHCL_ROOT="/home/PTF/ScienceSpace/ToolHCL/ToolHCHL"
PYTHON="${TOOLHCL_ROOT}/.venv/bin/python"

export PYTHONPATH="${INSCL_ROOT}:${TOOLHCL_ROOT}:${PYTHONPATH:-}"
export TOOL_INSCL_FAITHFUL_STAGES="base,task1,task2,task3,task4"
export TOOL_INSCL_DATASET_ROOT="/data/ptf/Toolret/Transaction"
export TOOL_INSCL_FAITHFUL_RUN_ROOT="${RUN_ROOT}"

mkdir -p "${RUN_ROOT}/logs"
cd "${INSCL_ROOT}"
COMMON=(--inscl_root "${INSCL_ROOT}" --toolhcl_root "${TOOLHCL_ROOT}" \
  --model_path /data/ptf/models_hf/Meta-Llama-3-8B --device "${DEVICE}" --seed "${SEED}")

${PYTHON} -m tool_inscl_faithful.cli "${COMMON[@]}" prepare-metadata
mkdir -p "${RUN_ROOT}/inscl"
ln -sfn /data/ptf/tool_inscl_faithful_lora_toolret/inscl/embeddings "${RUN_ROOT}/inscl/embeddings"
${PYTHON} -m tool_inscl_faithful.cli "${COMMON[@]}" build-replay
${PYTHON} -m tool_inscl_faithful.cli "${COMMON[@]}" smoke
${PYTHON} -m tool_inscl_faithful.cli "${COMMON[@]}" train-base
${PYTHON} -m tool_inscl_faithful.cli "${COMMON[@]}" train-method --method inscl
${PYTHON} -m tool_inscl_faithful.cli "${COMMON[@]}" evaluate --method inscl
${PYTHON} -m tool_inscl_faithful.cli "${COMMON[@]}" audit

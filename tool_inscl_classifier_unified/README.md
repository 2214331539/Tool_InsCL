# Tool-InsCL Unified Classifier

This is the maintained Tool-InsCL baseline. It preserves InsCL's dynamic
replay and InsInfo sampling while removing ToolHCL-specific protection:

- frozen Meta-Llama-3-8B backbone, no LoRA;
- one cumulative `Linear(4096, seen_tools)` classifier;
- every classifier row remains trainable at every stage;
- no split old/new heads and no frozen historical rows;
- no prompt pool, router, boxes, task oracle, EWC or distillation;
- raw query input with final non-padding-token pooling;
- full global-candidate cross-entropy and evaluation.

## Data and replay preparation

`prepare` reads ToolHCL's `base -> task1 -> task2 -> task3` raw retrieval
splits without modifying them. It removes exact train/eval query overlap,
constructs one instruction per global Tool/API ID, creates deterministic tags,
encodes those instructions with the same local frozen LLaMA, computes cosine
Wasserstein distances with torch Sinkhorn, and samples a 25% replay budget with
instruction-level InsInfo. All generated assets stay under `ASSET_ROOT`.

## Reproduce the one-epoch result

```bash
cd /path/to/Tool_InsCL
export INSCL_ROOT=$PWD
export TOOLHCL_ROOT=/path/to/ToolHCHL
export LLAMA_PATH=/path/to/Meta-Llama-3-8B
export DATA_ROOT=/data/ptf/tool_inscl_classifier_unified_trend1
export GPU=0
bash scripts/run_classifier_unified_trend1.sh
```

The script executes `prepare`, synthetic classifier tests, a local model smoke
test, one epoch for every stage, inheritance diagnostics, full global eval and
the final report. Existing checkpoints are never overwritten.

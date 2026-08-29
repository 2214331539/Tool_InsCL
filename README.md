# Tool-InsCL Unified Classifier

This repository contains one reproducible continual tool-retrieval baseline:
**Tool-InsCL Unified Classifier (V6)**.

The implementation uses ToolHCL's four-stage data order and global tool-ID
space, InsCL Wasserstein/InsInfo replay, a frozen local Meta-Llama-3-8B feature
encoder, and one cumulative fully trainable classifier. It deliberately has no
frozen historical classifier rows, split old/new heads, LoRA, prompt pool,
router, boxes or task oracle.

## Requirements

```bash
python -m pip install -r requirements.txt
```

The ToolHCL data and local LLaMA model are external dependencies and are never
copied into this repository.

## Full reproduction

```bash
export INSCL_ROOT=/path/to/Tool_InsCL
export TOOLHCL_ROOT=/path/to/ToolHCHL
export LLAMA_PATH=/path/to/Meta-Llama-3-8B
export DATA_ROOT=/data/ptf/tool_inscl_classifier_unified_trend1
export GPU=0
cd "$INSCL_ROOT"
bash scripts/run_classifier_unified_trend1.sh
```

For an isolated random-seed run, pass the seed and physical GPU index. Each
seed gets its own replay manifests, checkpoints, logs, and metrics:

```bash
bash scripts/run_classifier_unified_toolbench_seed.sh 42 0
```

Outputs:

- `$DATA_ROOT/assets`: derived train/eval rows, tags, embeddings and replay;
- `$DATA_ROOT/checkpoints`: `base.pt`, `task1.pt`, `task2.pt`, `task3.pt`;
- `$DATA_ROOT/runs/metrics.json` and `$DATA_ROOT/runs/eval_matrix.csv`.

See [the implementation contract](tool_inscl_classifier_unified/README.md)
and [validated results](RESULTS.md).

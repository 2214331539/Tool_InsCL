# Tool-InsCL Classifier-Aligned

This is the controlled Tool-InsCL variant. It keeps InsCL's replay mechanism
while adopting only ToolHCL's classifier inheritance and classifier-training
rules. ToolHCL-specific prompt/routing structures are deliberately excluded.

## Preserved InsCL mechanism

- Tool/API metadata defines each instruction.
- Full frozen LLaMA instruction embeddings are used for Wasserstein distance.
- Replay budget is `round(current_train_rows * 0.25)`.
- Wasserstein distance dynamically allocates the budget among old tasks.
- Deterministic instruction tags and InsInfo select rows within each old task.
- Current and replay rows are mixed and optimized with global cross-entropy.

## Aligned classifier and training skeleton

The query path is:

```text
raw ToolHCL query
-> frozen Meta-Llama-3-8B full Transformer forward
-> final non-padding token hidden state
-> cumulative global classifier
-> cross-entropy against global tool ID
```

The final query representation is gathered from `attention_mask.sum(1) - 1`.
It is invariant to right-padding length and evaluation batch composition; padded
EOS positions are never used as classifier input.

Classifier inheritance follows ToolHCL's intended CL contract:

```text
base:  train one classifier for all base tools
task1: previous base rows -> frozen old head; task1 rows -> trainable new head
task2: task1 old+new rows -> frozen old head; task2 rows -> trainable new head
task3: task2 old+new rows -> frozen old head; task3 rows -> trainable new head
```

The implementation dynamically reads cumulative row counts and global tool-ID
order from the shared data manifest and previous checkpoint. It never hardcodes
the number of tools.

The classifier keeps float32 master weights for numerical stability while the
frozen LLaMA forward uses bf16. The default classifier learning rate is `1e-4`.

The default schedule runs at most 10 epochs for base and every incremental
stage. After at least two epochs, training stops when the epoch-average global
CE loss decreases by less than 5% relative to the preceding epoch.

## Explicit exclusions

This version contains no:

- LoRA or other trainable LLaMA adapter;
- prompt pool or soft prompt;
- L1/L2 box, center or width;
- router or routing prediction;
- geometry/contrastive routing loss;
- task ID or oracle candidate filtering.

These exclusions are asserted in the model contract and recorded in every run
configuration and checkpoint.

## Run

```bash
cd /home/PTF/ScienceSpace/ToolHCL/InsCL
export PYTHONPATH=$PWD:/home/PTF/ScienceSpace/ToolHCL/ToolHCHL:$PYTHONPATH

python -m tool_inscl_classifier_aligned.test_inheritance
CUDA_VISIBLE_DEVICES=0 python -m tool_inscl_classifier_aligned.smoke_model --device cuda:0

python -m tool_inscl_classifier_aligned.cli prepare-metadata
python -m tool_inscl_classifier_aligned.cli --device cuda:0 build-embeddings
python -m tool_inscl_classifier_aligned.cli --device cuda:0 build-replay
python -m tool_inscl_classifier_aligned.cli --device cuda:0 train
python -m tool_inscl_classifier_aligned.cli diagnose-inheritance
python -m tool_inscl_classifier_aligned.cli --device cuda:0 evaluate
python -m tool_inscl_classifier_aligned.cli report
```

Set these variables to relocate generated artifacts without changing code:

```bash
export TOOL_INSCL_CLASSIFIER_ALIGNED_RUN_ROOT=/data/ptf/tool_inscl_classifier_aligned/runs
export TOOL_INSCL_CLASSIFIER_ALIGNED_CHECKPOINT_ROOT=/data/ptf/tool_inscl_classifier_aligned/checkpoints
export TOOL_INSCL_SHARED_ASSET_ROOT=/data/ptf/tool_inscl_faithful_converged/runs/shared
export TOOL_INSCL_REPLAY_ASSET_ROOT=/data/ptf/tool_inscl_faithful_converged/runs/inscl/replay
```

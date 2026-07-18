# Faithful InsCL-Tool

This package implements InsCL as a model-agnostic replay strategy for ToolHCL's
continual tool-retrieval split. It is intentionally independent from the older
`tool_inscl/` hybrid, which combines ToolHCL routing/prompt machinery with
InsCL-style replay and is retained as `ToolHCL_InsCL_Hybrid`.

## Experiment Contract

All three formal methods use the same model, filtered current-task data,
optimizer, seed, epoch count, effective batch size, classifier, and global
evaluation:

- `no_replay`: current task samples only.
- `random_replay`: uniform old-task allocation and uniform old-train sampling.
- `inscl`: Wasserstein old-task allocation and instruction-level InsInfo sampling.

InsCL changes only which old training rows are replayed. Replay rows and current
rows have equal weight in the global cross-entropy objective.

## Data Flow

1. Read ToolHCL's read-only `retrieval_train.json`, `retrieval_eval.json`, and
   tool dictionaries for `base`, `task1`, `task2`, and `task3`.
2. Reproduce ToolHCL's normalized `(API name, tool name) -> global tool ID`
   mapping. Global IDs are asserted to be contiguous and append-only.
3. Parse each query and positive endpoint into a neutral JSONL row.
4. Hash every eval query, then remove any exact matching query from every train
   split. The source files are never modified.
5. Store source paths and SHA-256 hashes, parse failures, removal counts, label
   ranges, and cumulative candidate counts in `shared/data_manifest.json`.

The formal filtered training counts are:

| Stage | Current rows | Positive tools | Cumulative candidates |
|---|---:|---:|---:|
| base | 177706 | 10570 | 11112 |
| task1 | 10039 | 621 | 11752 |
| task2 | 10700 | 623 | 12392 |
| task3 | 9832 | 621 | 13035 |

## Instruction Mapping

One unique positive tool/API endpoint is one InsCL instruction. A single
instruction contains only training-derived tool schema metadata:

```text
Tool/API Instruction:
Tool Name: ...
API Name: ...
Tool Description: ...
API Description: ...
Tool Category: ...
This API is used to: ...
```

Multiple user queries point to the same instruction and global tool ID. Eval
queries are never used to construct instructions, tags, frequency statistics,
embeddings, or replay manifests.

## Tagging and InsInfo

The server has a base Meta-Llama-3-8B checkpoint but no traceable GPT-4 tag
cache, instruction-tuned local tagger, Phrase-BERT checkpoint, or complete
local sentence-embedding weights. The `sentence-transformers` package is
installed, but its cached MiniLM snapshot contains tokenizer/config files and
no model weights. The formal method is therefore named `InsCL-Tool with
deterministic tag approximation`.

Tags are generated once per instruction from tool/API metadata, normalized to
lowercase snake case, canonicalized, deduplicated, and cached. For each replay
stage, the historical instruction pool defines:

```text
InsInfo(I) = sum over tags in I of log(N / instruction_frequency(tag))
```

`N` is the number of unique historical instructions, not the number of queries.
An instruction has one InsInfo value in a replay stage. Its quota is apportioned
from that value subject to its available training-query capacity. Queries are
then selected without replacement using seed 42.

## Dynamic Replay

Every unique training instruction is encoded once using the complete frozen
LLaMA-3-8B Transformer. Final-layer token states are mean pooled with the
attention mask, L2-normalized, and cached. This is not token-table pooling and
does not use ToolHCL's 384-dimensional router features.

For current stage `i` and historical stage `j`:

```text
cost(a, b) = 1 - cosine(instruction_embedding_a, instruction_embedding_b)
```

The source and target probability masses are empirical query-count masses over
unique instructions. POT is not installed in the experiment environment, so a
torch weighted-Sinkhorn fallback computes each distance and records marginal
errors and iteration counts. The replay budget and old-task allocation are:

```text
budget_i = round(filtered_current_train_size_i * 0.25)
allocation_ij = budget_i * W(i, j) / sum_k W(i, k)
```

Largest-remainder integer apportionment guarantees that allocations sum exactly
to the budget. Random Replay uses the same total budget but uniform old-task
allocation.

## Neutral Retrieval Model

The classifier model receives only:

```text
Instruction:
Given a user request, select the most appropriate tool API.

User Query:
{query}
```

The computation is:

```text
full LLaMA-3-8B Transformer
-> last valid token hidden state
-> one unified global Linear(4096, cumulative_tools)
-> global cross-entropy
```

The LLaMA backbone is frozen. A single shared LoRA adapter (rank 16, alpha 32,
dropout 0.05) is trained on every q/k/v/o projection and inherited across all
stages. The unified float32 classifier is fully trainable, including all old
rows. There are no routers, boxes, prompt pools, task-specific adapters or
heads, local candidate sets, semantic classifier initialization, or auxiliary
losses.

## Continual Inheritance

At a stage transition, the previous LoRA state and complete classifier are
strictly loaded. New randomly initialized rows are appended in global tool-ID
order:

| Stage | Old rows | New rows | Total rows |
|---|---:|---:|---:|
| base | 0 | 11112 | 11112 |
| task1 | 11112 | 640 | 11752 |
| task2 | 11752 | 640 | 12392 |
| task3 | 12392 | 643 | 13035 |

Checkpoint metadata stores the row order and checksums. Training hard-fails if
the previous row count/checksum is inconsistent. At each incremental stage,
old-row gradient norm and probe checksums prove that old classifier rows remain
in the optimizer and change during training.

## Formal Optimization and Evaluation

- 2 epochs per stage, AdamW, seed 42, weight decay 0.01.
- LoRA LR and classifier LR are both `1e-4`.
- bf16 Transformer compute; no quantization and no Flash Attention dependency.
- Micro batch 16, gradient accumulation 2, effective batch 32.
- Maximum query length 160, gradient checkpointing, gradient clipping at 1.0.
- Epoch resume checkpoints include optimizer state; final and best checkpoints
  are separate.

Every checkpoint is evaluated against all cumulative global classifier rows on
every seen eval task. Metrics are Recall@1/3/5, NDCG@1/3/5, MRR, stage average
performance, final average performance, average incremental performance, and
forgetting. No task ID, routing result, replay flag, or gold metadata changes
inference.

## Reproduction

The complete idempotent pipeline is saved at
`tool_inscl_runs_faithful/reproduce_commands.sh`. It prepares the isolated
training cache, builds instruction tags/embeddings/replay, runs smoke and debug
checks, trains the shared base and all three methods, performs every global
evaluation, runs the final audit, and creates the comparison report:

```bash
cd /home/PTF/ScienceSpace/ToolHCL/InsCL
tmux new-session -d -s inscl_tool_faithful_reproduce \
  'bash tool_inscl_runs_faithful/reproduce_commands.sh'
```

The script is resume-safe because completed final checkpoints and metrics are
reused. To resume only the formal train/eval portion when metadata, replay,
smoke, and debug artifacts are already verified, set:

```bash
RUN_PREPARE=0 RUN_SMOKE=0 RUN_DEBUG_PIPELINE=0 \
  bash tool_inscl_runs_faithful/reproduce_commands.sh
```

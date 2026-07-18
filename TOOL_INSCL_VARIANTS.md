# Tool-InsCL Experimental Contract

Only two Tool-InsCL variants are maintained in this repository.

## Version 1: Faithful LLaMA + LoRA

Code: `tool_inscl_faithful/`

```text
query + fixed neutral retrieval instruction
-> complete Meta-Llama-3-8B Transformer
-> inherited shared LoRA on q/k/v/o projections
-> last valid token
-> one unified cumulative float32 classifier
-> global cross-entropy
```

The LLaMA base weights are frozen, but LoRA and every cumulative classifier row
are trainable at every stage. This version does not generate text and does not
use LLaMA for tag generation. Its deterministic tags are produced offline from
training-only Tool/API instruction metadata.

## Version 2: ToolHCL Classifier-Aligned

Code: `tool_inscl_classifier_aligned/`

```text
raw ToolHCL query
-> complete frozen Meta-Llama-3-8B Transformer
-> final sequence-position hidden state
-> ToolHCL-style old/new cumulative classifier
-> global cross-entropy
```

Base trains all base classifier rows. For each incremental stage, the complete
previous classifier is inherited as the frozen old head, and only classifier
rows for newly introduced tools are trainable. Replay examples still affect
the new head through the global softmax denominator, suppressing new-tool
logits on historical queries.

The second version deliberately does not copy ToolHCL's prompt pool, router,
L1/L2 hierarchy, box centers, geometry loss, contrastive routing loss, or gold
box teacher forcing. Those components define ToolHCL rather than InsCL and
would confound a replay-method comparison.

## Variables held constant

- Read-only ToolHCL `base -> task1 -> task2 -> task3` source splits.
- Exact train/eval query-overlap removal policy.
- Global contiguous tool-ID mapping and cumulative candidate counts.
- Meta-Llama-3-8B checkpoint and tokenizer.
- Global cross-entropy and full global-candidate evaluation.
- Replay ratio `0.25`, seed `42`, current/replay sample weighting.
- Wasserstein task allocation, InsInfo within-task sampling and rules tags.
- Recall@1/3/5, NDCG@1/3/5 and MRR definitions.

## Variables intentionally different

| Dimension | Faithful LLaMA + LoRA | Classifier-aligned |
|---|---|---|
| LLaMA adaptation | LoRA rank 16 | frozen, no adapter |
| Classifier | unified, all rows trainable | split, old frozen/new trainable |
| Classifier dtype | float32 | float32 master weights, bf16 LLaMA compute |
| Query template | neutral retrieval instruction prefix | raw ToolHCL query |
| Learning rate | LoRA/classifier `1e-4` | new classifier `1e-4` |

Because these model policies differ, absolute numbers between the two versions
are descriptive rather than a causal estimate of replay quality. Within either
version, InsCL should be compared against random replay using the same model
policy and replay budget when a causal replay ablation is required.

## Artifact isolation

Neither implementation writes to ToolHCL. By default:

- faithful outputs: `tool_inscl_runs_faithful/`;
- classifier-aligned outputs: `tool_inscl_runs_classifier_aligned/`;
- classifier-aligned checkpoints: `checkpoints/tool_inscl_classifier_aligned/`.

All generated artifacts are ignored by Git. Environment variables documented
in each variant README can relocate them to `/data`.

# Tool-InsCL for ToolRet / Transaction

This branch contains the complete ToolRet/Transaction implementations used by
the Tool-InsCL experiments. The paper-faithful comparison implementation is
`tool_inscl_faithful`: a frozen Meta-Llama-3-8B backbone with one inherited
LoRA adapter, one cumulative fully-trainable global classifier, and InsCL
Wasserstein/InsInfo replay. It has no ToolHCL prompt pool, router, boxes, split
classifier heads, frozen historical rows, or task oracle.

The branch also retains `tool_inscl_classifier_unified`, the frozen-backbone
classifier-only implementation used for the earlier Transaction experiments.

## Requirements

```bash
python -m pip install -r requirements.txt
```

The ToolHCL data and local LLaMA model are external dependencies and are never
copied into this repository.

## Faithful ToolRet reproduction

```bash
export INSCL_ROOT=/path/to/Tool_InsCL
export TOOLHCL_ROOT=/path/to/ToolHCHL
cd "$INSCL_ROOT"
bash scripts/run_faithful_toolret_seed.sh 42 cuda:0
```

See `tool_inscl_faithful/README.md` for the model, replay, inheritance,
evaluation, and artifact contract. Source datasets and model weights remain
external and are never copied into this repository.

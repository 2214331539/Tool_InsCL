from pathlib import Path

from tool_inscl_faithful.utils import ensure_dir, read_json, write_json

from .checkpoint import inspect_checkpoint
from .config import STAGES, checkpoint_root, run_root, shared_asset_root
from .evaluation import evaluate_all, print_report
from .trainer import train_stage


def initialize_config(config):
    manifest_path = shared_asset_root(config.inscl_root) / "data_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Shared ToolHCL/InsCL data manifest is missing: {manifest_path}. Run prepare-metadata first."
        )
    manifest = read_json(manifest_path)
    payload = config.to_dict()
    payload.update(
        {
            "stage_total_tool_counts": manifest["stage_total_tool_counts"],
            "output_dir": str(run_root(config.inscl_root)),
            "checkpoint_dir": str(checkpoint_root(config.inscl_root)),
            "method": "Tool-InsCL-ClassifierAligned",
            "classifier": "ToolHCL-style cumulative frozen-old/trainable-new split linear classifier",
            "backbone": "full frozen LLaMA forward without LoRA",
            "query_pooling": "last_nonpad_token",
            "loss": "global cross entropy",
            "replay": "InsCL Wasserstein allocation plus InsInfo-guided sampling",
            "excluded_toolhcl_components": [
                "prompt_pool",
                "router",
                "L1/L2 boxes",
                "geometry_loss",
                "routing_loss",
                "task_id_oracle",
            ],
        }
    )
    ensure_dir(payload["output_dir"])
    ensure_dir(payload["checkpoint_dir"])
    write_json(Path(payload["output_dir"]) / "config.json", payload)
    return payload


def train_all(config, device="cuda:0", train_limit=None):
    payload = initialize_config(config)
    checkpoint_dir = Path(payload["checkpoint_dir"])
    for index, stage in enumerate(STAGES):
        output = checkpoint_dir / f"{stage}.pt"
        if output.exists():
            inspect_checkpoint(output)
            print(f"[classifier-aligned] skip existing checkpoint: {output}")
            continue
        previous = checkpoint_dir / f"{STAGES[index - 1]}.pt" if index else None
        train_stage(
            config.inscl_root,
            stage,
            payload,
            output_checkpoint=output,
            previous_checkpoint=previous,
            device=device,
            train_limit=train_limit,
        )
    return payload


def train_one_stage(config, stage, device="cuda:0", train_limit=None):
    if stage not in STAGES:
        raise ValueError(stage)
    payload = initialize_config(config)
    checkpoint_dir = Path(payload["checkpoint_dir"])
    index = STAGES.index(stage)
    output = checkpoint_dir / f"{stage}.pt"
    previous = checkpoint_dir / f"{STAGES[index - 1]}.pt" if index else None
    if previous is not None and not previous.exists():
        raise FileNotFoundError(f"Previous checkpoint required for {stage}: {previous}")
    return train_stage(
        config.inscl_root,
        stage,
        payload,
        output_checkpoint=output,
        previous_checkpoint=previous,
        device=device,
        train_limit=train_limit,
    )


def evaluate(config, device="cuda:0", limit=None):
    payload = initialize_config(config)
    metrics = evaluate_all(
        config.inscl_root,
        payload,
        payload["checkpoint_dir"],
        payload["output_dir"],
        device=device,
        limit=limit,
    )
    print_report(metrics)
    return metrics

from pathlib import Path

from .checkpoint import inspect_checkpoint
from .config import STAGES, checkpoint_root, run_root, shared_asset_root
from .evaluation import evaluate_all, print_report
from .trainer import train_stage
from .utils import ensure_dir, read_json, write_json


def initialize_config(config):
    manifest_path = shared_asset_root(config.inscl_root) / "data_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Shared data manifest is missing: {manifest_path}")
    manifest = read_json(manifest_path)
    payload = config.to_dict()
    payload.update(
        {
            "stage_total_tool_counts": manifest["stage_total_tool_counts"],
            "output_dir": str(run_root(config.inscl_root)),
            "checkpoint_dir": str(checkpoint_root(config.inscl_root)),
            "method": "Tool-InsCL-UnifiedClassifier",
            "classifier": "one cumulative classifier with every row trainable",
            "backbone": "full frozen LLaMA forward without LoRA",
            "query_pooling": "last_nonpad_token",
            "loss": "global cross entropy",
            "replay": "InsCL Wasserstein allocation plus InsInfo-guided sampling",
            "excluded_mechanisms": [
                "frozen_old_classifier",
                "separate_old_new_classifier_heads",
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
            print(f"[classifier-unified] skip existing checkpoint: {output}")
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

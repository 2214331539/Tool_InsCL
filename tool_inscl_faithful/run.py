import copy
import shutil
from pathlib import Path

from .config import FaithfulConfig, METHODS, STAGES, method_root, run_root, shared_root
from .checkpoint import inspect_checkpoint
from .data import prepare_data
from .evaluation import compute_continual_metrics, evaluate_method
from .instructions import build_instructions
from .report import build_comparison, print_method_report
from .tagging import build_instruction_tags
from .trainer import train_stage
from .utils import ensure_dir, read_json, sha256_file, tee_stdout, utc_timestamp, write_json


def initialize_run(config):
    root = run_root(config.inscl_root)
    ensure_dir(root)
    ensure_dir(shared_root(config.inscl_root))
    for method in METHODS:
        method_dir = method_root(config.inscl_root, method)
        for name in ("checkpoints", "diagnostics", "replay"):
            ensure_dir(method_dir / name)
    manifest_path = shared_root(config.inscl_root) / "data_manifest.json"
    stage_totals = read_json(manifest_path)["stage_total_tool_counts"] if manifest_path.exists() else {}
    common = config.to_dict()
    common.update(
        {
            "stage_total_tool_counts": stage_totals,
            "gradient_checkpointing": True,
            "precision": "bf16",
            "quantization": "none",
            "flash_attention": False,
            "classifier": "single unified fully-trainable global linear classifier",
            "loss": "global cross entropy",
            "tagger": "deterministic instruction-level approximation",
        }
    )
    core = {key: value for key, value in common.items() if key != "method"}
    from .utils import canonical_json_hash
    core_hash = canonical_json_hash(core)
    for method in METHODS:
        payload = dict(common)
        payload.update(
            {
                "method": method,
                "shared_core_config_hash": core_hash,
                "replay_policy": {
                    "no_replay": "none",
                    "random_replay": "uniform old-task allocation plus uniform sample replay",
                    "inscl": "weighted Wasserstein allocation plus instruction-level InsInfo replay",
                }[method],
            }
        )
        write_json(method_root(config.inscl_root, method) / "config.json", payload)
    write_json(shared_root(config.inscl_root) / "common_config.json", common)
    return common


def prepare_metadata(config):
    manifest = prepare_data(
        config.toolhcl_root,
        config.inscl_root,
        exclude_eval_query_overlap=config.exclude_eval_query_overlap,
    )
    initialize_run(config)
    instructions, instruction_manifest = build_instructions(config.inscl_root)
    tags = build_instruction_tags(config.inscl_root)
    return {"data": manifest, "instructions": instruction_manifest, "tag_count": len(tags)}


def load_method_config(inscl_root, method):
    return read_json(method_root(inscl_root, method) / "config.json")


def train_shared_base(inscl_root, device="cuda:0", train_limit=None, eval_limit=None):
    method = "no_replay"
    config = load_method_config(inscl_root, method)
    root = method_root(inscl_root, method)
    with tee_stdout(root / "train.log"):
        source_checkpoint = root / "checkpoints" / "base.pt"
        if source_checkpoint.exists():
            metadata = inspect_checkpoint(source_checkpoint)["metadata"]
            print(f"[faithful] skip existing shared base checkpoint: {source_checkpoint}")
        else:
            metadata = train_stage(
                inscl_root,
                method,
                "base",
                config,
                device=device,
                output_checkpoint=source_checkpoint,
                train_limit=train_limit,
            )
        existing_metrics = read_json(root / "metrics.json") if (root / "metrics.json").exists() else {}
        if "base" in existing_metrics.get("matrix", {}):
            metrics = existing_metrics
            print("[faithful] skip existing shared base evaluation")
        else:
            metrics = evaluate_method(inscl_root, method, config, device=device, limit=eval_limit, stages=["base"])
        print_method_report(metrics)
    source_best = root / "checkpoints" / "base_best.pt"
    for target_method in ("random_replay", "inscl"):
        target_root = method_root(inscl_root, target_method)
        target_checkpoint = target_root / "checkpoints" / "base.pt"
        if target_checkpoint.exists():
            if sha256_file(source_checkpoint) != sha256_file(target_checkpoint):
                raise RuntimeError(f"Shared base checkpoint mismatch for {target_method}")
        else:
            shutil.copy2(source_checkpoint, target_checkpoint)
        if source_best.exists() and not (target_root / "checkpoints" / "base_best.pt").exists():
            shutil.copy2(source_best, target_root / "checkpoints" / "base_best.pt")
        if not (target_root / "metrics.json").exists():
            copied_metrics = copy.deepcopy(metrics)
            copied_metrics["method"] = target_method
            copied_metrics["matrix"] = {"base": copied_metrics["matrix"]["base"]}
            copied_metrics["cumulative_global_eval"] = [
                row for row in copied_metrics["cumulative_global_eval"] if row["checkpoint"] == "base"
            ]
            for row in copied_metrics["cumulative_global_eval"]:
                row["method"] = target_method
            copied_metrics["continual"] = compute_continual_metrics(copied_metrics["matrix"])
            write_json(target_root / "metrics.json", copied_metrics)
        write_json(
            target_root / "diagnostics" / "shared_base_provenance.json",
            {
                "created_at": utc_timestamp(),
                "source": str(source_checkpoint),
                "source_sha256": sha256_file(source_checkpoint),
                "target_sha256": sha256_file(target_checkpoint),
                "reason": "Base has no replay and is mathematically identical across all three methods.",
            },
        )
    return metadata


def train_method_incremental(inscl_root, method, device="cuda:0", train_limit=None, eval_limit=None):
    if method not in METHODS:
        raise ValueError(method)
    config = load_method_config(inscl_root, method)
    root = method_root(inscl_root, method)
    if not (root / "checkpoints" / "base.pt").exists():
        raise FileNotFoundError(f"Shared base checkpoint missing for {method}")
    with tee_stdout(root / "train.log"):
        for idx, stage in enumerate(STAGES[1:], start=1):
            output = root / "checkpoints" / f"{stage}.pt"
            if output.exists():
                print(f"[faithful] skip existing final checkpoint: {output}")
            else:
                previous = root / "checkpoints" / f"{STAGES[idx - 1]}.pt"
                train_stage(
                    inscl_root,
                    method,
                    stage,
                    config,
                    device=device,
                    previous_checkpoint=previous,
                    output_checkpoint=output,
                    train_limit=train_limit,
                )
            current_metrics = read_json(root / "metrics.json") if (root / "metrics.json").exists() else {}
            if stage not in current_metrics.get("matrix", {}):
                metrics = evaluate_method(
                    inscl_root, method, config, device=device, limit=eval_limit, stages=[stage]
                )
                print_method_report(metrics)
        final_metrics = read_json(root / "metrics.json")
        print_method_report(final_metrics)
    return final_metrics

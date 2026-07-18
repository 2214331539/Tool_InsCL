import shutil
from pathlib import Path

from .checkpoint import inspect_checkpoint
from .config import method_root, shared_root
from .trainer import train_stage
from .utils import ensure_dir, tensor_checksum, utc_timestamp, write_json


def run_debug_pipeline(inscl_root, config, device="cuda:0", train_limit=64):
    smoke_root = Path(inscl_root) / "tool_inscl_smoke_faithful"
    workspace = smoke_root / "smoke_pipeline_workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    debug_shared = ensure_dir(shared_root(workspace))
    formal_shared = shared_root(inscl_root)
    (debug_shared / "data").symlink_to(formal_shared / "data", target_is_directory=True)
    shutil.copy2(formal_shared / "data_manifest.json", debug_shared / "data_manifest.json")
    debug_method = method_root(workspace, "inscl")
    ensure_dir(debug_method)
    (debug_method / "replay").symlink_to(
        method_root(inscl_root, "inscl") / "replay", target_is_directory=True
    )

    debug_config = dict(config)
    debug_config["epochs"] = 1
    debug_config["effective_batch_size"] = (
        int(debug_config["micro_batch_size"]) * int(debug_config["gradient_accumulation_steps"])
    )
    checkpoints = ensure_dir(debug_method / "checkpoints")
    base_path = checkpoints / "base.pt"
    task1_path = checkpoints / "task1.pt"
    base_metadata = train_stage(
        workspace,
        "inscl",
        "base",
        debug_config,
        device=device,
        output_checkpoint=base_path,
        train_limit=train_limit,
    )
    base_payload = inspect_checkpoint(base_path)
    base_checksum = base_payload["classifier_weight_checksum"]
    task1_metadata = train_stage(
        workspace,
        "inscl",
        "task1",
        debug_config,
        device=device,
        previous_checkpoint=base_path,
        output_checkpoint=task1_path,
        train_limit=train_limit,
    )
    task1_payload = inspect_checkpoint(task1_path)
    expansion = task1_metadata["expansion"]
    checks = {
        "base_classifier_rows": int(base_payload["num_tools"])
        == int(debug_config["stage_total_tool_counts"]["base"]),
        "task1_classifier_rows": int(task1_payload["num_tools"])
        == int(debug_config["stage_total_tool_counts"]["task1"]),
        "task1_inherited_all_base_rows": int(expansion["old_num_tools"]) == int(base_payload["num_tools"]),
        "inheritance_checksum": expansion["old_rows_checksum_before"] == base_checksum,
        "replay_mixed": int(task1_metadata["replay_sample_count"]) == round(int(train_limit) * 0.25),
        "old_rows_trainable": bool(
            task1_metadata["old_classifier_trainability_check"]["old_rows_changed"]
        ),
        "global_classifier_checksum_valid": tensor_checksum(
            task1_payload["classifier_state_dict"]["weight"]
        )
        == task1_payload["classifier_weight_checksum"],
    }
    if not all(checks.values()):
        raise RuntimeError(f"Faithful debug pipeline failed: {checks}")
    report = {
        "created_at": utc_timestamp(),
        "pass": True,
        "workspace": str(workspace),
        "train_limit_per_current_stage": int(train_limit),
        "checks": checks,
        "base": base_metadata,
        "task1": task1_metadata,
    }
    report_path = smoke_root / "smoke_pipeline" / "smoke_pipeline_report.json"
    write_json(report_path, report)
    print("[faithful][debug-pipeline] PASS", checks)
    return report

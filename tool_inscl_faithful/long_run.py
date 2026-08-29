import argparse
import copy
import os
from pathlib import Path

import torch

from .checkpoint import inspect_checkpoint
from .config import STAGES, stage_training_schedule
from .evaluation import evaluate_method
from .report import print_method_report
from .trainer import train_stage
from .utils import (
    canonical_json_hash,
    ensure_dir,
    read_json,
    sha256_file,
    utc_timestamp,
    write_json,
)


def _safe_symlink(source, target):
    source = Path(source).resolve()
    target = Path(target)
    ensure_dir(target.parent)
    if target.is_symlink():
        if target.resolve() != source:
            raise RuntimeError(f"Existing symlink {target} points to {target.resolve()}, expected {source}")
        return
    if target.exists():
        raise RuntimeError(f"Refusing to replace existing long-run asset: {target}")
    target.symlink_to(source, target_is_directory=source.is_dir())


def build_long_config(
    source_run_root,
    output_run_root,
    base_min_epochs=5,
    base_max_epochs=12,
    incremental_min_epochs=10,
    incremental_max_epochs=20,
    patience=2,
    absolute_delta=0.005,
    relative_delta=0.005,
    early_stopping_mode="absolute_and_relative_change",
):
    source_run_root = Path(source_run_root)
    config = read_json(source_run_root / "inscl" / "config.json")
    config.update(
        {
            "method": "inscl",
            "epochs": int(incremental_max_epochs),
            "base_min_epochs": int(base_min_epochs),
            "base_max_epochs": int(base_max_epochs),
            "incremental_min_epochs": int(incremental_min_epochs),
            "incremental_max_epochs": int(incremental_max_epochs),
            "early_stopping_patience": int(patience),
            "early_stopping_abs_delta": float(absolute_delta),
            "early_stopping_relative_delta": float(relative_delta),
            "early_stopping_mode": str(early_stopping_mode),
            "run_variant": "faithful_inscl_loss_convergence_extension",
            "source_two_epoch_run": str(source_run_root.resolve()),
            "output_run_root": str(Path(output_run_root).resolve()),
        }
    )
    core = {key: value for key, value in config.items() if key != "shared_core_config_hash"}
    config["shared_core_config_hash"] = canonical_json_hash(core)
    for stage in STAGES:
        stage_training_schedule(config, stage)
    return config


def prepare_long_run_assets(source_run_root, output_run_root, config):
    source = Path(source_run_root).resolve()
    output = Path(output_run_root)
    ensure_dir(output)
    ensure_dir(output / "shared")
    ensure_dir(output / "inscl" / "checkpoints" / "resume")
    ensure_dir(output / "inscl" / "diagnostics")

    for name in ("data", "data_manifest.json", "initial_state.pt", "training_benchmark.json"):
        source_path = source / "shared" / name
        if source_path.exists():
            _safe_symlink(source_path, output / "shared" / name)
    for name in ("instructions", "tags", "embeddings", "replay"):
        _safe_symlink(source / "inscl" / name, output / "inscl" / name)

    write_json(output / "inscl" / "config.json", config)
    write_json(output / "shared" / "common_config.json", config)
    write_json(
        output / "continuation_provenance.json",
        {
            "created_at": utc_timestamp(),
            "source_run_root": str(source),
            "output_run_root": str(output.resolve()),
            "policy": {
                stage: stage_training_schedule(config, stage) for stage in STAGES
            },
            "base_continuation_rule": (
                "Resume the shared two-epoch base with optimizer state, then train task1-task3 "
                "fresh in sequence from the newly converged predecessor checkpoint."
            ),
            "source_assets_are_symlinked_read_only_by_training": True,
        },
    )


def migrate_base_resume(source_checkpoint, target_checkpoint, config):
    source_checkpoint = Path(source_checkpoint).resolve()
    target_checkpoint = Path(target_checkpoint)
    expected_hash = canonical_json_hash(config)
    if target_checkpoint.exists():
        return retarget_resume_checkpoint(target_checkpoint, config, "base")

    payload = copy.deepcopy(inspect_checkpoint(source_checkpoint))
    metadata = dict(payload["metadata"])
    if metadata.get("stage") != "base":
        raise RuntimeError(f"Base continuation source is stage={metadata.get('stage')!r}")
    if "optimizer_state_dict" not in payload:
        raise RuntimeError("Base continuation source has no optimizer state")
    completed_epochs = int(metadata.get("completed_epochs", 0))
    if completed_epochs <= 0 or completed_epochs >= stage_training_schedule(config, "base")["max_epochs"]:
        raise RuntimeError(f"Invalid source completed_epochs={completed_epochs}")

    original_metadata = {
        "method": metadata.get("method"),
        "training_config_hash": metadata.get("training_config_hash"),
        "completed_epochs": completed_epochs,
    }
    metadata.update(
        {
            "method": "inscl",
            "stage": "base",
            "completed_epochs": completed_epochs,
            "training_config_hash": expected_hash,
            "train_limit": None,
            "stage_schedule": stage_training_schedule(config, "base"),
            "convergence_counter": 0,
            "schedule_extension": {
                "created_at": utc_timestamp(),
                "source_checkpoint": str(source_checkpoint),
                "source_sha256": sha256_file(source_checkpoint),
                "original_metadata": original_metadata,
                "reason": "Continue the mathematically shared base beyond two epochs without recomputing epochs 1-2.",
            },
        }
    )
    payload["metadata"] = metadata
    payload["created_at"] = utc_timestamp()
    ensure_dir(target_checkpoint.parent)
    temporary = target_checkpoint.with_suffix(target_checkpoint.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, target_checkpoint)
    migrated = inspect_checkpoint(target_checkpoint)
    if migrated["classifier_weight_checksum"] != payload["classifier_weight_checksum"]:
        raise RuntimeError("Migrated base checkpoint changed classifier weights")
    return migrated


def retarget_resume_checkpoint(checkpoint, config, stage):
    checkpoint = Path(checkpoint)
    payload = inspect_checkpoint(checkpoint)
    metadata = dict(payload["metadata"])
    if metadata.get("stage") != stage:
        raise RuntimeError(f"Resume {checkpoint} is stage={metadata.get('stage')!r}, expected={stage!r}")
    if "optimizer_state_dict" not in payload:
        raise RuntimeError(f"Resume checkpoint has no optimizer state: {checkpoint}")
    expected_hash = canonical_json_hash(config)
    if metadata.get("training_config_hash") == expected_hash:
        return payload
    original_hash = metadata.get("training_config_hash")
    metadata.update(
        {
            "method": "inscl",
            "training_config_hash": expected_hash,
            "stage_schedule": stage_training_schedule(config, stage),
            "convergence_counter": 0,
        }
    )
    metadata.setdefault("schedule_retargets", []).append(
        {
            "created_at": utc_timestamp(),
            "old_training_config_hash": original_hash,
            "new_training_config_hash": expected_hash,
            "reason": "User shortened base to 10 epochs and incremental stages to at most 10 epochs.",
        }
    )
    payload["metadata"] = metadata
    temporary = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, checkpoint)
    return inspect_checkpoint(checkpoint)


def run_long_training(inscl_root, source_run_root, output_run_root, config, device, skip_eval=False):
    os.environ["TOOL_INSCL_FAITHFUL_RUN_ROOT"] = str(Path(output_run_root))
    root = Path(output_run_root)
    checkpoint_root = root / "inscl" / "checkpoints"
    status_path = root / "long_run_status.json"
    stages_completed = []

    for stage_index, stage in enumerate(STAGES):
        output_checkpoint = checkpoint_root / f"{stage}.pt"
        schedule = stage_training_schedule(config, stage)
        if output_checkpoint.exists():
            payload = inspect_checkpoint(output_checkpoint)
            completed = int(payload["metadata"].get("completed_epochs", 0))
            if completed < schedule["min_epochs"]:
                raise RuntimeError(
                    f"Existing {stage} final checkpoint has {completed} epochs below minimum {schedule['min_epochs']}"
                )
            print(f"[faithful][long-run] skip completed {stage}: epochs={completed}")
        else:
            previous = checkpoint_root / f"{STAGES[stage_index - 1]}.pt" if stage_index else None
            train_stage(
                inscl_root,
                "inscl",
                stage,
                config,
                device=device,
                previous_checkpoint=previous,
                output_checkpoint=output_checkpoint,
            )
        payload = inspect_checkpoint(output_checkpoint)
        stages_completed.append(stage)
        write_json(
            status_path,
            {
                "updated_at": utc_timestamp(),
                "state": "training" if stage != STAGES[-1] else "training_complete",
                "stages_completed": stages_completed,
                "current_stage": stage,
                "completed_epochs": int(payload["metadata"].get("completed_epochs", 0)),
                "stopped_early": bool(payload["metadata"].get("stopped_early", False)),
                "stopping_reason": payload["metadata"].get("stopping_reason"),
            },
        )

    if not skip_eval:
        print("[faithful][long-run] all training stages complete; starting full global evaluation")
        metrics = evaluate_method(inscl_root, "inscl", config, device=device)
        print_method_report(metrics)
        write_json(
            status_path,
            {
                "updated_at": utc_timestamp(),
                "state": "complete",
                "stages_completed": list(STAGES),
                "evaluation_complete": True,
                "metrics_path": str((root / "inscl" / "metrics.json").resolve()),
            },
        )


def parser():
    result = argparse.ArgumentParser(description="Continue faithful InsCL with loss-convergence early stopping")
    result.add_argument("--inscl_root", required=True)
    result.add_argument("--source_run_root", required=True)
    result.add_argument("--output_run_root", required=True)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--base_min_epochs", type=int, default=5)
    result.add_argument("--base_max_epochs", type=int, default=12)
    result.add_argument("--incremental_min_epochs", type=int, default=10)
    result.add_argument("--incremental_max_epochs", type=int, default=20)
    result.add_argument("--early_stopping_patience", type=int, default=2)
    result.add_argument("--early_stopping_abs_delta", type=float, default=0.005)
    result.add_argument("--early_stopping_relative_delta", type=float, default=0.005)
    result.add_argument(
        "--early_stopping_mode",
        choices=["absolute_and_relative_change", "relative_loss_decrease"],
        default="absolute_and_relative_change",
    )
    result.add_argument("--source_base_resume", default=None)
    result.add_argument("--prepare_only", action="store_true")
    result.add_argument("--skip_eval", action="store_true")
    return result


def main():
    args = parser().parse_args()
    output_root = Path(args.output_run_root)
    os.environ["TOOL_INSCL_FAITHFUL_RUN_ROOT"] = str(output_root)
    config = build_long_config(
        args.source_run_root,
        output_root,
        base_min_epochs=args.base_min_epochs,
        base_max_epochs=args.base_max_epochs,
        incremental_min_epochs=args.incremental_min_epochs,
        incremental_max_epochs=args.incremental_max_epochs,
        patience=args.early_stopping_patience,
        absolute_delta=args.early_stopping_abs_delta,
        relative_delta=args.early_stopping_relative_delta,
        early_stopping_mode=args.early_stopping_mode,
    )
    prepare_long_run_assets(args.source_run_root, output_root, config)
    source_base = Path(args.source_base_resume) if args.source_base_resume else (
        Path(args.source_run_root) / "no_replay" / "checkpoints" / "resume" / "base_epoch_2.pt"
    )
    target_base = output_root / "inscl" / "checkpoints" / "resume" / "base_epoch_2.pt"
    migrate_base_resume(source_base, target_base, config)
    base_resumes = []
    for path in target_base.parent.glob("base_epoch_*.pt"):
        try:
            epoch = int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        base_resumes.append((epoch, path))
    if base_resumes:
        _, latest_base_resume = max(base_resumes, key=lambda item: item[0])
        retarget_resume_checkpoint(latest_base_resume, config, "base")
    print(f"[faithful][long-run] prepared output={output_root.resolve()} base_resume={target_base}")
    if not args.prepare_only:
        run_long_training(
            args.inscl_root,
            args.source_run_root,
            output_root,
            config,
            args.device,
            skip_eval=args.skip_eval,
        )


if __name__ == "__main__":
    main()

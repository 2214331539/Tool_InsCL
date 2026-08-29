import os
from dataclasses import asdict, dataclass
from pathlib import Path


def configured_stages():
    raw = os.environ.get("TOOL_INSCL_FAITHFUL_STAGES", "")
    stages = tuple(value.strip() for value in raw.split(",") if value.strip())
    return stages or ("base", "task1", "task2", "task3")


STAGES = configured_stages()
METHODS = ("no_replay", "random_replay", "inscl")
STAGE_DATA_DIR = {"base": "train", "task1": "task1", "task2": "task2", "task3": "task3"}


@dataclass(frozen=True)
class FaithfulConfig:
    toolhcl_root: str = "/home/PTF/ScienceSpace/ToolHCL/ToolHCHL"
    inscl_root: str = "/home/PTF/ScienceSpace/ToolHCL/InsCL"
    model_path: str = "/data/ptf/models_hf/Meta-Llama-3-8B"
    seed: int = 42
    replay_ratio: float = 0.25
    epochs: int = 2
    max_length: int = 160
    micro_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    eval_batch_size: int = 16
    learning_rate: float = 1e-4
    classifier_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    embedding_max_length: int = 256
    embedding_batch_size: int = 8
    sinkhorn_reg: float = 0.05
    sinkhorn_max_iter: int = 300
    sinkhorn_tol: float = 1e-7
    exclude_eval_query_overlap: bool = True
    base_min_epochs: int = 2
    base_max_epochs: int = 2
    incremental_min_epochs: int = 2
    incremental_max_epochs: int = 2
    early_stopping_patience: int = 0
    early_stopping_abs_delta: float = 0.0
    early_stopping_relative_delta: float = 0.0
    early_stopping_mode: str = "absolute_and_relative_change"

    @property
    def effective_batch_size(self):
        return self.micro_batch_size * self.gradient_accumulation_steps

    def to_dict(self):
        data = asdict(self)
        data["effective_batch_size"] = self.effective_batch_size
        data["lora_target_modules"] = list(self.lora_target_modules)
        return data


def source_paths(toolhcl_root, stage):
    dataset_override = os.environ.get("TOOL_INSCL_DATASET_ROOT")
    root = Path(dataset_override) if dataset_override else Path(toolhcl_root) / "data"
    task_dir = root / (stage if dataset_override else STAGE_DATA_DIR[stage]) / "raw"
    tools = (
        task_dir / "train_tools_with_id.json"
        if stage == "base"
        else task_dir / f"toolret_{stage}_tools_with_id.json"
    )
    if stage != "base" and not tools.exists():
        tools = task_dir / f"{stage}_tools_with_id.json"
    return {
        "train": task_dir / "retrieval_train.json",
        "eval": task_dir / "retrieval_eval.json",
        "tools": tools,
    }


def run_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_FAITHFUL_RUN_ROOT")
    return Path(override) if override else Path(inscl_root) / "tool_inscl_runs_faithful"


def shared_root(inscl_root):
    return run_root(inscl_root) / "shared"


def method_root(inscl_root, method):
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    return run_root(inscl_root) / method


def stage_training_schedule(config, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    legacy_epochs = int(config.get("epochs", 2))
    prefix = "base" if stage == "base" else "incremental"
    min_epochs = int(config.get(f"{prefix}_min_epochs", legacy_epochs))
    max_epochs = int(config.get(f"{prefix}_max_epochs", legacy_epochs))
    patience = int(config.get("early_stopping_patience", 0))
    abs_delta = float(config.get("early_stopping_abs_delta", 0.0))
    relative_delta = float(config.get("early_stopping_relative_delta", 0.0))
    mode = str(config.get("early_stopping_mode", "absolute_and_relative_change"))
    if min_epochs < 1:
        raise ValueError(f"{stage} min_epochs must be positive")
    if max_epochs < min_epochs:
        raise ValueError(f"{stage} max_epochs={max_epochs} is below min_epochs={min_epochs}")
    if patience < 0 or abs_delta < 0 or relative_delta < 0:
        raise ValueError("Early-stopping patience and deltas must be non-negative")
    if mode not in {"absolute_and_relative_change", "relative_loss_decrease"}:
        raise ValueError(f"Unknown early_stopping_mode={mode!r}")
    return {
        "min_epochs": min_epochs,
        "max_epochs": max_epochs,
        "patience": patience,
        "absolute_delta": abs_delta,
        "relative_delta": relative_delta,
        "mode": mode,
        "criterion": (
            "epoch-to-epoch global CE relative decrease below relative_delta"
            if mode == "relative_loss_decrease"
            else "consecutive epoch-to-epoch global CE changes below both absolute and relative deltas"
        ),
    }

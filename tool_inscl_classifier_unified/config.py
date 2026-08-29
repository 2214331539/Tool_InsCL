import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


DEFAULT_STAGES = ("base", "task1", "task2", "task3")


def configured_stages():
    raw = os.environ.get("TOOL_INSCL_STAGES", "")
    stages = tuple(value.strip() for value in raw.split(",") if value.strip())
    return stages or DEFAULT_STAGES


STAGES = configured_stages()


@dataclass(frozen=True)
class UnifiedClassifierConfig:
    toolhcl_root: str = "/home/PTF/ScienceSpace/ToolHCL/ToolHCHL"
    inscl_root: str = "/home/PTF/ScienceSpace/ToolHCL/InsCL"
    model_path: str = "/data/ptf/models_hf/Meta-Llama-3-8B"
    seed: int = 42
    replay_ratio: float = 0.25
    max_length: int = 160
    micro_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    eval_batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 0.5
    base_epochs: int = 1
    incremental_epochs: int = 1
    min_epochs: int = 1
    early_stopping_relative_improvement: Optional[float] = None
    early_stopping_patience: int = 1
    exclude_eval_query_overlap: bool = True

    @property
    def effective_batch_size(self):
        return self.micro_batch_size * self.gradient_accumulation_steps

    def to_dict(self):
        payload = asdict(self)
        payload["effective_batch_size"] = self.effective_batch_size
        return payload


def run_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_CLASSIFIER_UNIFIED_RUN_ROOT")
    return Path(override) if override else Path(inscl_root) / "tool_inscl_runs_classifier_unified"


def checkpoint_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_CLASSIFIER_UNIFIED_CHECKPOINT_ROOT")
    if override:
        return Path(override)
    return Path(inscl_root) / "checkpoints" / "tool_inscl_classifier_unified"


def asset_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_ASSET_ROOT")
    return Path(override) if override else Path(inscl_root) / "tool_inscl_assets_classifier_unified"


def shared_asset_root(inscl_root):
    return asset_root(inscl_root)


def source_paths(toolhcl_root, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    dataset_override = os.environ.get("TOOL_INSCL_DATASET_ROOT")
    if dataset_override:
        root = Path(dataset_override)
        task_dir = root / stage / "raw"
        if stage == "base":
            tools = task_dir / "train_tools_with_id.json"
        else:
            preferred = task_dir / f"toolret_{stage}_tools_with_id.json"
            fallback = task_dir / f"{stage}_tools_with_id.json"
            tools = preferred if preferred.exists() else fallback
    else:
        root = Path(toolhcl_root) / "data"
        data_dir = "train" if stage == "base" else stage
        task_dir = root / data_dir / "raw"
        tools = (
            root / "train" / "raw" / "train_tools_with_id.json"
            if stage == "base"
            else task_dir / f"{stage}_tools_with_id.json"
        )
    paths = {
        "train": task_dir / "retrieval_train.json",
        "eval": task_dir / "retrieval_eval.json",
        "tools": tools,
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing source files for {stage}: {missing}")
    return paths


def inscl_replay_root(inscl_root):
    return asset_root(inscl_root) / "replay"

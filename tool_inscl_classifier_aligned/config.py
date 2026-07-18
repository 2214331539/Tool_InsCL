import os
from dataclasses import asdict, dataclass
from pathlib import Path


STAGES = ("base", "task1", "task2", "task3")


@dataclass(frozen=True)
class ClassifierAlignedConfig:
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
    base_epochs: int = 10
    incremental_epochs: int = 10
    minimum_epochs: int = 2
    early_stopping_relative_delta: float = 0.05
    early_stopping_patience: int = 1

    @property
    def effective_batch_size(self):
        return self.micro_batch_size * self.gradient_accumulation_steps

    def to_dict(self):
        payload = asdict(self)
        payload["effective_batch_size"] = self.effective_batch_size
        return payload


def run_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_CLASSIFIER_ALIGNED_RUN_ROOT")
    return Path(override) if override else Path(inscl_root) / "tool_inscl_runs_classifier_aligned"


def checkpoint_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_CLASSIFIER_ALIGNED_CHECKPOINT_ROOT")
    return Path(override) if override else Path(inscl_root) / "checkpoints" / "tool_inscl_classifier_aligned"


def shared_asset_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_SHARED_ASSET_ROOT")
    if override:
        return Path(override)
    from tool_inscl_faithful.config import shared_root

    return shared_root(inscl_root)


def inscl_replay_root(inscl_root):
    override = os.environ.get("TOOL_INSCL_REPLAY_ASSET_ROOT")
    if override:
        return Path(override)
    from tool_inscl_faithful.config import method_root

    return method_root(inscl_root, "inscl") / "replay"

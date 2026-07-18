import tempfile
from pathlib import Path

import torch

from .checkpoint import FORMAT_VERSION
from .config import stage_training_schedule
from .long_run import migrate_base_resume
from .trainer import _loss_convergence_update
from .utils import canonical_json_hash, tensor_checksum


def run_test():
    config = {
        "epochs": 20,
        "base_min_epochs": 5,
        "base_max_epochs": 12,
        "incremental_min_epochs": 10,
        "incremental_max_epochs": 20,
        "early_stopping_patience": 2,
        "early_stopping_abs_delta": 0.005,
        "early_stopping_relative_delta": 0.005,
        "early_stopping_mode": "absolute_and_relative_change",
    }
    assert stage_training_schedule(config, "base")["min_epochs"] == 5
    assert stage_training_schedule(config, "task1")["min_epochs"] == 10
    schedule = stage_training_schedule(config, "task1")
    first = _loss_convergence_update(1.0, 0.996, 0, schedule)
    second = _loss_convergence_update(0.996, 0.9921, first["consecutive_plateau_epochs"], schedule)
    reset = _loss_convergence_update(0.9921, 0.97, second["consecutive_plateau_epochs"], schedule)
    assert first["is_plateau_epoch"] and first["consecutive_plateau_epochs"] == 1
    assert second["is_plateau_epoch"] and second["consecutive_plateau_epochs"] == 2
    assert not reset["is_plateau_epoch"] and reset["consecutive_plateau_epochs"] == 0

    fast_schedule = dict(schedule)
    fast_schedule.update({"mode": "relative_loss_decrease", "relative_delta": 0.05})
    fast_stop = _loss_convergence_update(1.0, 0.96, 0, fast_schedule)
    fast_continue = _loss_convergence_update(1.0, 0.94, 0, fast_schedule)
    assert fast_stop["is_plateau_epoch"]
    assert not fast_continue["is_plateau_epoch"]

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        bias = torch.zeros(3)
        source = root / "source.pt"
        target = root / "target.pt"
        torch.save(
            {
                "format_version": FORMAT_VERSION,
                "created_at": "synthetic",
                "model_kind": "neutral_llama_lora_global_classifier",
                "model_path": "/synthetic/model",
                "num_tools": 3,
                "tool_id_order": [0, 1, 2],
                "adapter_state_dict": {"layer.lora_A": torch.ones(1, 1)},
                "classifier_state_dict": {"weight": weight, "bias": bias},
                "classifier_weight_checksum": tensor_checksum(weight),
                "metadata": {
                    "stage": "base",
                    "method": "no_replay",
                    "completed_epochs": 2,
                    "expansion": {"old_num_tools": 0, "new_num_tools": 3, "total_num_tools": 3},
                    "epoch_records": [
                        {"epoch": 1, "average_global_ce": 2.0},
                        {"epoch": 2, "average_global_ce": 1.0},
                    ],
                    "training_config_hash": "old",
                    "train_limit": None,
                },
                "optimizer_state_dict": {"state": {}, "param_groups": []},
            },
            source,
        )
        migrated = migrate_base_resume(source, target, config)
        assert migrated["metadata"]["method"] == "inscl"
        assert migrated["metadata"]["completed_epochs"] == 2
        assert migrated["metadata"]["training_config_hash"] == canonical_json_hash(config)
        assert migrated["classifier_weight_checksum"] == tensor_checksum(weight)

    print("test_long_training: PASS")


if __name__ == "__main__":
    run_test()

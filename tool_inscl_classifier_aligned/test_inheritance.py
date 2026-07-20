import tempfile
from pathlib import Path

import torch

from tool_inscl_faithful.utils import tensor_checksum

from .checkpoint import FORMAT_VERSION, MODEL_KIND, inspect_checkpoint
from .model import concat_classifier_tensors


def main():
    old_weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    old_bias = torch.tensor([10.0, 11.0, 12.0])
    new_weight = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 100.0
    new_bias = torch.tensor([20.0, 21.0])
    state = {
        "weight_old": old_weight,
        "bias_old": old_bias,
        "weight_new": new_weight,
        "bias_new": new_bias,
    }
    merged_weight, merged_bias = concat_classifier_tensors(state)
    assert merged_weight.shape == (5, 4)
    assert merged_bias.shape == (5,)
    assert torch.equal(merged_weight[:3], old_weight)
    assert torch.equal(merged_weight[3:], new_weight)
    assert torch.equal(merged_bias[:3], old_bias)
    assert torch.equal(merged_bias[3:], new_bias)

    payload = {
        "format_version": FORMAT_VERSION,
        "model_kind": MODEL_KIND,
        "model_path": "/synthetic/llama",
        "old_num_tools": 3,
        "new_num_tools": 2,
        "total_num_tools": 5,
        "tool_id_order": list(range(5)),
        "classifier_state_dict": state,
        "classifier_weight_checksum": tensor_checksum(merged_weight),
        "classifier_bias_checksum": tensor_checksum(merged_bias),
        "metadata": {"synthetic": True},
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.pt"
        torch.save(payload, path)
        inspected = inspect_checkpoint(path)
    assert inspected["total_num_tools"] == 5
    print("PASS: old(3) + new(2) -> next-stage cumulative old(5), row order preserved")


if __name__ == "__main__":
    main()

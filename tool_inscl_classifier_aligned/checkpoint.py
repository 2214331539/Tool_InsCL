import os
from pathlib import Path

import torch

from tool_inscl_faithful.utils import ensure_dir, tensor_checksum, utc_timestamp

from .model import ToolHCLClassifierAlignedModel, concat_classifier_tensors


FORMAT_VERSION = 2
MODEL_KIND = "frozen_llama_toolhcl_split_classifier_last_nonpad_no_prompt"


def _cpu_state(state):
    return {key: value.detach().cpu() for key, value in state.items()}


def save_checkpoint(path, model, metadata, optimizer=None):
    path = Path(path)
    ensure_dir(path.parent)
    classifier_state = _cpu_state(model.classifier_state())
    flat_weight, flat_bias = concat_classifier_tensors(classifier_state)
    payload = {
        "format_version": FORMAT_VERSION,
        "created_at": utc_timestamp(),
        "model_kind": MODEL_KIND,
        "model_path": model.model_path,
        "old_num_tools": int(model.old_num_tools),
        "new_num_tools": int(model.new_num_tools),
        "total_num_tools": int(model.total_num_tools),
        "tool_id_order": list(range(model.total_num_tools)),
        "classifier_state_dict": classifier_state,
        "classifier_weight_checksum": tensor_checksum(flat_weight),
        "classifier_bias_checksum": tensor_checksum(flat_bias),
        "metadata": metadata,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return payload


def inspect_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "format_version",
        "model_kind",
        "model_path",
        "old_num_tools",
        "new_num_tools",
        "total_num_tools",
        "tool_id_order",
        "classifier_state_dict",
        "classifier_weight_checksum",
        "classifier_bias_checksum",
        "metadata",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise RuntimeError(f"Classifier-aligned checkpoint missing keys: {missing}")
    if payload["model_kind"] != MODEL_KIND:
        raise RuntimeError(f"Unexpected model_kind={payload['model_kind']!r}")
    if int(payload["format_version"]) != FORMAT_VERSION:
        raise RuntimeError(
            f"Unsupported checkpoint format_version={payload['format_version']!r}; "
            f"expected={FORMAT_VERSION}"
        )
    old = int(payload["old_num_tools"])
    new = int(payload["new_num_tools"])
    total = int(payload["total_num_tools"])
    if old + new != total:
        raise RuntimeError(f"Checkpoint tool counts disagree: old={old}, new={new}, total={total}")
    if payload["tool_id_order"] != list(range(total)):
        raise RuntimeError("Checkpoint tool_id_order is not contiguous global row order")
    weight, bias = concat_classifier_tensors(payload["classifier_state_dict"])
    if weight.shape[0] != total or bias.shape[0] != total:
        raise RuntimeError("Classifier rows do not match checkpoint total_num_tools")
    if tensor_checksum(weight) != payload["classifier_weight_checksum"]:
        raise RuntimeError("Classifier weight checksum mismatch")
    if tensor_checksum(bias) != payload["classifier_bias_checksum"]:
        raise RuntimeError("Classifier bias checksum mismatch")
    return payload


def load_checkpoint_model(path, config, device):
    payload = inspect_checkpoint(path)
    model = ToolHCLClassifierAlignedModel(
        payload["model_path"],
        total_num_tools=payload["total_num_tools"],
        old_num_tools=payload["old_num_tools"],
        seed=config["seed"],
        device=device,
    )
    state = payload["classifier_state_dict"]
    with torch.no_grad():
        if model.classifier_old is not None:
            model.classifier_old.weight.copy_(state["weight_old"].to(model.classifier_old.weight))
            model.classifier_old.bias.copy_(state["bias_old"].to(model.classifier_old.bias))
        model.classifier_new.weight.copy_(state["weight_new"].to(model.classifier_new.weight))
        model.classifier_new.bias.copy_(state["bias_new"].to(model.classifier_new.bias))
    flat, _ = concat_classifier_tensors(model.classifier_state())
    if tensor_checksum(flat) != payload["classifier_weight_checksum"]:
        raise RuntimeError("Loaded classifier differs from checkpoint")
    model.assert_model_contract()
    return model, payload


def build_next_stage_model(previous_path, config, current_total_num_tools, device, seed):
    previous = inspect_checkpoint(previous_path)
    previous_total = int(previous["total_num_tools"])
    current_total = int(current_total_num_tools)
    if current_total <= previous_total:
        raise RuntimeError(
            f"Next-stage total tools must increase: previous={previous_total}, current={current_total}"
        )
    model = ToolHCLClassifierAlignedModel(
        previous["model_path"],
        total_num_tools=current_total,
        old_num_tools=previous_total,
        seed=seed,
        device=device,
    )
    model.load_previous_as_old(previous["classifier_state_dict"], previous_total)
    inherited, _ = concat_classifier_tensors(previous["classifier_state_dict"])
    if tensor_checksum(model.classifier_old.weight) != tensor_checksum(
        inherited.to(model.classifier_old.weight)
    ):
        raise RuntimeError("Cumulative old classifier copy checksum mismatch")
    return model, previous

import os
from pathlib import Path

import torch

from .utils import ensure_dir, tensor_checksum, utc_timestamp

from .model import ToolInsCLUnifiedClassifierModel


FORMAT_VERSION = 1
MODEL_KIND = "frozen_llama_unified_all_trainable_classifier_last_nonpad"


def _cpu_state(state):
    return {key: value.detach().cpu() for key, value in state.items()}


def save_checkpoint(path, model, metadata):
    path = Path(path)
    ensure_dir(path.parent)
    classifier_state = _cpu_state(model.classifier.state_dict())
    payload = {
        "format_version": FORMAT_VERSION,
        "created_at": utc_timestamp(),
        "model_kind": MODEL_KIND,
        "model_path": model.model_path,
        "num_tools": int(model.num_tools),
        "tool_id_order": list(range(model.num_tools)),
        "classifier_state_dict": classifier_state,
        "classifier_weight_checksum": tensor_checksum(classifier_state["weight"]),
        "classifier_bias_checksum": tensor_checksum(classifier_state["bias"]),
        "metadata": metadata,
    }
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
        "num_tools",
        "tool_id_order",
        "classifier_state_dict",
        "classifier_weight_checksum",
        "classifier_bias_checksum",
        "metadata",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise RuntimeError(f"Unified checkpoint missing keys: {missing}")
    if int(payload["format_version"]) != FORMAT_VERSION:
        raise RuntimeError(f"Unsupported unified checkpoint version: {payload['format_version']}")
    if payload["model_kind"] != MODEL_KIND:
        raise RuntimeError(f"Unexpected unified model_kind={payload['model_kind']!r}")
    num_tools = int(payload["num_tools"])
    if payload["tool_id_order"] != list(range(num_tools)):
        raise RuntimeError("Unified checkpoint tool order is not contiguous global ID order")
    state = payload["classifier_state_dict"]
    if set(state) != {"weight", "bias"}:
        raise RuntimeError(f"Unified checkpoint contains split/unknown classifier keys: {sorted(state)}")
    if state["weight"].shape[0] != num_tools or state["bias"].shape != (num_tools,):
        raise RuntimeError("Unified classifier rows disagree with num_tools")
    if tensor_checksum(state["weight"]) != payload["classifier_weight_checksum"]:
        raise RuntimeError("Unified classifier weight checksum mismatch")
    if tensor_checksum(state["bias"]) != payload["classifier_bias_checksum"]:
        raise RuntimeError("Unified classifier bias checksum mismatch")
    summary = payload["metadata"].get("parameter_summary", {})
    if summary.get("uses_split_classifier") is not False:
        raise RuntimeError("Checkpoint does not assert a non-split classifier")
    if summary.get("unified_classifier_all_rows_trainable") is not True:
        raise RuntimeError("Checkpoint does not assert all classifier rows trainable")
    return payload


def load_checkpoint_model(path, config, device):
    payload = inspect_checkpoint(path)
    model = ToolInsCLUnifiedClassifierModel(
        payload["model_path"], payload["num_tools"], seed=config["seed"], device=device
    )
    result = model.classifier.load_state_dict(payload["classifier_state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"Unified classifier load mismatch: missing={result.missing_keys}, "
            f"unexpected={result.unexpected_keys}"
        )
    if tensor_checksum(model.classifier.weight) != payload["classifier_weight_checksum"]:
        raise RuntimeError("Loaded unified classifier differs from checkpoint")
    model.assert_model_contract()
    return model, payload


def build_next_stage_model(previous_path, config, current_total_num_tools, device, seed):
    model, previous = load_checkpoint_model(previous_path, config, device)
    previous_total = int(previous["num_tools"])
    if int(current_total_num_tools) <= previous_total:
        raise RuntimeError(
            f"Next-stage total tools must increase: previous={previous_total}, "
            f"current={current_total_num_tools}"
        )
    expansion = model.expand_classifier(current_total_num_tools, seed)
    if expansion["old_num_tools"] != previous_total:
        raise RuntimeError("Unified inheritance did not retain every previous row")
    return model, previous, expansion

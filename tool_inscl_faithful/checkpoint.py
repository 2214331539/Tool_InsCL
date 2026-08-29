import os
from pathlib import Path

import torch

from .model import NeutralLlamaToolClassifier, load_lora_state_dict, lora_state_dict
from .utils import ensure_dir, tensor_checksum, utc_timestamp


FORMAT_VERSION = 1


def _cpu_state(state):
    return {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value for key, value in state.items()}


def save_checkpoint(path, model, metadata, optimizer=None):
    path = Path(path)
    ensure_dir(path.parent)
    classifier_state = _cpu_state(model.classifier.state_dict())
    payload = {
        "format_version": FORMAT_VERSION,
        "created_at": utc_timestamp(),
        "model_kind": "neutral_llama_lora_global_classifier",
        "model_path": model.model_path,
        "num_tools": int(model.num_tools),
        "tool_id_order": list(range(model.num_tools)),
        "adapter_state_dict": _cpu_state(lora_state_dict(model.encoder)),
        "classifier_state_dict": classifier_state,
        "classifier_weight_checksum": tensor_checksum(classifier_state["weight"]),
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
        "format_version", "model_kind", "model_path", "num_tools", "tool_id_order",
        "adapter_state_dict", "classifier_state_dict", "classifier_weight_checksum", "metadata",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise RuntimeError(f"Faithful checkpoint is missing keys: {missing}")
    num_tools = int(payload["num_tools"])
    classifier = payload["classifier_state_dict"]
    if classifier["weight"].shape[0] != num_tools or classifier["bias"].shape[0] != num_tools:
        raise RuntimeError("Checkpoint classifier rows do not match num_tools")
    if payload["tool_id_order"] != list(range(num_tools)):
        raise RuntimeError("Checkpoint tool_id_order is not the global contiguous row order")
    if tensor_checksum(classifier["weight"]) != payload["classifier_weight_checksum"]:
        raise RuntimeError("Checkpoint classifier checksum mismatch")
    return payload


def load_checkpoint_model(path, model_config, device):
    payload = inspect_checkpoint(path)
    model = NeutralLlamaToolClassifier(
        model_path=payload["model_path"],
        num_tools=payload["num_tools"],
        seed=model_config["seed"],
        lora_rank=model_config["lora_rank"],
        lora_alpha=model_config["lora_alpha"],
        lora_dropout=model_config["lora_dropout"],
        lora_target_modules=tuple(model_config["lora_target_modules"]),
        gradient_checkpointing=model_config.get("gradient_checkpointing", True),
        device=device,
    )
    load_lora_state_dict(model.encoder, payload["adapter_state_dict"])
    classifier_result = model.classifier.load_state_dict(payload["classifier_state_dict"], strict=True)
    if classifier_result.missing_keys or classifier_result.unexpected_keys:
        raise RuntimeError(
            f"Classifier load mismatch: missing={classifier_result.missing_keys}, "
            f"unexpected={classifier_result.unexpected_keys}"
        )
    if tensor_checksum(model.classifier.weight) != payload["classifier_weight_checksum"]:
        raise RuntimeError("Loaded classifier differs from checkpoint")
    return model, payload

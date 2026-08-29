import gc
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .audit import source_independence
from .checkpoint import load_checkpoint_model, save_checkpoint
from .config import METHODS, STAGES, method_root, run_root
from .evaluation import evaluate_rows
from .model import NeutralLlamaToolClassifier, format_queries, load_tokenizer, lora_state_dict
from .replay import _instruction_quota, exact_integer_allocation
from .trainer import _validate_resume_payload
from .utils import (
    canonical_json_hash,
    ensure_dir,
    iter_jsonl,
    read_json,
    set_seed,
    tensor_checksum,
    utc_timestamp,
    write_json,
)


def run_smoke(inscl_root, config, device="cuda:0"):
    # Keep concurrent seed runs isolated; the smoke checkpoint is mutable.
    smoke_root = run_root(config["inscl_root"]) / "smoke"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    ensure_dir(smoke_root)
    set_seed(int(config["seed"]))
    tokenizer = load_tokenizer(config["model_path"])
    queries = [
        "Find the current weather forecast for Boston.",
        "Retrieve recent market prices for a stock symbol.",
    ]
    inputs = tokenizer(
        format_queries(queries),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=96,
    ).to(device)
    started = time.monotonic()
    model = NeutralLlamaToolClassifier(
        model_path=config["model_path"],
        num_tools=32,
        seed=config["seed"],
        lora_rank=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        lora_target_modules=tuple(config["lora_target_modules"]),
        gradient_checkpointing=True,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-4,
        weight_decay=0.01,
    )
    model.train()
    logits = model(**inputs)
    if logits.shape != (2, 32):
        raise RuntimeError(f"Smoke forward shape mismatch: {tuple(logits.shape)}")
    loss = F.cross_entropy(logits.float(), torch.tensor([1, 2], device=device))
    loss.backward()
    optimizer.step()
    base_eval = evaluate_rows(
        model,
        tokenizer,
        [
            {"query": queries[0], "positive_tool_id": 1},
            {"query": queries[1], "positive_tool_id": 2},
        ],
        num_tools=32,
        device=device,
        batch_size=2,
        max_length=96,
    )
    base_eval.pop("_accumulator")
    base_path = smoke_root / "base.pt"
    save_checkpoint(base_path, model, {"stage": "smoke_base", "completed_epochs": 1})
    base_checksum = tensor_checksum(model.classifier.weight)
    del optimizer, model, logits, loss
    gc.collect()
    torch.cuda.empty_cache()

    model, payload = load_checkpoint_model(base_path, {**config, "gradient_checkpointing": True}, device)
    if tensor_checksum(model.classifier.weight) != base_checksum:
        raise RuntimeError("Smoke checkpoint round-trip changed classifier")
    expansion = model.expand_classifier(40, seed=int(config["seed"]) + 1)
    if expansion["old_num_tools"] != 32 or expansion["new_num_tools"] != 8:
        raise RuntimeError("Smoke classifier expansion metadata mismatch")
    old_before = model.classifier.weight[:32].detach().cpu().clone()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4, weight_decay=0.01
    )
    optimizer.zero_grad(set_to_none=True)
    logits = model(**inputs)
    if logits.shape != (2, 40):
        raise RuntimeError("Expanded smoke logits are not global classifier width")
    loss = F.cross_entropy(logits.float(), torch.tensor([35, 2], device=device))
    loss.backward()
    old_grad_norm = float(model.classifier.weight.grad[:32].norm().item())
    optimizer.step()
    old_after = model.classifier.weight[:32].detach().cpu()
    if old_grad_norm <= 0 or torch.equal(old_before, old_after):
        raise RuntimeError("Smoke old classifier rows are not trainable")
    task1_eval = evaluate_rows(
        model,
        tokenizer,
        [
            {"query": queries[0], "positive_tool_id": 35},
            {"query": queries[1], "positive_tool_id": 2},
        ],
        num_tools=40,
        device=device,
        batch_size=2,
        max_length=96,
    )
    task1_eval.pop("_accumulator")
    expanded_path = smoke_root / "task1.pt"
    save_checkpoint(expanded_path, model, {"stage": "smoke_task1", "expansion": expansion}, optimizer=optimizer)

    raw, allocation = exact_integer_allocation(7, {"base": 0.3, "task1": 0.7}, ["base", "task1"])
    if sum(allocation.values()) != 7:
        raise RuntimeError("Synthetic dynamic allocation failed")
    quota = _instruction_quota(
        7,
        [1, 2, 3],
        {1: 3.0, 2: 2.0, 3: 1.0},
        {1: 2, 2: 3, 3: 5},
        seed=42,
    )
    if sum(quota.values()) != 7 or any(quota[key] > {1: 2, 2: 3, 3: 5}[key] for key in quota):
        raise RuntimeError("Synthetic instruction quota failed")

    method_configs = {method: read_json(method_root(inscl_root, method) / "config.json") for method in METHODS}
    core_hashes = {payload["shared_core_config_hash"] for payload in method_configs.values()}
    policies = {payload["replay_policy"] for payload in method_configs.values()}
    if len(core_hashes) != 1 or len(policies) != len(METHODS):
        raise RuntimeError("Three-method configuration isolation/fairness check failed")

    replay_checks = {}
    for stage in STAGES[1:]:
        counts = {}
        for method in ("random_replay", "inscl"):
            rows = list(iter_jsonl(method_root(inscl_root, method) / "replay" / f"replay_manifest_{stage}.jsonl"))
            sample_ids = [row["sample_id"] for row in rows]
            if len(sample_ids) != len(set(sample_ids)):
                raise RuntimeError(f"Duplicate smoke replay samples for {method}/{stage}")
            counts[method] = len(rows)
        if counts["random_replay"] != counts["inscl"]:
            raise RuntimeError(f"Replay fairness failed for {stage}: {counts}")
        replay_checks[stage] = counts

    config_hash = canonical_json_hash(config)
    synthetic_resume = {
        "num_tools": 40,
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        "metadata": {
            "method": "no_replay",
            "stage": "task1",
            "training_config_hash": config_hash,
            "train_limit": 2,
            "completed_epochs": 1,
            "expansion": {"old_num_tools": 32, "new_num_tools": 8, "total_num_tools": 40},
        },
    }
    _validate_resume_payload(
        synthetic_resume,
        "no_replay",
        "task1",
        40,
        32,
        config_hash,
        2,
        2,
    )

    independence = source_independence(Path(inscl_root) / "tool_inscl_faithful")
    if not independence["pass"]:
        raise RuntimeError(f"Faithful model independence failed: {independence}")
    report = {
        "created_at": utc_timestamp(),
        "pass": True,
        "device": device,
        "seconds": time.monotonic() - started,
        "forward_backward": "PASS",
        "checkpoint_round_trip": "PASS",
        "base_global_eval": base_eval,
        "task1_global_eval": task1_eval,
        "classifier_expansion": expansion,
        "old_classifier_rows_trainable": True,
        "old_classifier_grad_norm": old_grad_norm,
        "global_logits_shape": [2, 40],
        "synthetic_dynamic_allocation": allocation,
        "synthetic_instruction_quota": quota,
        "resume_validation": "PASS",
        "method_config_isolation": "PASS",
        "real_replay_manifest_checks": replay_checks,
        "model_independence": independence,
        "lora_state_tensor_count": len(lora_state_dict(model.encoder)),
        "cuda_peak_memory_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
    }
    write_json(smoke_root / "smoke_report.json", report)
    print("[faithful][smoke] PASS", report)
    return report

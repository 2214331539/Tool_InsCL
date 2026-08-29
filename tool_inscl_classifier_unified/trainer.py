import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .utils import (
    ensure_dir,
    iter_jsonl,
    set_seed,
    tensor_checksum,
    utc_timestamp,
    write_json,
)

from .checkpoint import build_next_stage_model, save_checkpoint
from .config import STAGES, inscl_replay_root, shared_asset_root
from .model import ToolInsCLUnifiedClassifierModel, load_tokenizer


class RetrievalRows(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class QueryCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __call__(self, rows):
        batch = self.tokenizer(
            [row["query"] for row in rows],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        batch["labels"] = torch.tensor(
            [int(row["positive_tool_id"]) for row in rows], dtype=torch.long
        )
        return batch


def relative_loss_improvement(previous_loss, current_loss):
    if previous_loss is None:
        return None
    denominator = max(abs(float(previous_loss)), 1e-12)
    return (float(previous_loss) - float(current_loss)) / denominator


def load_training_rows(inscl_root, stage, limit=None):
    current_path = shared_asset_root(inscl_root) / "data" / f"train_{stage}.jsonl"
    current = list(iter_jsonl(current_path))
    replay = []
    replay_path = None
    if stage != "base":
        replay_path = inscl_replay_root(inscl_root) / f"replay_manifest_{stage}.jsonl"
        replay = list(iter_jsonl(replay_path))
    if limit is not None:
        current = current[: int(limit)]
        replay = replay[: int(round(len(current) * 0.25))]
    if len({row["sample_id"] for row in replay}) != len(replay):
        raise RuntimeError(f"Duplicate replay sample IDs for {stage}")
    return current + replay, current, replay, current_path, replay_path


def _build_optimizer(model, config):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    expected = list(model.classifier.parameters())
    if {id(parameter) for parameter in trainable} != {id(parameter) for parameter in expected}:
        raise RuntimeError("Only the complete unified classifier may be optimized")
    return AdamW(trainable, lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))


def train_stage(
    inscl_root,
    stage,
    config,
    output_checkpoint,
    previous_checkpoint=None,
    device="cuda:0",
    train_limit=None,
):
    if stage not in STAGES:
        raise ValueError(stage)
    set_seed(int(config["seed"]))
    stage_index = STAGES.index(stage)
    total_tools = int(config["stage_total_tool_counts"][stage])
    expected_old = 0 if stage == "base" else int(
        config["stage_total_tool_counts"][STAGES[stage_index - 1]]
    )
    if stage == "base":
        if previous_checkpoint is not None:
            raise RuntimeError("Base must not receive a previous checkpoint")
        model = ToolInsCLUnifiedClassifierModel(
            config["model_path"], total_tools, seed=config["seed"], device=device
        )
        previous_payload = None
        expansion = {
            "old_num_tools": 0,
            "new_num_tools": total_tools,
            "total_num_tools": total_tools,
        }
    else:
        if previous_checkpoint is None:
            raise RuntimeError(f"{stage} requires the previous checkpoint")
        model, previous_payload, expansion = build_next_stage_model(
            previous_checkpoint,
            config,
            current_total_num_tools=total_tools,
            device=device,
            seed=int(config["seed"]) + stage_index,
        )
        if int(previous_payload["num_tools"]) != expected_old:
            raise RuntimeError("Unified CL inheritance previous row count mismatch")
    if expansion["old_num_tools"] != expected_old or model.num_tools != total_tools:
        raise RuntimeError("Unified CL inheritance old/new/total counts disagree")

    model.assert_model_contract()
    rows, current, replay, current_path, replay_path = load_training_rows(
        inscl_root, stage, train_limit
    )
    if not rows:
        raise RuntimeError(f"No training rows for {stage}")
    if max(int(row["positive_tool_id"]) for row in rows) >= total_tools:
        raise RuntimeError("Training label exceeds unified classifier rows")

    print(
        f"[classifier-unified][inheritance] stage={stage} previous={previous_checkpoint} "
        f"old={expansion['old_num_tools']} new={expansion['new_num_tools']} total={total_tools}"
    )
    print(
        f"[classifier-unified][data] current={current_path} current_rows={len(current)} "
        f"replay={replay_path} replay_rows={len(replay)}"
    )
    print(
        "[classifier-unified][contract] llama=frozen classifier=unified-all-trainable "
        "split-head=false lora=false prompt=false router=false boxes=false"
    )

    tokenizer = load_tokenizer(config["model_path"])
    collator = QueryCollator(tokenizer, config["max_length"])
    optimizer = _build_optimizer(model, config)
    epochs = int(config["base_epochs"] if stage == "base" else config["incremental_epochs"])
    min_epochs = int(config.get("min_epochs", 1))
    early_stop_threshold = config.get("early_stopping_relative_improvement")
    early_stop_threshold = (
        None if early_stop_threshold is None else float(early_stop_threshold)
    )
    early_stop_patience = int(config.get("early_stopping_patience", 1))
    if min_epochs < 1 or min_epochs > epochs:
        raise ValueError(f"min_epochs must be in [1, {epochs}], got {min_epochs}")
    if early_stop_threshold is not None and early_stop_threshold < 0:
        raise ValueError("early_stopping_relative_improvement must be non-negative")
    if early_stop_patience < 1:
        raise ValueError("early_stopping_patience must be positive")
    gradient_accumulation = int(config["gradient_accumulation_steps"])
    old_num_tools = int(expansion["old_num_tools"])
    old_before = (
        model.classifier.weight[:old_num_tools].detach().cpu().clone()
        if old_num_tools else None
    )
    old_checksum_before = tensor_checksum(old_before) if old_before is not None else None
    old_gradient_norm_first_update = None
    old_rows_changed_first_update = None
    epoch_records = []
    below_threshold_epochs = 0
    early_stopped = False
    early_stop_reason = None
    started = time.monotonic()

    print(
        f"[classifier-unified][schedule] stage={stage} max_epochs={epochs} "
        f"min_epochs={min_epochs} relative_improvement_threshold={early_stop_threshold} "
        f"patience={early_stop_patience}"
    )

    for epoch in range(epochs):
        generator = torch.Generator().manual_seed(int(config["seed"]) + 1000 * stage_index + epoch)
        loader = DataLoader(
            RetrievalRows(rows),
            batch_size=int(config["micro_batch_size"]),
            shuffle=True,
            generator=generator,
            num_workers=0,
            collate_fn=collator,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        samples = 0
        updates = 0
        epoch_start = time.monotonic()
        iterator = tqdm(loader, desc=f"classifier-unified/{stage} epoch {epoch + 1}", dynamic_ncols=True)
        for micro_step, batch in enumerate(iterator):
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")
            ):
                logits = model(**inputs)
                if logits.shape[-1] != total_tools:
                    raise RuntimeError("Unified global classifier output width mismatch")
                loss = F.cross_entropy(logits.float(), labels)
            (loss / gradient_accumulation).backward()
            running += float(loss.item()) * labels.shape[0]
            samples += int(labels.shape[0])
            should_step = (micro_step + 1) % gradient_accumulation == 0 or micro_step + 1 == len(loader)
            if should_step:
                gradient = model.classifier.weight.grad
                if gradient is None or not math.isfinite(float(gradient.float().norm().item())):
                    raise RuntimeError("Unified classifier did not receive a finite gradient")
                if old_num_tools and old_gradient_norm_first_update is None:
                    old_gradient_norm_first_update = float(gradient[:old_num_tools].float().norm().item())
                    if old_gradient_norm_first_update <= 0:
                        raise RuntimeError("Historical classifier rows received no gradient")
                torch.nn.utils.clip_grad_norm_(
                    model.classifier.parameters(), float(config["max_grad_norm"])
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if old_num_tools and old_rows_changed_first_update is None:
                    old_rows_changed_first_update = not torch.equal(
                        old_before, model.classifier.weight[:old_num_tools].detach().cpu()
                    )
                    if not old_rows_changed_first_update:
                        raise RuntimeError("Historical classifier rows did not change after optimizer step")
            iterator.set_postfix(loss=f"{loss.item():.4f}", updates=updates)
        average_loss = running / max(samples, 1)
        epoch_seconds = time.monotonic() - epoch_start
        previous_loss = epoch_records[-1]["average_global_ce"] if epoch_records else None
        relative_improvement = relative_loss_improvement(previous_loss, average_loss)
        if (
            early_stop_threshold is not None
            and epoch + 1 >= min_epochs
            and relative_improvement is not None
        ):
            if relative_improvement < early_stop_threshold:
                below_threshold_epochs += 1
            else:
                below_threshold_epochs = 0
        epoch_records.append(
            {
                "epoch": epoch + 1,
                "average_global_ce": average_loss,
                "samples": samples,
                "optimizer_updates": updates,
                "epoch_seconds": epoch_seconds,
                "samples_per_second": samples / max(epoch_seconds, 1e-9),
                "relative_loss_improvement": relative_improvement,
                "early_stop_below_threshold_epochs": below_threshold_epochs,
            }
        )
        print(
            f"[classifier-unified][epoch] stage={stage} epoch={epoch + 1}/{epochs} "
            f"loss={average_loss:.8f} relative_improvement={relative_improvement}"
        )
        if below_threshold_epochs >= early_stop_patience:
            early_stopped = True
            early_stop_reason = (
                f"relative loss improvement remained below {early_stop_threshold:.6f} "
                f"for {early_stop_patience} epoch(s) after min_epochs={min_epochs}"
            )
            print(
                f"[classifier-unified][early-stop] stage={stage} "
                f"completed_epochs={epoch + 1} reason={early_stop_reason}"
            )
            break

    old_checksum_after = (
        tensor_checksum(model.classifier.weight[:old_num_tools].detach().cpu())
        if old_num_tools else None
    )
    if old_num_tools and old_checksum_after == old_checksum_before:
        raise RuntimeError("Historical classifier checksum did not change during stage training")
    metadata = {
        "method": "inscl_classifier_unified_all_trainable",
        "stage": stage,
        "seed": int(config["seed"]),
        "old_num_tools": old_num_tools,
        "new_num_tools": int(expansion["new_num_tools"]),
        "total_num_tools": total_tools,
        "tool_id_order": "row_index_equals_global_tool_id",
        "current_sample_count": len(current),
        "replay_sample_count": len(replay),
        "total_train_sample_count": len(rows),
        "current_train_path": str(current_path.resolve()),
        "replay_path": str(replay_path.resolve()) if replay_path else None,
        "loss": "global cross entropy over one unified cumulative classifier",
        "parameter_summary": model.parameter_summary(),
        "epoch_records": epoch_records,
        "max_epochs": epochs,
        "min_epochs": min_epochs,
        "completed_epochs": len(epoch_records),
        "early_stopping_relative_improvement": early_stop_threshold,
        "early_stopping_patience": early_stop_patience,
        "early_stopped": early_stopped,
        "early_stop_reason": early_stop_reason,
        "old_rows_gradient_norm_first_update": old_gradient_norm_first_update,
        "old_rows_changed_first_update": old_rows_changed_first_update,
        "old_rows_checksum_before": old_checksum_before,
        "old_rows_checksum_after": old_checksum_after,
        "stage_train_seconds": time.monotonic() - started,
        "completed_at": utc_timestamp(),
    }
    save_checkpoint(output_checkpoint, model, metadata)
    diagnostics = ensure_dir(Path(config["output_dir"]) / "diagnostics")
    write_json(diagnostics / f"train_{stage}.json", metadata)
    return metadata

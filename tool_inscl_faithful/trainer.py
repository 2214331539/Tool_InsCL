import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .checkpoint import inspect_checkpoint, load_checkpoint_model, save_checkpoint
from .config import STAGES, method_root, shared_root, stage_training_schedule
from .model import NeutralLlamaToolClassifier, format_queries, load_tokenizer
from .utils import (
    cuda_peak_memory_mb,
    canonical_json_hash,
    ensure_dir,
    iter_jsonl,
    set_seed,
    tensor_checksum,
    utc_timestamp,
    write_json,
)


def _latest_resume_checkpoint(output_checkpoint, stage):
    resume_dir = Path(output_checkpoint).parent / "resume"
    candidates = []
    for path in resume_dir.glob(f"{stage}_epoch_*.pt"):
        try:
            completed = int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        candidates.append((completed, path))
    return max(candidates, default=(0, None), key=lambda item: item[0])


def _validate_resume_payload(
    payload,
    method,
    stage,
    expected_tools,
    expected_previous,
    config_hash,
    train_limit,
    total_epochs,
):
    metadata = payload.get("metadata", {})
    errors = []
    if metadata.get("method") != method:
        errors.append(f"method={metadata.get('method')!r}")
    if metadata.get("stage") != stage:
        errors.append(f"stage={metadata.get('stage')!r}")
    if int(payload.get("num_tools", -1)) != int(expected_tools):
        errors.append(f"num_tools={payload.get('num_tools')!r}")
    if metadata.get("training_config_hash") != config_hash:
        errors.append("training_config_hash mismatch")
    if metadata.get("train_limit") != train_limit:
        errors.append(f"train_limit={metadata.get('train_limit')!r}")
    completed_epochs = int(metadata.get("completed_epochs", 0))
    if completed_epochs <= 0 or completed_epochs > int(total_epochs):
        errors.append(f"completed_epochs={completed_epochs}")
    expansion = metadata.get("expansion", {})
    if int(expansion.get("total_num_tools", -1)) != int(expected_tools):
        errors.append("expansion.total_num_tools mismatch")
    if int(expansion.get("old_num_tools", -1)) != int(expected_previous):
        errors.append("expansion.old_num_tools mismatch")
    if "optimizer_state_dict" not in payload:
        errors.append("optimizer_state_dict missing")
    if errors:
        raise RuntimeError(f"Unsafe resume checkpoint for {method}/{stage}: {', '.join(errors)}")
    return metadata


class RetrievalRows(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class RetrievalCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.truncated_samples = 0
        self.total_samples = 0

    def __call__(self, rows):
        texts = format_queries([row["query"] for row in rows])
        tokenized = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_length=True,
        )
        self.total_samples += len(rows)
        self.truncated_samples += sum(int(length) >= self.max_length for length in tokenized.pop("length").tolist())
        tokenized["labels"] = torch.tensor([int(row["positive_tool_id"]) for row in rows], dtype=torch.long)
        tokenized["sample_ids"] = [row["sample_id"] for row in rows]
        return tokenized


def load_training_rows(inscl_root, method, stage, limit=None):
    current = list(iter_jsonl(shared_root(inscl_root) / "data" / f"train_{stage}.jsonl"))
    replay = []
    if method in {"random_replay", "inscl"} and stage != "base":
        replay = list(iter_jsonl(method_root(inscl_root, method) / "replay" / f"replay_manifest_{stage}.jsonl"))
    if limit is not None:
        current = current[: int(limit)]
        replay_limit = int(round(len(current) * 0.25)) if replay else 0
        replay = replay[:replay_limit]
    rows = current + replay
    if len({row["sample_id"] for row in replay}) != len(replay):
        raise RuntimeError(f"Duplicate replay sample IDs in {method}/{stage}")
    return rows, current, replay


def _optimizer(model, config):
    lora_params, classifier_params = [], list(model.classifier.parameters())
    classifier_ids = {id(parameter) for parameter in classifier_params}
    for parameter in model.parameters():
        if parameter.requires_grad and id(parameter) not in classifier_ids:
            lora_params.append(parameter)
    if not lora_params or not classifier_params:
        raise RuntimeError("Optimizer requires both LoRA and unified classifier parameters")
    optimizer = AdamW(
        [
            {"params": lora_params, "lr": float(config["learning_rate"]), "name": "shared_lora"},
            {"params": classifier_params, "lr": float(config["classifier_learning_rate"]), "name": "unified_classifier"},
        ],
        weight_decay=float(config["weight_decay"]),
    )
    optimizer_param_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if id(model.classifier.weight) not in optimizer_param_ids or id(model.classifier.bias) not in optimizer_param_ids:
        raise RuntimeError("Unified classifier is not registered in optimizer")
    return optimizer


def _loss_convergence_update(previous_loss, current_loss, counter, schedule):
    if previous_loss is None:
        return {
            "absolute_change": None,
            "relative_change": None,
            "relative_decrease": None,
            "is_plateau_epoch": False,
            "consecutive_plateau_epochs": 0,
        }
    absolute_change = abs(float(previous_loss) - float(current_loss))
    relative_change = absolute_change / max(abs(float(previous_loss)), 1e-12)
    relative_decrease = (float(previous_loss) - float(current_loss)) / max(
        abs(float(previous_loss)), 1e-12
    )
    if schedule.get("mode", "absolute_and_relative_change") == "relative_loss_decrease":
        is_plateau = relative_decrease < float(schedule["relative_delta"])
    else:
        is_plateau = (
            absolute_change <= float(schedule["absolute_delta"])
            and relative_change <= float(schedule["relative_delta"])
        )
    return {
        "absolute_change": absolute_change,
        "relative_change": relative_change,
        "relative_decrease": relative_decrease,
        "is_plateau_epoch": bool(is_plateau),
        "consecutive_plateau_epochs": int(counter + 1 if is_plateau else 0),
    }


def _stage_metadata(
    method,
    stage,
    rows,
    current,
    replay,
    config,
    model,
    expansion,
    epoch_records,
    duration,
    peak,
    schedule,
    stopped_early,
    stopping_reason,
):
    return {
        "method": method,
        "stage": stage,
        "seed": int(config["seed"]),
        "epochs": len(epoch_records),
        "completed_epochs": len(epoch_records),
        "training_schedule": schedule,
        "stopped_early": bool(stopped_early),
        "stopping_reason": stopping_reason,
        "current_sample_count": len(current),
        "replay_sample_count": len(replay),
        "total_train_sample_count": len(rows),
        "classifier_rows": int(model.num_tools),
        "tool_id_order": "row_index_equals_global_tool_id",
        "input_template": "fixed task instruction plus user query only",
        "tool_metadata_in_model_input": False,
        "loss": "global cross entropy over all cumulative tools",
        "expansion": expansion,
        "parameter_summary": model.parameter_summary(),
        "epoch_records": epoch_records,
        "stage_train_seconds": duration,
        "cuda_peak_memory_mb": peak,
        "completed_at": utc_timestamp(),
    }


def train_stage(
    inscl_root,
    method,
    stage,
    config,
    device="cuda:0",
    previous_checkpoint=None,
    output_checkpoint=None,
    train_limit=None,
):
    set_seed(int(config["seed"]))
    stage_index = STAGES.index(stage)
    schedule = stage_training_schedule(config, stage)
    expected_tools = int(config["stage_total_tool_counts"][stage])
    expected_previous = (
        0
        if stage == "base"
        else int(config["stage_total_tool_counts"][STAGES[stage_index - 1]])
    )
    config_hash = canonical_json_hash(config)
    output_checkpoint = Path(output_checkpoint or method_root(inscl_root, method) / "checkpoints" / f"{stage}.pt")
    ensure_dir(output_checkpoint.parent)
    tokenizer = load_tokenizer(config["model_path"])

    latest_epoch, resume_path = _latest_resume_checkpoint(output_checkpoint, stage)
    resume_metadata = None
    previous_payload = None
    if resume_path is not None:
        model, resume_payload = load_checkpoint_model(resume_path, config, device)
        resume_metadata = _validate_resume_payload(
            resume_payload,
            method,
            stage,
            expected_tools,
            expected_previous,
            config_hash,
            train_limit,
            schedule["max_epochs"],
        )
        if latest_epoch != int(resume_metadata["completed_epochs"]):
            raise RuntimeError(f"Resume filename epoch {latest_epoch} disagrees with checkpoint metadata")
        expansion = resume_metadata["expansion"]
        print(f"[faithful][resume] {method}/{stage} from {resume_path} at epoch {latest_epoch}")
    elif stage == "base":
        if previous_checkpoint is not None:
            raise ValueError("Base stage must not receive a previous checkpoint")
        model = NeutralLlamaToolClassifier(
            model_path=config["model_path"],
            num_tools=expected_tools,
            seed=config["seed"],
            lora_rank=config["lora_rank"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            lora_target_modules=tuple(config["lora_target_modules"]),
            gradient_checkpointing=True,
            device=device,
        )
        expansion = {
            "old_num_tools": 0,
            "new_num_tools": expected_tools,
            "total_num_tools": expected_tools,
        }
        initial_path = shared_root(inscl_root) / "initial_state.pt"
        if not initial_path.exists():
            save_checkpoint(
                initial_path,
                model,
                {"stage": "initial", "seed": config["seed"], "parameter_summary": model.parameter_summary()},
            )
    else:
        if previous_checkpoint is None:
            raise ValueError(f"{stage} requires previous_checkpoint")
        model, previous_payload = load_checkpoint_model(previous_checkpoint, config, device)
        previous_tools = int(previous_payload["num_tools"])
        if previous_tools != expected_previous:
            raise RuntimeError(
                f"Classifier inheritance error: previous rows={previous_tools}, expected={expected_previous}"
            )
        expansion = model.expand_classifier(expected_tools, seed=int(config["seed"]) + stage_index)
        if expansion["old_num_tools"] != previous_tools:
            raise RuntimeError("Classifier expansion did not inherit every previous row")

    if stage != "base":
        if previous_checkpoint is None:
            raise ValueError(f"{stage} requires previous_checkpoint even when resuming")
        if previous_payload is None:
            previous_payload = inspect_checkpoint(previous_checkpoint)
        if int(previous_payload["num_tools"]) != expected_previous:
            raise RuntimeError("Previous checkpoint classifier rows changed while resuming")
        inherited_checksum = expansion.get("old_rows_checksum_before")
        if inherited_checksum != previous_payload["classifier_weight_checksum"]:
            raise RuntimeError("Resume/expansion provenance does not match the previous classifier checkpoint")

    model.train()
    optimizer = _optimizer(model, config)
    if resume_metadata is not None:
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
    rows, current, replay = load_training_rows(inscl_root, method, stage, limit=train_limit)
    if not rows:
        raise RuntimeError(f"No training rows for {method}/{stage}")
    max_label = max(int(row["positive_tool_id"]) for row in rows)
    if max_label >= expected_tools:
        raise RuntimeError(f"Training label {max_label} exceeds classifier rows {expected_tools}")

    collator = RetrievalCollator(tokenizer, config["max_length"])
    gradient_accumulation = int(config["gradient_accumulation_steps"])
    epoch_records = list(resume_metadata.get("epoch_records", [])) if resume_metadata else []
    start_epoch = int(resume_metadata.get("completed_epochs", 0)) if resume_metadata else 0
    resume_already_at_max = start_epoch >= int(schedule["max_epochs"])
    best_loss = min((float(row["average_global_ce"]) for row in epoch_records), default=math.inf)
    stage_start = time.monotonic()
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    old_num_tools = int(expansion["old_num_tools"])
    old_row_indices = sorted(set([0, max(old_num_tools // 2, 0), max(old_num_tools - 1, 0)])) if old_num_tools else []
    old_before_current = model.classifier.weight.detach()[old_row_indices].cpu().clone() if old_row_indices else None
    stage_start_old_probe_checksum = (
        resume_metadata.get("stage_start_old_probe_checksum")
        if resume_metadata
        else tensor_checksum(old_before_current) if old_row_indices else None
    )
    old_grad_norm = resume_metadata.get("old_rows_gradient_norm_first_update") if resume_metadata else None
    old_rows_changed_ever = bool(resume_metadata.get("old_rows_changed", False)) if resume_metadata else False
    first_update_done = False
    convergence_counter = int(resume_metadata.get("convergence_counter", 0)) if resume_metadata else 0
    stopped_early = False
    stopping_reason = f"max_epochs={schedule['max_epochs']} reached"

    print(
        f"[faithful][schedule] {method}/{stage} start_epoch={start_epoch} "
        f"min_epochs={schedule['min_epochs']} max_epochs={schedule['max_epochs']} "
        f"patience={schedule['patience']} abs_delta={schedule['absolute_delta']} "
        f"relative_delta={schedule['relative_delta']} mode={schedule['mode']}"
    )
    if resume_already_at_max:
        print(
            f"[faithful][schedule] {method}/{stage} resume epoch {start_epoch} already reaches "
            f"max_epochs={schedule['max_epochs']}; promoting resume state to final checkpoint"
        )

    for epoch in range(start_epoch, int(schedule["max_epochs"])):
        generator = torch.Generator()
        generator.manual_seed(int(config["seed"]) + 1000 * stage_index + epoch)
        loader = DataLoader(
            RetrievalRows(rows),
            batch_size=int(config["micro_batch_size"]),
            shuffle=True,
            generator=generator,
            num_workers=0,
            collate_fn=collator,
            drop_last=False,
        )
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        samples_seen = 0
        updates = 0
        epoch_start = time.monotonic()
        iterator = tqdm(loader, desc=f"{method}/{stage} epoch {epoch + 1}", dynamic_ncols=True)
        for micro_step, batch in enumerate(iterator):
            labels = batch.pop("labels").to(device)
            batch.pop("sample_ids")
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                logits = model(**inputs)
                if logits.shape[-1] != expected_tools:
                    raise RuntimeError(f"Global logits rows={logits.shape[-1]}, expected={expected_tools}")
                loss = F.cross_entropy(logits.float(), labels)
            (loss / gradient_accumulation).backward()
            running_loss += float(loss.item()) * labels.shape[0]
            samples_seen += int(labels.shape[0])
            should_step = (micro_step + 1) % gradient_accumulation == 0 or micro_step + 1 == len(loader)
            if should_step:
                if old_num_tools and not first_update_done:
                    current_old_grad_norm = float(model.classifier.weight.grad[:old_num_tools].float().norm().item())
                    if not math.isfinite(current_old_grad_norm) or current_old_grad_norm <= 0:
                        raise RuntimeError("Old classifier rows received no gradient")
                    if old_grad_norm is None:
                        old_grad_norm = current_old_grad_norm
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    float(config["max_grad_norm"]),
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if old_num_tools and not first_update_done:
                    after = model.classifier.weight.detach()[old_row_indices].cpu()
                    if torch.equal(old_before_current, after):
                        raise RuntimeError("Old classifier row probes did not update after an optimizer step")
                    old_rows_changed_ever = True
                    first_update_done = True
            iterator.set_postfix(loss=f"{loss.item():.4f}", updates=updates)
        epoch_seconds = time.monotonic() - epoch_start
        average_loss = running_loss / max(samples_seen, 1)
        previous_loss = float(epoch_records[-1]["average_global_ce"]) if epoch_records else None
        convergence = _loss_convergence_update(
            previous_loss,
            average_loss,
            convergence_counter,
            schedule,
        )
        convergence_counter = int(convergence["consecutive_plateau_epochs"])
        epoch_record = {
            "epoch": epoch + 1,
            "average_global_ce": average_loss,
            "samples": samples_seen,
            "optimizer_updates": updates,
            "epoch_seconds": epoch_seconds,
            "samples_per_second": samples_seen / max(epoch_seconds, 1e-9),
            "loss_absolute_change": convergence["absolute_change"],
            "loss_relative_change": convergence["relative_change"],
            "loss_relative_decrease": convergence["relative_decrease"],
            "loss_plateau_epoch": convergence["is_plateau_epoch"],
            "consecutive_plateau_epochs": convergence_counter,
        }
        epoch_records.append(epoch_record)
        resume_path = output_checkpoint.parent / "resume" / f"{stage}_epoch_{epoch + 1}.pt"
        save_checkpoint(
            resume_path,
            model,
            {
                "stage": stage,
                "method": method,
                "completed_epochs": epoch + 1,
                "expansion": expansion,
                "epoch_records": epoch_records,
                "training_config_hash": config_hash,
                "train_limit": train_limit,
                "stage_start_old_probe_checksum": stage_start_old_probe_checksum,
                "old_rows_gradient_norm_first_update": old_grad_norm,
                "old_rows_changed": old_rows_changed_ever,
                "stage_schedule": schedule,
                "convergence_counter": convergence_counter,
            },
            optimizer=optimizer,
        )
        if average_loss < best_loss:
            best_loss = average_loss
            best_path = output_checkpoint.parent / f"{stage}_best.pt"
            shutil.copy2(resume_path, best_path)
        print(
            f"[faithful][convergence] {method}/{stage} epoch={epoch + 1} "
            f"loss={average_loss:.8f} abs_change={convergence['absolute_change']} "
            f"relative_change={convergence['relative_change']} "
            f"plateau_count={convergence_counter}/{schedule['patience']}"
        )
        if (
            int(schedule["patience"]) > 0
            and epoch + 1 >= int(schedule["min_epochs"])
            and convergence_counter >= int(schedule["patience"])
        ):
            stopped_early = True
            stopping_reason = (
                f"global CE converged for {convergence_counter} consecutive epochs after "
                f"minimum {schedule['min_epochs']} epochs"
            )
            print(f"[faithful][early-stop] {method}/{stage}: {stopping_reason}")
            break

    duration = sum(float(row["epoch_seconds"]) for row in epoch_records)
    peak = cuda_peak_memory_mb(device)
    metadata = _stage_metadata(
        method,
        stage,
        rows,
        current,
        replay,
        config,
        model,
        expansion,
        epoch_records,
        duration,
        peak,
        schedule,
        stopped_early,
        stopping_reason,
    )
    if old_num_tools:
        final_probe_checksum = tensor_checksum(model.classifier.weight.detach()[old_row_indices])
        metadata["old_classifier_trainability_check"] = {
            "probe_row_ids": old_row_indices,
            "probe_checksum_before": stage_start_old_probe_checksum,
            "probe_checksum_after": final_probe_checksum,
            "old_rows_gradient_norm_first_update": old_grad_norm,
            "old_rows_changed": old_rows_changed_ever and stage_start_old_probe_checksum != final_probe_checksum,
            "optimizer_contains_unified_classifier": True,
        }
        if not metadata["old_classifier_trainability_check"]["old_rows_changed"]:
            raise RuntimeError("Old classifier rows did not change during stage training")
    save_checkpoint(output_checkpoint, model, metadata)
    write_json(method_root(inscl_root, method) / "diagnostics" / f"train_{stage}.json", metadata)
    return metadata

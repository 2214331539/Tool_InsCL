import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from tool_inscl_faithful.utils import ensure_dir, iter_jsonl, set_seed, tensor_checksum, utc_timestamp, write_json

from .checkpoint import build_next_stage_model, save_checkpoint
from .config import STAGES, inscl_replay_root, shared_asset_root
from .model import ToolHCLClassifierAlignedModel, load_tokenizer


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
        batch["labels"] = torch.tensor([int(row["positive_tool_id"]) for row in rows], dtype=torch.long)
        return batch


def relative_loss_update(previous_loss, current_loss, plateau_epochs, relative_delta):
    if previous_loss is None:
        return None, False, 0
    relative_decrease = (float(previous_loss) - float(current_loss)) / max(
        abs(float(previous_loss)), 1e-12
    )
    is_plateau = relative_decrease < float(relative_delta)
    next_plateau_epochs = int(plateau_epochs) + 1 if is_plateau else 0
    return relative_decrease, is_plateau, next_plateau_epochs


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
    rows = current + replay
    if len({row["sample_id"] for row in replay}) != len(replay):
        raise RuntimeError(f"Duplicate replay sample IDs for {stage}")
    return rows, current, replay, current_path, replay_path


def _build_optimizer(model, config):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    expected = list(model.classifier_new.parameters())
    if {id(parameter) for parameter in trainable} != {id(parameter) for parameter in expected}:
        raise RuntimeError("Only classifier_new may be registered in the aligned optimizer")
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
    expected_old = 0 if stage == "base" else int(config["stage_total_tool_counts"][STAGES[stage_index - 1]])
    if stage == "base":
        if previous_checkpoint is not None:
            raise RuntimeError("Base must not receive a previous checkpoint")
        model = ToolHCLClassifierAlignedModel(
            config["model_path"], total_tools, old_num_tools=0, seed=config["seed"], device=device
        )
        previous_payload = None
    else:
        if previous_checkpoint is None:
            raise RuntimeError(f"{stage} requires the previous checkpoint")
        model, previous_payload = build_next_stage_model(
            previous_checkpoint,
            config,
            current_total_num_tools=total_tools,
            device=device,
            seed=int(config["seed"]) + stage_index,
        )
        if int(previous_payload["total_num_tools"]) != expected_old or model.old_num_tools != expected_old:
            raise RuntimeError(
                "CL inheritance error: current old_num_tools must equal previous checkpoint total_num_tools"
            )

    model.assert_model_contract()
    rows, current, replay, current_path, replay_path = load_training_rows(inscl_root, stage, train_limit)
    if not rows:
        raise RuntimeError(f"No training rows for {stage}")
    if max(int(row["positive_tool_id"]) for row in rows) >= total_tools:
        raise RuntimeError("Training label exceeds cumulative classifier rows")

    print(
        f"[classifier-aligned][inheritance] stage={stage} previous={previous_checkpoint} "
        f"old={model.old_num_tools} new={model.new_num_tools} total={model.total_num_tools}"
    )
    print(
        f"[classifier-aligned][data] current={current_path} current_rows={len(current)} "
        f"replay={replay_path} replay_rows={len(replay)}"
    )
    print("[classifier-aligned][contract] llama=frozen lora=false prompt=false router=false boxes=false")

    tokenizer = load_tokenizer(config["model_path"])
    collator = QueryCollator(tokenizer, config["max_length"])
    optimizer = _build_optimizer(model, config)
    epochs = int(config["base_epochs"] if stage == "base" else config["incremental_epochs"])
    minimum_epochs = int(config.get("minimum_epochs", 2))
    relative_delta = float(config.get("early_stopping_relative_delta", 0.05))
    patience = int(config.get("early_stopping_patience", 1))
    if epochs < 1 or minimum_epochs < 1 or minimum_epochs > epochs:
        raise ValueError(
            f"Invalid epoch schedule: minimum_epochs={minimum_epochs}, max_epochs={epochs}"
        )
    if relative_delta < 0 or patience < 1:
        raise ValueError("Early-stopping relative delta must be non-negative and patience positive")
    gradient_accumulation = int(config["gradient_accumulation_steps"])
    epoch_records = []
    plateau_epochs = 0
    stopped_early = False
    stopping_reason = f"maximum {epochs} epochs reached"
    old_checksum_before = (
        tensor_checksum(model.classifier_old.weight) if model.classifier_old is not None else None
    )
    started = time.monotonic()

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
        iterator = tqdm(loader, desc=f"classifier-aligned/{stage} epoch {epoch + 1}", dynamic_ncols=True)
        for micro_step, batch in enumerate(iterator):
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                logits = model(**inputs)
                if logits.shape[-1] != total_tools:
                    raise RuntimeError("Global classifier output width mismatch")
                loss = F.cross_entropy(logits.float(), labels)
            (loss / gradient_accumulation).backward()
            running += float(loss.item()) * labels.shape[0]
            samples += int(labels.shape[0])
            should_step = (micro_step + 1) % gradient_accumulation == 0 or micro_step + 1 == len(loader)
            if should_step:
                if model.classifier_old is not None and any(
                    parameter.grad is not None for parameter in model.classifier_old.parameters()
                ):
                    raise RuntimeError("Frozen old classifier unexpectedly received gradients")
                new_grad = model.classifier_new.weight.grad
                if new_grad is None or not math.isfinite(float(new_grad.float().norm().item())):
                    raise RuntimeError("New classifier did not receive a finite gradient")
                torch.nn.utils.clip_grad_norm_(
                    model.classifier_new.parameters(), float(config["max_grad_norm"])
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
            iterator.set_postfix(loss=f"{loss.item():.4f}", updates=updates)
        elapsed = time.monotonic() - epoch_start
        average_loss = running / max(samples, 1)
        previous_loss = epoch_records[-1]["average_global_ce"] if epoch_records else None
        relative_decrease, is_plateau, plateau_epochs = relative_loss_update(
            previous_loss,
            average_loss,
            plateau_epochs,
            relative_delta,
        )
        epoch_records.append(
            {
                "epoch": epoch + 1,
                "average_global_ce": average_loss,
                "samples": samples,
                "optimizer_updates": updates,
                "epoch_seconds": elapsed,
                "samples_per_second": samples / max(elapsed, 1e-9),
                "loss_relative_decrease": relative_decrease,
                "relative_decrease_threshold": relative_delta,
                "is_plateau_epoch": bool(is_plateau),
                "consecutive_plateau_epochs": plateau_epochs,
            }
        )
        print(
            f"[classifier-aligned][epoch] stage={stage} epoch={epoch + 1}/{epochs} "
            f"loss={average_loss:.8f} relative_decrease={relative_decrease} "
            f"plateau={plateau_epochs}/{patience}"
        )
        if epoch + 1 >= minimum_epochs and plateau_epochs >= patience:
            stopped_early = True
            stopping_reason = (
                f"loss relative decrease remained below {relative_delta:.2%} for "
                f"{plateau_epochs} epoch(s) after minimum {minimum_epochs} epochs"
            )
            print(f"[classifier-aligned][early-stop] stage={stage}: {stopping_reason}")
            break

    if model.classifier_old is not None and tensor_checksum(model.classifier_old.weight) != old_checksum_before:
        raise RuntimeError("Frozen inherited classifier rows changed during training")
    metadata = {
        "method": "inscl_classifier_aligned",
        "stage": stage,
        "seed": int(config["seed"]),
        "old_num_tools": int(model.old_num_tools),
        "new_num_tools": int(model.new_num_tools),
        "total_num_tools": int(model.total_num_tools),
        "tool_id_order": "row_index_equals_global_tool_id",
        "current_sample_count": len(current),
        "replay_sample_count": len(replay),
        "total_train_sample_count": len(rows),
        "current_train_path": str(current_path.resolve()),
        "replay_path": str(replay_path.resolve()) if replay_path else None,
        "loss": "global cross entropy over all cumulative tools",
        "parameter_summary": model.parameter_summary(),
        "epoch_records": epoch_records,
        "training_schedule": {
            "minimum_epochs": minimum_epochs,
            "maximum_epochs": epochs,
            "early_stopping_metric": "epoch_average_global_ce_relative_decrease",
            "early_stopping_relative_delta": relative_delta,
            "early_stopping_patience": patience,
        },
        "stopped_early": stopped_early,
        "stopping_reason": stopping_reason,
        "stage_train_seconds": time.monotonic() - started,
        "completed_at": utc_timestamp(),
    }
    output_checkpoint = Path(output_checkpoint)
    save_checkpoint(output_checkpoint, model, metadata)
    diagnostics = ensure_dir(Path(config["output_dir"]) / "diagnostics")
    write_json(diagnostics / f"train_{stage}.json", metadata)
    return metadata

import gc
import time

import torch
import torch.nn.functional as F

from .config import shared_root
from .model import NeutralLlamaToolClassifier, format_queries, load_tokenizer
from .utils import cuda_peak_memory_mb, iter_jsonl, set_seed, utc_timestamp, write_json


def benchmark_training(inscl_root, config, device="cuda:0", batch_sizes=(2, 4, 8, 16), steps=3):
    set_seed(int(config["seed"]))
    rows = list(iter_jsonl(shared_root(inscl_root) / "data" / "train_base.jsonl"))
    stride = max(len(rows) // 256, 1)
    representative = rows[::stride][:256]
    tokenizer = load_tokenizer(config["model_path"])
    model = NeutralLlamaToolClassifier(
        model_path=config["model_path"],
        num_tools=int(config["stage_total_tool_counts"]["base"]),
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
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    model.train()
    results = []
    for batch_size in batch_sizes:
        batch_size = int(batch_size)
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            elapsed = 0.0
            optimizer.zero_grad(set_to_none=True)
            for step in range(int(steps) + 1):
                start = step * batch_size
                selected = representative[start : start + batch_size]
                encoded = tokenizer(
                    format_queries([row["query"] for row in selected]),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=int(config["max_length"]),
                ).to(device)
                labels = torch.tensor(
                    [int(row["positive_tool_id"]) for row in selected], dtype=torch.long, device=device
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                started = time.monotonic()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                    logits = model(**encoded)
                    loss = F.cross_entropy(logits.float(), labels)
                loss.backward()
                if step == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                if step > 0:
                    elapsed += time.monotonic() - started
                model.zero_grad(set_to_none=True)
            seconds_per_microbatch = elapsed / max(int(steps), 1)
            microbatches_per_epoch = len(rows) / batch_size
            results.append(
                {
                    "batch_size": batch_size,
                    "status": "PASS",
                    "seconds_per_microbatch": seconds_per_microbatch,
                    "samples_per_second": batch_size / seconds_per_microbatch,
                    "estimated_base_epoch_seconds": microbatches_per_epoch * seconds_per_microbatch,
                    "cuda_peak_memory_mb": cuda_peak_memory_mb(device),
                }
            )
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            results.append({"batch_size": batch_size, "status": "OOM"})
    report = {
        "created_at": utc_timestamp(),
        "device": device,
        "base_train_samples": len(rows),
        "max_length": int(config["max_length"]),
        "classifier_rows": int(config["stage_total_tool_counts"]["base"]),
        "results": results,
    }
    write_json(shared_root(inscl_root) / "training_benchmark.json", report)
    print("[faithful][benchmark]", report)
    del optimizer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report

import csv
import math
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint import load_checkpoint_model
from .config import STAGES, method_root, shared_root
from .model import format_queries, load_tokenizer
from .trainer import RetrievalRows
from .utils import ensure_dir, iter_jsonl, read_json, utc_timestamp, write_json


METRICS = ("R@1", "R@3", "R@5", "NDCG@1", "NDCG@3", "NDCG@5", "MRR")


class EvalCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __call__(self, rows):
        inputs = self.tokenizer(
            format_queries([row["query"] for row in rows]),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        inputs["labels"] = torch.tensor([int(row["positive_tool_id"]) for row in rows], dtype=torch.long)
        return inputs


def _empty_accumulator():
    return {
        "valid_samples": 0,
        "hit_1": 0,
        "hit_3": 0,
        "hit_5": 0,
        "ndcg_1_sum": 0.0,
        "ndcg_3_sum": 0.0,
        "ndcg_5_sum": 0.0,
        "reciprocal_rank_sum": 0.0,
    }


def _finalize(accumulator):
    n = max(int(accumulator["valid_samples"]), 1)
    return {
        "R@1": 100.0 * accumulator["hit_1"] / n,
        "R@3": 100.0 * accumulator["hit_3"] / n,
        "R@5": 100.0 * accumulator["hit_5"] / n,
        "NDCG@1": 100.0 * accumulator["ndcg_1_sum"] / n,
        "NDCG@3": 100.0 * accumulator["ndcg_3_sum"] / n,
        "NDCG@5": 100.0 * accumulator["ndcg_5_sum"] / n,
        "MRR": 100.0 * accumulator["reciprocal_rank_sum"] / n,
        "valid_samples": int(accumulator["valid_samples"]),
    }


def _merge_accumulators(values):
    merged = _empty_accumulator()
    for value in values:
        for key in merged:
            merged[key] += value[key]
    return merged


def evaluate_rows(model, tokenizer, rows, num_tools, device, batch_size=16, max_length=160, limit=None):
    if limit is not None:
        rows = rows[: int(limit)]
    loader = DataLoader(
        RetrievalRows(rows),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=EvalCollator(tokenizer, max_length),
    )
    accumulator = _empty_accumulator()
    top1_counts = Counter()
    model.eval()
    started = time.monotonic()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="faithful global eval", dynamic_ncols=True):
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                logits = model(**inputs)
            if logits.shape[-1] != int(num_tools):
                raise RuntimeError(f"Eval logits={logits.shape[-1]}, expected global candidates={num_tools}")
            top5 = torch.topk(logits, k=min(5, num_tools), dim=-1).indices
            gold_scores = logits.gather(1, labels[:, None])
            ranks = (logits > gold_scores).sum(dim=1) + 1
            for idx in range(labels.shape[0]):
                rank = int(ranks[idx].item())
                accumulator["valid_samples"] += 1
                accumulator["reciprocal_rank_sum"] += 1.0 / rank
                predicted = int(top5[idx, 0].item())
                top1_counts[predicted] += 1
                for k in (1, 3, 5):
                    if rank <= k:
                        accumulator[f"hit_{k}"] += 1
                        accumulator[f"ndcg_{k}_sum"] += 1.0 / math.log2(rank + 1)
    result = _finalize(accumulator)
    result.update(
        {
            "candidate_tools": int(num_tools),
            "eval_seconds": time.monotonic() - started,
            "top1_unique_tools": len(top1_counts),
            "top1_top10": [
                {"tool_id": tool_id, "count": count, "fraction": count / max(accumulator["valid_samples"], 1)}
                for tool_id, count in top1_counts.most_common(10)
            ],
            "_accumulator": accumulator,
        }
    )
    return result


def _write_csv(path, fieldnames, rows):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_continual_metrics(matrix):
    stage_averages = {}
    for checkpoint_stage in STAGES:
        if checkpoint_stage not in matrix:
            continue
        seen = STAGES[: STAGES.index(checkpoint_stage) + 1]
        stage_averages[checkpoint_stage] = {
            metric: sum(matrix[checkpoint_stage][task][metric] for task in seen) / len(seen)
            for metric in METRICS
        }
    final_stage = max(stage_averages, key=lambda stage: STAGES.index(stage))
    final_seen = STAGES[: STAGES.index(final_stage) + 1]
    forgetting = {}
    for metric in ("R@1", "R@3", "R@5", "MRR"):
        values = []
        for task in final_seen[:-1]:
            history = [
                matrix[stage][task][metric]
                for stage in final_seen
                if STAGES.index(stage) >= STAGES.index(task) and task in matrix.get(stage, {})
            ]
            values.append(max(history) - matrix[final_stage][task][metric])
        forgetting[metric] = sum(values) / max(len(values), 1)
    return {
        "stage_average_performance": stage_averages,
        "final_stage": final_stage,
        "final_average_performance": stage_averages[final_stage],
        "average_incremental_performance": {
            metric: sum(row[metric] for row in stage_averages.values()) / len(stage_averages)
            for metric in METRICS
        },
        "forgetting": forgetting,
    }


def evaluate_method(inscl_root, method, config, device="cuda:0", limit=None, stages=None):
    root = method_root(inscl_root, method)
    tokenizer = load_tokenizer(config["model_path"])
    stages = tuple(stages or STAGES)
    existing_path = root / "metrics.json"
    existing = read_json(existing_path) if existing_path.exists() else {}
    matrix = dict(existing.get("matrix", {}))
    global_by_stage = {
        row["checkpoint"]: row for row in existing.get("cumulative_global_eval", [])
    }
    for checkpoint_stage in stages:
        checkpoint = root / "checkpoints" / f"{checkpoint_stage}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        model, payload = load_checkpoint_model(checkpoint, {**config, "gradient_checkpointing": False}, device)
        expected_tools = int(config["stage_total_tool_counts"][checkpoint_stage])
        if payload["num_tools"] != expected_tools:
            raise RuntimeError(
                f"{method}/{checkpoint_stage} classifier rows={payload['num_tools']} expected={expected_tools}"
            )
        matrix[checkpoint_stage] = {}
        accumulators = []
        for eval_stage in STAGES[: STAGES.index(checkpoint_stage) + 1]:
            rows = list(iter_jsonl(shared_root(inscl_root) / "data" / f"eval_{eval_stage}.jsonl"))
            result = evaluate_rows(
                model,
                tokenizer,
                rows,
                num_tools=expected_tools,
                device=device,
                batch_size=config["eval_batch_size"],
                max_length=config["max_length"],
                limit=limit,
            )
            accumulators.append(result.pop("_accumulator"))
            matrix[checkpoint_stage][eval_stage] = result
        cumulative = _finalize(_merge_accumulators(accumulators))
        cumulative.update({"candidate_tools": expected_tools, "checkpoint": checkpoint_stage, "method": method})
        global_by_stage[checkpoint_stage] = cumulative
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    global_rows = [global_by_stage[stage] for stage in STAGES if stage in global_by_stage]
    continual = compute_continual_metrics(matrix)
    metrics = {
        "created_at": utc_timestamp(),
        "method": method,
        "model_kind": "neutral_llama_lora_global_classifier",
        "global_candidates": True,
        "task_id_oracle": False,
        "routing_or_boxes": False,
        "matrix": matrix,
        "cumulative_global_eval": global_rows,
        "continual": continual,
    }
    write_json(root / "metrics.json", metrics)
    matrix_rows = []
    for checkpoint_stage, task_results in matrix.items():
        for eval_stage, result in task_results.items():
            matrix_rows.append(
                {"checkpoint": f"{checkpoint_stage}.pt", "eval_task": eval_stage, **{key: result[key] for key in METRICS}, "candidates": result["candidate_tools"], "valid_samples": result["valid_samples"]}
            )
    _write_csv(
        root / "eval_matrix.csv",
        ["checkpoint", "eval_task", *METRICS, "candidates", "valid_samples"],
        matrix_rows,
    )
    _write_csv(
        root / "global_eval.csv",
        ["method", "checkpoint", "candidate_tools", *METRICS, "valid_samples"],
        global_rows,
    )
    continual_rows = []
    for stage, values in continual["stage_average_performance"].items():
        continual_rows.append({"kind": "stage_average", "stage": stage, **values})
    continual_rows.append({"kind": "final_average", "stage": continual["final_stage"], **continual["final_average_performance"]})
    continual_rows.append({"kind": "average_incremental", "stage": "all", **continual["average_incremental_performance"]})
    continual_rows.append({"kind": "forgetting", "stage": continual["final_stage"], **continual["forgetting"]})
    _write_csv(root / "continual_metrics.csv", ["kind", "stage", *METRICS], continual_rows)
    return metrics

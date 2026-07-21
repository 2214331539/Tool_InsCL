import csv
import math
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint import load_checkpoint_model
from .config import STAGES, shared_asset_root
from .metrics import METRICS, compute_continual_metrics
from .model import load_tokenizer
from .trainer import QueryCollator, RetrievalRows
from .utils import ensure_dir, iter_jsonl, utc_timestamp, write_json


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
    count = max(int(accumulator["valid_samples"]), 1)
    return {
        "R@1": 100.0 * accumulator["hit_1"] / count,
        "R@3": 100.0 * accumulator["hit_3"] / count,
        "R@5": 100.0 * accumulator["hit_5"] / count,
        "NDCG@1": 100.0 * accumulator["ndcg_1_sum"] / count,
        "NDCG@3": 100.0 * accumulator["ndcg_3_sum"] / count,
        "NDCG@5": 100.0 * accumulator["ndcg_5_sum"] / count,
        "MRR": 100.0 * accumulator["reciprocal_rank_sum"] / count,
        "valid_samples": int(accumulator["valid_samples"]),
    }


def _merge_accumulators(values):
    merged = _empty_accumulator()
    for value in values:
        for key in merged:
            merged[key] += value[key]
    return merged


def evaluate_rows(model, tokenizer, rows, num_tools, config, device, limit=None):
    if limit is not None:
        rows = rows[: int(limit)]
    loader = DataLoader(
        RetrievalRows(rows),
        batch_size=int(config["eval_batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=QueryCollator(tokenizer, config["max_length"]),
    )
    accumulator = _empty_accumulator()
    top1_counts = Counter()
    model.eval()
    started = time.monotonic()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="classifier-unified global eval", dynamic_ncols=True):
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")
            ):
                logits = model(**inputs)
            if logits.shape[-1] != int(num_tools):
                raise RuntimeError(f"Eval logits={logits.shape[-1]}, expected={num_tools}")
            top5 = torch.topk(logits.float(), k=min(5, num_tools), dim=-1).indices
            gold_scores = logits.float().gather(1, labels[:, None])
            ranks = (logits.float() > gold_scores).sum(dim=1) + 1
            for index in range(labels.shape[0]):
                rank = int(ranks[index].item())
                accumulator["valid_samples"] += 1
                accumulator["reciprocal_rank_sum"] += 1.0 / rank
                top1_counts[int(top5[index, 0].item())] += 1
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
                {"tool_id": tool_id, "count": count, "fraction": count / max(len(rows), 1)}
                for tool_id, count in top1_counts.most_common(10)
            ],
            "_accumulator": accumulator,
        }
    )
    return result


def _write_csv(path, fields, rows):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_all(inscl_root, config, checkpoint_dir, output_dir, device="cuda:0", limit=None):
    checkpoint_dir = Path(checkpoint_dir)
    output_dir = ensure_dir(output_dir)
    tokenizer = load_tokenizer(config["model_path"])
    matrix = {}
    cumulative_rows = []
    for checkpoint_stage in STAGES:
        model, payload = load_checkpoint_model(checkpoint_dir / f"{checkpoint_stage}.pt", config, device)
        expected_tools = int(config["stage_total_tool_counts"][checkpoint_stage])
        if int(payload["num_tools"]) != expected_tools:
            raise RuntimeError("Unified checkpoint rows differ from global candidate count")
        matrix[checkpoint_stage] = {}
        accumulators = []
        for eval_stage in STAGES[: STAGES.index(checkpoint_stage) + 1]:
            rows = list(
                iter_jsonl(shared_asset_root(inscl_root) / "data" / f"eval_{eval_stage}.jsonl")
            )
            result = evaluate_rows(model, tokenizer, rows, expected_tools, config, device, limit)
            accumulators.append(result.pop("_accumulator"))
            matrix[checkpoint_stage][eval_stage] = result
        cumulative = _finalize(_merge_accumulators(accumulators))
        cumulative.update({"checkpoint": checkpoint_stage, "candidate_tools": expected_tools})
        cumulative_rows.append(cumulative)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = {
        "created_at": utc_timestamp(),
        "method": "inscl_classifier_unified_all_trainable",
        "model_kind": "frozen_llama_unified_all_trainable_classifier_last_nonpad",
        "query_pooling": "last_nonpad_token",
        "global_candidates": True,
        "task_id_oracle": False,
        "routing_or_boxes": False,
        "prompt_pool": False,
        "lora": False,
        "split_classifier": False,
        "all_classifier_rows_trainable": True,
        "matrix": matrix,
        "cumulative_global_eval": cumulative_rows,
        "continual": compute_continual_metrics(matrix, STAGES),
    }
    write_json(Path(output_dir) / "metrics.json", metrics)
    matrix_rows = []
    for checkpoint_stage, task_results in matrix.items():
        for eval_stage, result in task_results.items():
            matrix_rows.append(
                {
                    "checkpoint": f"{checkpoint_stage}.pt",
                    "eval_task": eval_stage,
                    **{metric: result[metric] for metric in METRICS},
                    "candidates": result["candidate_tools"],
                    "valid_samples": result["valid_samples"],
                }
            )
    _write_csv(
        Path(output_dir) / "eval_matrix.csv",
        ["checkpoint", "eval_task", *METRICS, "candidates", "valid_samples"],
        matrix_rows,
    )
    return metrics


def print_report(metrics):
    print("\ncheckpoint | eval_task | R@1 | R@3 | R@5 | NDCG@1 | NDCG@3 | NDCG@5 | MRR")
    print("-----------+-----------+-----+-----+-----+--------+--------+--------+----")
    for checkpoint, task_results in metrics["matrix"].items():
        for task, result in task_results.items():
            values = " | ".join(f"{result[metric]:.2f}" for metric in METRICS)
            print(f"{checkpoint + '.pt':10s} | {task:9s} | {values}")

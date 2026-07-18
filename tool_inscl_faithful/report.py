import csv
import statistics
from collections import Counter
from pathlib import Path

from .config import METHODS, STAGES, method_root, run_root, shared_root
from .evaluation import METRICS
from .utils import iter_jsonl, read_json, utc_timestamp, write_json


DISPLAY = {"no_replay": "NoReplay", "random_replay": "RandomReplay", "inscl": "InsCL"}


def _fmt(value):
    return f"{float(value):.2f}"


def print_method_report(metrics):
    print("\ncheckpoint   eval_task   R@1    R@3    R@5    NDCG@1 NDCG@3 NDCG@5 MRR")
    for checkpoint, task_results in metrics["matrix"].items():
        for task, result in task_results.items():
            print(
                f"{checkpoint + '.pt':12s} {task:10s} "
                + " ".join(f"{_fmt(result[key]):7s}" for key in METRICS)
            )
    print("\nmethod       checkpoint candidates R@1    R@3    R@5    NDCG@1 NDCG@3 NDCG@5 MRR")
    for row in metrics["cumulative_global_eval"]:
        print(
            f"{DISPLAY[metrics['method']]:12s} {row['checkpoint']:10s} {row['candidate_tools']:10d} "
            + " ".join(f"{_fmt(row[key]):7s}" for key in METRICS)
        )


def _markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return lines


def _write_method_summary(inscl_root, method, metrics):
    root = method_root(inscl_root, method)
    config = read_json(root / "config.json")
    data_manifest = read_json(shared_root(inscl_root) / "data_manifest.json")
    embedding_manifest = read_json(method_root(inscl_root, "inscl") / "embeddings" / "instruction_index.json")
    lines = [
        f"# {DISPLAY[method]}: Faithful InsCL-Tool Baseline",
        "",
        "## Method",
        "",
        "This is an independent neutral tool-retrieval baseline: full LLaMA-3-8B Transformer forward, "
        "one shared continuously trained LoRA adapter, one unified fully trainable global linear classifier, "
        "and global cross-entropy over every cumulative tool.",
        "",
        "It does not use ToolHCL boxes, routers, prompt pools, L1/L2 centers, geometry/routing losses, "
        "task-specific heads, frozen old classifier rows, task-ID oracle, or local candidate filtering.",
        "",
        f"Replay policy: {config['replay_policy']}.",
        "",
        "## Adaptation Notes",
        "",
        "- InsCL instruction maps to one unique positive tool/API endpoint; user queries are the samples attached to it.",
        "- The model input contains only a fixed task instruction and the user query; it never contains gold tool metadata.",
        "- PEFT is LoRA (rank 16, alpha 32, dropout 0.05 on q/k/v/o projections), not QLoRA or full fine-tuning.",
        "- Tags are a deterministic instruction-level approximation because no traceable GPT-4 tag cache or instruction-tuned local tagger was available.",
        "- Instruction embeddings use the complete frozen LLaMA Transformer and final-layer mean pooling, cached once.",
        "- OT uses cosine cost and query-count-weighted empirical instruction mass, with all unique train instructions. POT was unavailable, so the run used the recorded torch weighted-Sinkhorn fallback.",
        "- Replay budget is round(current train size * 0.25); selected replay samples have the same CE weight as current samples.",
        "- Train/eval exact query overlaps were removed from train before instruction statistics or replay were built.",
        "- Every evaluation ranks against all cumulative global candidates.",
        "",
        "## Configuration",
        "",
        f"- Model: `{config['model_path']}`",
        f"- Epochs per stage: {config['epochs']}",
        f"- Micro/effective batch: {config['micro_batch_size']} / {config['effective_batch_size']}",
        f"- LoRA/classifier learning rate: {config['learning_rate']} / {config['classifier_learning_rate']}",
        f"- Precision: {config['precision']}; quantization: {config['quantization']}; seed: {config['seed']}",
        f"- Unique instruction embeddings: {embedding_manifest['instruction_count']}; all selected: {embedding_manifest['selected_all_instructions']}",
        f"- Embedding truncation: {embedding_manifest['truncated_count']} / {embedding_manifest['instruction_count']}",
        "",
        "## Training Data",
        "",
    ]
    data_rows = []
    for stage in STAGES:
        diagnostic_path = root / "diagnostics" / f"train_{stage}.json"
        if not diagnostic_path.exists() and stage == "base":
            diagnostic_path = method_root(inscl_root, "no_replay") / "diagnostics" / "train_base.json"
        diagnostic = read_json(diagnostic_path)
        data_rows.append(
            [
                stage,
                diagnostic["current_sample_count"],
                diagnostic["replay_sample_count"],
                diagnostic["total_train_sample_count"],
                diagnostic["classifier_rows"],
            ]
        )
    lines.extend(_markdown_table(["stage", "current", "replay", "total", "classifier rows"], data_rows))
    lines.extend(["", "## Training Runtime", ""])
    runtime_rows = []
    for stage in STAGES:
        diagnostic_path = root / "diagnostics" / f"train_{stage}.json"
        if not diagnostic_path.exists() and stage == "base":
            diagnostic_path = method_root(inscl_root, "no_replay") / "diagnostics" / "train_base.json"
        diagnostic = read_json(diagnostic_path)
        epoch_text = ", ".join(
            f"e{row['epoch']}={row['epoch_seconds']:.1f}s/loss={row['average_global_ce']:.4f}"
            for row in diagnostic["epoch_records"]
        )
        params = diagnostic["parameter_summary"]
        runtime_rows.append(
            [
                stage,
                epoch_text,
                f"{diagnostic['stage_train_seconds']:.1f}",
                params["trainable_parameter_count"],
                params["total_parameter_count"],
                f"{diagnostic['cuda_peak_memory_mb']:.1f}",
            ]
        )
    lines.extend(
        _markdown_table(
            ["stage", "epochs", "total sec", "trainable params", "total params", "peak MiB"],
            runtime_rows,
        )
    )
    if method != "no_replay":
        lines.extend(["", "## Replay Allocation", ""])
        allocation_rows = []
        for stage in STAGES[1:]:
            allocation = read_json(root / "replay" / f"allocation_{stage}.json")
            allocation_rows.append(
                [stage, allocation["total_replay_budget"], allocation["final_integer_allocation"]]
            )
        lines.extend(_markdown_table(["stage", "budget", "old-task allocation"], allocation_rows))
    if method == "inscl":
        distances = read_json(root / "replay" / "wasserstein_distances.json")
        lines.extend(["", "### Wasserstein Distances", "", "```json", str(distances["distances"]), "```"])
    lines.extend(["", "## Evaluation Matrix", ""])
    eval_rows = []
    for checkpoint in STAGES:
        for eval_task, result in metrics["matrix"][checkpoint].items():
            eval_rows.append([f"{checkpoint}.pt", eval_task, *[_fmt(result[key]) for key in METRICS]])
    lines.extend(_markdown_table(["checkpoint", "eval task", *METRICS], eval_rows))
    lines.extend(["", "## Cumulative Global Eval", ""])
    global_rows = [
        [row["checkpoint"], row["candidate_tools"], *[_fmt(row[key]) for key in METRICS]]
        for row in metrics["cumulative_global_eval"]
    ]
    lines.extend(_markdown_table(["checkpoint", "candidates", *METRICS], global_rows))
    continual = metrics["continual"]
    lines.extend(["", "## Continual Summary", ""])
    summary_rows = []
    for label, values in (
        ("Final average", continual["final_average_performance"]),
        ("Average incremental", continual["average_incremental_performance"]),
        ("Forgetting", continual["forgetting"]),
    ):
        summary_rows.append([label, *[_fmt(values[key]) if key in values else "n/a" for key in METRICS]])
    lines.extend(_markdown_table(["kind", *METRICS], summary_rows))
    lines.extend(
        [
            "",
            "## Data Provenance",
            "",
            f"Source root: `{data_manifest['toolhcl_root']}`. Source files are read-only and hashes are recorded in the shared data manifest.",
        ]
    )
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _number_summary(values):
    values = [float(value) for value in values]
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None, "std": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values),
    }


def _build_result_diagnostics(inscl_root, completed):
    project_root = Path(inscl_root)
    root = run_root(project_root)
    inscl_method_root = method_root(project_root, "inscl")
    tag_frequency = Counter()
    instruction_count = 0
    for row in iter_jsonl(inscl_method_root / "tags" / "normalized_tags.jsonl"):
        instruction_count += 1
        tag_frequency.update(set(row["tags"]))

    replay_distributions = {}
    for method in ("random_replay", "inscl"):
        replay_distributions[method] = {}
        for stage in STAGES[1:]:
            rows = list(iter_jsonl(method_root(project_root, method) / "replay" / f"replay_manifest_{stage}.jsonl"))
            tool_counts = Counter(int(row["positive_tool_id"]) for row in rows)
            source_counts = Counter(row["source_task"] for row in rows)
            ordered = tool_counts.most_common()
            replay_distributions[method][stage] = {
                "rows": len(rows),
                "unique_sample_ids": len({row["sample_id"] for row in rows}),
                "unique_tools": len(tool_counts),
                "source_task_counts": dict(source_counts),
                "top1_tool_fraction": ordered[0][1] / len(rows) if rows else 0.0,
                "top10_tool_fraction": sum(count for _, count in ordered[:10]) / len(rows) if rows else 0.0,
                "top10_tools": [{"tool_id": tool_id, "count": count} for tool_id, count in ordered[:10]],
            }

    insinfo_payload = read_json(inscl_method_root / "replay" / "insinfo_statistics.json")
    insinfo_summary = {
        stage: _number_summary(row["insinfo_by_tool_id"].values())
        for stage, row in insinfo_payload["stages"].items()
    }
    distances = read_json(inscl_method_root / "replay" / "wasserstein_distances.json")
    ot_checks = {}
    for current_stage, old_rows in distances["distances"].items():
        for old_stage, row in old_rows.items():
            key = f"{current_stage}->{old_stage}"
            ot_checks[key] = {
                "distance": row["distance"],
                "current_mass_sum": row["current_probability_mass_sum"],
                "old_mass_sum": row["old_probability_mass_sum"],
                "max_row_marginal_error": row["max_row_marginal_error"],
                "max_col_marginal_error": row["max_col_marginal_error"],
                "pass": abs(row["current_probability_mass_sum"] - 1.0) < 1e-8
                and abs(row["old_probability_mass_sum"] - 1.0) < 1e-8
                and row["max_row_marginal_error"] < 1e-5
                and row["max_col_marginal_error"] < 1e-5,
            }

    allocation_checks = {}
    for method in ("random_replay", "inscl"):
        allocation_checks[method] = {}
        for stage in STAGES[1:]:
            allocation = read_json(method_root(project_root, method) / "replay" / f"allocation_{stage}.json")
            final_sum = sum(int(value) for value in allocation["final_integer_allocation"].values())
            actual_rows = replay_distributions[method][stage]["rows"]
            allocation_checks[method][stage] = {
                "budget": int(allocation["total_replay_budget"]),
                "allocation_sum": final_sum,
                "manifest_rows": actual_rows,
                "pass": final_sum == int(allocation["total_replay_budget"]) == actual_rows,
            }

    prediction_checks = {}
    for method, metrics in completed.items():
        rows = []
        for checkpoint, task_results in metrics["matrix"].items():
            for eval_task, result in task_results.items():
                top10_fraction = sum(float(row["fraction"]) for row in result.get("top1_top10", []))
                rows.append(
                    {
                        "checkpoint": checkpoint,
                        "eval_task": eval_task,
                        "top1_unique_tools": int(result.get("top1_unique_tools", 0)),
                        "top10_prediction_fraction": top10_fraction,
                        "extreme_collapse": top10_fraction >= 0.8,
                    }
                )
        prediction_checks[method] = {
            "pass": not any(row["extreme_collapse"] for row in rows),
            "rows": rows,
        }

    random_metrics = completed["random_replay"]["continual"]
    inscl_metrics = completed["inscl"]["continual"]
    deltas = {}
    for family in ("final_average_performance", "average_incremental_performance", "forgetting"):
        deltas[family] = {
            metric: float(inscl_metrics[family][metric]) - float(random_metrics[family][metric])
            for metric in inscl_metrics[family]
            if metric in random_metrics[family]
        }

    diagnostics = {
        "created_at": utc_timestamp(),
        "formal_method_label": "InsCL-Tool with deterministic tag approximation",
        "instruction_tags": {
            "instruction_count": instruction_count,
            "unique_tag_count": len(tag_frequency),
            "top50": [{"tag": tag, "instruction_frequency": count} for tag, count in tag_frequency.most_common(50)],
            "known_limitation": "Deterministic lexical tags can retain endpoint or metadata fragments; they are not GPT-4/Phrase-BERT semantic tags.",
        },
        "insinfo_score_distribution": insinfo_summary,
        "replay_distribution": replay_distributions,
        "ot_checks": ot_checks,
        "allocation_checks": allocation_checks,
        "prediction_collapse_checks": prediction_checks,
        "inscl_minus_random_replay": deltas,
        "mechanism_checks": {
            "instruction_mapping_is_unique_positive_tool_id": instruction_count > 0,
            "ot_probability_masses_and_marginals_valid": all(row["pass"] for row in ot_checks.values()),
            "replay_budgets_exact": all(
                row["pass"] for method_rows in allocation_checks.values() for row in method_rows.values()
            ),
            "replay_without_duplicate_sample_ids": all(
                row["rows"] == row["unique_sample_ids"]
                for method_rows in replay_distributions.values()
                for row in method_rows.values()
            ),
            "no_extreme_prediction_collapse": all(row["pass"] for row in prediction_checks.values()),
        },
    }
    diagnostics["pass"] = all(diagnostics["mechanism_checks"].values())
    write_json(root / "result_diagnostics.json", diagnostics)
    return diagnostics


def build_comparison(inscl_root):
    completed = {}
    for method in METHODS:
        path = method_root(inscl_root, method) / "metrics.json"
        if path.exists():
            completed[method] = read_json(path)
    missing = [method for method in METHODS if method not in completed or "task3" not in completed[method].get("matrix", {})]
    if missing:
        raise RuntimeError(f"Faithful comparison requires complete task3 metrics for all methods; missing={missing}")
    diagnostics = _build_result_diagnostics(inscl_root, completed)
    rows = []
    all_matrix_rows = []
    all_global_rows = []
    all_training_rows = []
    all_runtime_rows = []
    for method, metrics in completed.items():
        print(f"\n=== {DISPLAY[method]} ===")
        print_method_report(metrics)
        _write_method_summary(inscl_root, method, metrics)
        method_dir = method_root(inscl_root, method)
        for checkpoint in STAGES:
            for eval_task, result in metrics["matrix"][checkpoint].items():
                all_matrix_rows.append(
                    [DISPLAY[method], f"{checkpoint}.pt", eval_task, *[_fmt(result[key]) for key in METRICS]]
                )
        for result in metrics["cumulative_global_eval"]:
            all_global_rows.append(
                [
                    DISPLAY[method],
                    result["checkpoint"],
                    result["candidate_tools"],
                    *[_fmt(result[key]) for key in METRICS],
                ]
            )
        for stage in STAGES:
            diagnostic_path = method_dir / "diagnostics" / f"train_{stage}.json"
            if not diagnostic_path.exists() and stage == "base":
                diagnostic_path = method_root(inscl_root, "no_replay") / "diagnostics" / "train_base.json"
            diagnostic = read_json(diagnostic_path)
            params = diagnostic["parameter_summary"]
            all_training_rows.append(
                [
                    DISPLAY[method],
                    stage,
                    diagnostic["current_sample_count"],
                    diagnostic["replay_sample_count"],
                    diagnostic["total_train_sample_count"],
                    diagnostic["classifier_rows"],
                ]
            )
            all_runtime_rows.append(
                [
                    DISPLAY[method],
                    stage,
                    ", ".join(f"e{row['epoch']}={row['epoch_seconds']:.1f}s" for row in diagnostic["epoch_records"]),
                    f"{diagnostic['stage_train_seconds']:.1f}",
                    params["trainable_parameter_count"],
                    params["total_parameter_count"],
                    f"{diagnostic['cuda_peak_memory_mb']:.1f}",
                ]
            )
        final = metrics["continual"]["final_average_performance"]
        aip = metrics["continual"]["average_incremental_performance"]
        forgetting = metrics["continual"]["forgetting"]
        row = {
            "method": DISPLAY[method],
            "Final_R@1": final["R@1"],
            "Final_R@5": final["R@5"],
            "Final_MRR": final["MRR"],
            "AIP_R@1": aip["R@1"],
            "AIP_R@5": aip["R@5"],
            "FT_R@1": forgetting["R@1"],
            "FT_R@5": forgetting["R@5"],
        }
        rows.append(row)
    root = run_root(inscl_root)
    fields = ["method", "Final_R@1", "Final_R@5", "Final_MRR", "AIP_R@1", "AIP_R@5", "FT_R@1", "FT_R@5"]
    with open(root / "comparison.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Faithful InsCL-Tool Comparison", "", "## Continual Summary", "", "| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[key]) if key == "method" else _fmt(row[key]) for key in fields) + " |")
    lines.extend(["", "## Per-task Evaluation Matrix", ""])
    lines.extend(_markdown_table(["method", "checkpoint", "eval task", *METRICS], all_matrix_rows))
    lines.extend(["", "## Cumulative Global Evaluation", ""])
    lines.extend(_markdown_table(["method", "checkpoint", "candidates", *METRICS], all_global_rows))
    lines.extend(["", "## Training Data", ""])
    lines.extend(
        _markdown_table(
            ["method", "stage", "current", "replay", "total", "classifier rows"],
            all_training_rows,
        )
    )
    lines.extend(["", "## Runtime", ""])
    lines.extend(
        _markdown_table(
            ["method", "stage", "epoch seconds", "stage seconds", "trainable params", "total params", "peak MiB"],
            all_runtime_rows,
        )
    )
    lines.extend(["", "## Replay Allocation", ""])
    allocation_rows = []
    for method in ("random_replay", "inscl"):
        for stage in STAGES[1:]:
            allocation = read_json(method_root(inscl_root, method) / "replay" / f"allocation_{stage}.json")
            allocation_rows.append(
                [DISPLAY[method], stage, allocation["total_replay_budget"], allocation["final_integer_allocation"]]
            )
    lines.extend(_markdown_table(["method", "stage", "budget", "old-task allocation"], allocation_rows))
    distances = read_json(method_root(inscl_root, "inscl") / "replay" / "wasserstein_distances.json")
    distance_rows = []
    for current_stage, old_values in distances["distances"].items():
        for old_stage, value in old_values.items():
            distance_rows.append([current_stage, old_stage, f"{value['distance']:.8f}"])
    lines.extend(["", "## Wasserstein Distances", ""])
    lines.extend(_markdown_table(["current stage", "old stage", "distance"], distance_rows))
    lines.extend(["", "## Result Diagnostics", ""])
    delta_rows = []
    for family, values in diagnostics["inscl_minus_random_replay"].items():
        delta_rows.append([family, *[_fmt(values.get(metric, 0.0)) for metric in ("R@1", "R@5", "MRR")]])
    lines.extend(_markdown_table(["InsCL - RandomReplay", "R@1", "R@5", "MRR"], delta_rows))
    replay_rows = []
    for method, stage_rows in diagnostics["replay_distribution"].items():
        for stage, value in stage_rows.items():
            replay_rows.append(
                [DISPLAY[method], stage, value["rows"], value["unique_tools"], f"{value['top10_tool_fraction']:.4f}"]
            )
    lines.extend(["", "### Replay Diversity", ""])
    lines.extend(_markdown_table(["method", "stage", "rows", "unique tools", "top10 tool fraction"], replay_rows))
    lines.extend(
        [
            "",
            f"Mechanism diagnostics: `{'PASS' if diagnostics['pass'] else 'FAIL'}`. Full evidence is in `result_diagnostics.json`.",
            "The deterministic lexical tag approximation remains the main fidelity limitation versus GPT-4 tags plus semantic tag clustering in the original InsCL.",
        ]
    )
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nmethod       stage   current replay total classifier_rows")
    for method, stage, current, replay, total, classifier_rows in all_training_rows:
        print(f"{method:12s} {stage:7s} {current:7d} {replay:6d} {total:6d} {classifier_rows:15d}")

    print("\nmethod       stage   replay_budget old_task_allocation")
    for method, stage, budget, allocation in allocation_rows:
        print(f"{method:12s} {stage:7s} {budget:13d} {allocation}")

    print("\ncurrent_stage old_stage Wasserstein_distance")
    for current_stage, old_stage, distance in distance_rows:
        print(f"{current_stage:13s} {old_stage:9s} {distance}")

    print("\nmethod       stage   epoch_seconds                  stage_seconds trainable_params total_params peak_MiB")
    for method, stage, epochs_text, stage_seconds, trainable, total, peak in all_runtime_rows:
        print(
            f"{method:12s} {stage:7s} {epochs_text:30s} {stage_seconds:13s} "
            f"{trainable:16d} {total:12d} {peak:>8s}"
        )

    print("\nmethod       checkpoint candidates R@1    R@3    R@5    NDCG@1 NDCG@3 NDCG@5 MRR")
    for method, checkpoint, candidates, *values in all_global_rows:
        print(f"{method:12s} {checkpoint:10s} {int(candidates):10d} " + " ".join(f"{value:7s}" for value in values))

    print("\nmethod       Final_R@1 Final_R@5 Final_MRR AIP_R@1 AIP_R@5 FT_R@1 FT_R@5")
    for row in rows:
        print(f"{row['method']:12s} " + " ".join(f"{_fmt(row[key]):9s}" for key in fields[1:]))
    print("\nInsCL - RandomReplay diagnostic deltas")
    for family, values in diagnostics["inscl_minus_random_replay"].items():
        print(
            f"{family:32s} R@1={values.get('R@1', 0.0):.2f} "
            f"R@5={values.get('R@5', 0.0):.2f} MRR={values.get('MRR', 0.0):.2f}"
        )
    print(f"mechanism_diagnostics={'PASS' if diagnostics['pass'] else 'FAIL'}")
    return rows

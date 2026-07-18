import ast
import importlib.util
import json
import os
import subprocess
from pathlib import Path

from .checkpoint import inspect_checkpoint
from .config import METHODS, STAGES, method_root, run_root, shared_root
from .replay import _build_inscl_manifest, _build_random_manifest, _rows_by_stage_and_tool, _tags
from .utils import canonical_json_hash, iter_jsonl, read_json, sha256_file, utc_timestamp, write_json


FORBIDDEN = (
    "DualStreamRouter",
    "prompt_pool",
    "l2_centers",
    "l1_centers",
    "m_global",
    "geometry_loss",
    "routing_loss",
    "models.router",
    "models.llm_caller",
)


def source_independence(package_dir):
    findings = []
    imports = []
    for path in sorted(Path(package_dir).glob("*.py")):
        if path.name == "audit.py":
            continue
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        for token in FORBIDDEN:
            if token in text:
                findings.append({"file": str(path), "token": token})
    return {"pass": not findings, "forbidden_findings": findings, "imports": sorted(set(imports))}


def _artifact_completeness(inscl_root):
    root = run_root(inscl_root)
    required = [
        root / "comparison.csv",
        root / "comparison.md",
        root / "result_diagnostics.json",
        root / "implementation_audit.md",
        root / "git_diff.patch",
        root / "reproduce_commands.sh",
        shared_root(inscl_root) / "common_config.json",
        shared_root(inscl_root) / "data_manifest.json",
        shared_root(inscl_root) / "initial_state.pt",
        shared_root(inscl_root) / "training_benchmark.json",
    ]
    for method in METHODS:
        method_dir = method_root(inscl_root, method)
        required.extend(
            [
                method_dir / "config.json",
                method_dir / "train.log",
                method_dir / "metrics.json",
                method_dir / "eval_matrix.csv",
                method_dir / "global_eval.csv",
                method_dir / "continual_metrics.csv",
                method_dir / "summary.md",
            ]
        )
        for stage in STAGES:
            required.extend(
                [
                    method_dir / "checkpoints" / f"{stage}.pt",
                    method_dir / "checkpoints" / f"{stage}_best.pt",
                ]
            )

    inscl = method_root(inscl_root, "inscl")
    required.extend(
        [
            inscl / "instructions" / "tool_instructions.jsonl",
            inscl / "tags" / "instruction_tags.jsonl",
            inscl / "tags" / "normalized_tags.jsonl",
            inscl / "tags" / "tag_cluster_map.json",
            inscl / "embeddings" / "instruction_embeddings.pt",
            inscl / "embeddings" / "instruction_index.json",
            inscl / "replay" / "wasserstein_distances.json",
            inscl / "replay" / "insinfo_statistics.json",
            inscl / "replay" / "reproducibility_repair.json",
        ]
    )
    for stage in STAGES:
        required.append(inscl / "replay" / f"allocation_{stage}.json")
    for stage in STAGES[1:]:
        required.append(inscl / "replay" / f"replay_manifest_{stage}.jsonl")

    missing = [str(path) for path in required if not path.exists()]
    empty = [str(path) for path in required if path.exists() and path.stat().st_size == 0]
    smoke_root = Path(inscl_root) / "tool_inscl_smoke_faithful"
    smoke_reports = {
        "unit_smoke": smoke_root / "smoke" / "smoke_report.json",
        "real_pipeline_smoke": smoke_root / "smoke_pipeline" / "smoke_pipeline_report.json",
    }
    smoke = {}
    for name, path in smoke_reports.items():
        payload = read_json(path) if path.exists() else {}
        smoke[name] = {
            "path": str(path),
            "exists": path.exists(),
            "pass": payload.get("pass") is True,
        }
    return {
        "pass": not missing and not empty and all(row["pass"] for row in smoke.values()),
        "required_file_count": len(required),
        "missing": missing,
        "empty": empty,
        "smoke_reports": smoke,
    }


def run_audit(inscl_root):
    root = run_root(inscl_root)
    shared = shared_root(inscl_root)
    package_dir = Path(inscl_root) / "tool_inscl_faithful"
    checks = {}
    checks["model_independence"] = source_independence(package_dir)

    pot_available = importlib.util.find_spec("ot") is not None
    sentence_transformers_available = importlib.util.find_spec("sentence_transformers") is not None
    minilm_cache = Path(
        "/home/PTF/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
    )
    minilm_weight_files = []
    if minilm_cache.exists():
        for pattern in ("**/model.safetensors", "**/pytorch_model.bin"):
            minilm_weight_files.extend(str(path) for path in minilm_cache.glob(pattern))
    checks["environment_fallbacks"] = {
        "pot_available": pot_available,
        "wasserstein_backend": "POT" if pot_available else "torch_weighted_sinkhorn_fallback",
        "sentence_transformers_package_available": sentence_transformers_available,
        "complete_local_minilm_checkpoint_available": bool(minilm_weight_files),
        "local_minilm_weight_files": sorted(set(minilm_weight_files)),
        "tagger": "deterministic_instruction_approximation",
    }

    method_configs = {}
    for method in METHODS:
        config_path = method_root(inscl_root, method) / "config.json"
        if config_path.exists():
            method_configs[method] = read_json(config_path)
    core_hashes = {
        method: payload.get("shared_core_config_hash") for method, payload in method_configs.items()
    }
    replay_policies = {
        method: payload.get("replay_policy") for method, payload in method_configs.items()
    }
    checks["method_configuration_fairness"] = {
        "pass": len(method_configs) == len(METHODS)
        and len(set(core_hashes.values())) == 1
        and None not in core_hashes.values()
        and len(set(replay_policies.values())) == len(METHODS),
        "shared_core_config_hashes": core_hashes,
        "replay_policies": replay_policies,
    }

    data_manifest_path = shared / "data_manifest.json"
    if data_manifest_path.exists():
        manifest = read_json(data_manifest_path)
        leakage = manifest["train_eval_leakage"]
        checks["data_leakage"] = {
            "pass": leakage["residual_query_hash_overlap"] == 0,
            "exclude_eval_query_overlap": manifest["exclude_eval_query_overlap"],
            "evidence": leakage,
            "source_hashes_recorded": True,
        }
    else:
        checks["data_leakage"] = {"pass": False, "status": "missing data_manifest.json"}

    instruction_path = method_root(inscl_root, "inscl") / "instructions" / "tool_instructions.jsonl"
    tag_path = method_root(inscl_root, "inscl") / "tags" / "normalized_tags.jsonl"
    if instruction_path.exists() and tag_path.exists():
        instructions = list(iter_jsonl(instruction_path))
        tags = list(iter_jsonl(tag_path))
        checks["instruction_mapping"] = {
            "pass": len(instructions) == len(tags)
            and len({row["positive_tool_id"] for row in instructions}) == len(instructions),
            "instruction_count": len(instructions),
            "tag_count": len(tags),
            "unit": "unique positive_tool_id",
        }
    else:
        checks["instruction_mapping"] = {"pass": False, "status": "instruction/tag cache missing"}

    fairness_path = method_root(inscl_root, "inscl") / "replay" / "replay_fairness.json"
    if fairness_path.exists():
        fairness = read_json(fairness_path)
        checks["replay_fairness"] = {
            "pass": all(row["equal"] for row in fairness.values()),
            "evidence": fairness,
        }
    else:
        checks["replay_fairness"] = {"pass": False, "status": "replay assets not built"}

    train_sample_ids = {}
    eval_query_hashes = set()
    for stage in STAGES:
        train_sample_ids[stage] = {
            row["sample_id"] for row in iter_jsonl(shared / "data" / f"train_{stage}.jsonl")
        }
        eval_query_hashes.update(
            row["query_hash"] for row in iter_jsonl(shared / "data" / f"eval_{stage}.jsonl")
        )
    replay_integrity = {}
    for method in ("random_replay", "inscl"):
        method_rows = {}
        for stage_index, stage in enumerate(STAGES[1:], start=1):
            replay_path = method_root(inscl_root, method) / "replay" / f"replay_manifest_{stage}.jsonl"
            rows = list(iter_jsonl(replay_path)) if replay_path.exists() else []
            valid_old_sources = set(STAGES[:stage_index])
            ids = [row["sample_id"] for row in rows]
            old_train_membership = all(
                row["source_task"] in valid_old_sources
                and row["sample_id"] in train_sample_ids[row["source_task"]]
                for row in rows
            )
            method_rows[stage] = {
                "pass": bool(rows)
                and len(ids) == len(set(ids))
                and old_train_membership
                and not any(row["query_hash"] in eval_query_hashes for row in rows),
                "rows": len(rows),
                "unique_sample_ids": len(set(ids)),
                "all_rows_from_old_train": old_train_membership,
                "eval_query_overlap": sum(row["query_hash"] in eval_query_hashes for row in rows),
                "file_sha256": sha256_file(replay_path) if replay_path.exists() else None,
            }
        replay_integrity[method] = method_rows
    checks["replay_integrity"] = replay_integrity

    replay_reproducibility = {}
    if fairness_path.exists():
        stage_rows = _rows_by_stage_and_tool(inscl_root)
        tags_by_tool = _tags(inscl_root)
        seed = int(read_json(method_root(inscl_root, "inscl") / "config.json")["seed"])
        for stage_index, stage in enumerate(STAGES[1:], start=1):
            old_tasks = list(STAGES[:stage_index])
            random_allocation = read_json(
                method_root(inscl_root, "random_replay") / "replay" / f"allocation_{stage}.json"
            )
            budget = int(random_allocation["total_replay_budget"])
            random_expected = list(
                iter_jsonl(
                    method_root(inscl_root, "random_replay")
                    / "replay"
                    / f"replay_manifest_{stage}.jsonl"
                )
            )
            random_rebuilt, _ = _build_random_manifest(
                stage, old_tasks, stage_rows, budget, seed
            )
            inscl_allocation = read_json(
                method_root(inscl_root, "inscl") / "replay" / f"allocation_{stage}.json"
            )["final_integer_allocation"]
            inscl_expected = list(
                iter_jsonl(
                    method_root(inscl_root, "inscl")
                    / "replay"
                    / f"replay_manifest_{stage}.jsonl"
                )
            )
            inscl_rebuilt, _ = _build_inscl_manifest(
                stage, old_tasks, stage_rows, inscl_allocation, tags_by_tool, seed
            )
            random_expected_hash = canonical_json_hash(random_expected)
            random_rebuilt_hash = canonical_json_hash(random_rebuilt)
            inscl_expected_hash = canonical_json_hash(inscl_expected)
            inscl_rebuilt_hash = canonical_json_hash(inscl_rebuilt)
            replay_reproducibility[stage] = {
                "pass": random_expected_hash == random_rebuilt_hash
                and inscl_expected_hash == inscl_rebuilt_hash,
                "random_manifest_hash": random_expected_hash,
                "random_rebuilt_hash": random_rebuilt_hash,
                "inscl_manifest_hash": inscl_expected_hash,
                "inscl_rebuilt_hash": inscl_rebuilt_hash,
                "seed": seed,
            }
    checks["replay_reproducibility"] = replay_reproducibility

    instruction_insinfo = {}
    for stage in STAGES[1:]:
        path = method_root(inscl_root, "inscl") / "replay" / f"replay_manifest_{stage}.jsonl"
        values_by_tool = {}
        for row in iter_jsonl(path):
            values_by_tool.setdefault(int(row["positive_tool_id"]), set()).add(
                float(row["instruction_insinfo"])
            )
        inconsistent = [tool_id for tool_id, values in values_by_tool.items() if len(values) != 1]
        instruction_insinfo[stage] = {
            "pass": not inconsistent,
            "replayed_unique_instructions": len(values_by_tool),
            "inconsistent_tool_ids": inconsistent[:20],
        }
    checks["instruction_level_insinfo"] = instruction_insinfo

    checkpoint_checks = {}
    for method in METHODS:
        method_checks = {}
        previous_total = None
        previous_checksum = None
        for stage in STAGES:
            path = method_root(inscl_root, method) / "checkpoints" / f"{stage}.pt"
            if not path.exists():
                method_checks[stage] = {"pass": False, "status": "missing"}
                continue
            payload = inspect_checkpoint(path)
            current_total = int(payload["num_tools"])
            expected = (
                read_json(data_manifest_path)["stage_total_tool_counts"][stage]
                if data_manifest_path.exists()
                else None
            )
            trainability = payload["metadata"].get("old_classifier_trainability_check", {})
            expansion = payload["metadata"].get("expansion", {})
            expansion_ok = (
                int(expansion.get("old_num_tools", -1)) == (0 if stage == "base" else previous_total)
                and int(expansion.get("total_num_tools", -1)) == current_total
            )
            inherited_checksum_ok = (
                stage == "base"
                or expansion.get("old_rows_checksum_before") == previous_checksum
            )
            method_checks[stage] = {
                "pass": current_total == expected
                and expansion_ok
                and inherited_checksum_ok
                and payload["tool_id_order"] == list(range(current_total))
                and (stage == "base" or trainability.get("old_rows_changed") is True),
                "classifier_rows": current_total,
                "expected_rows": expected,
                "previous_total": previous_total,
                "expansion": expansion,
                "expansion_rows_valid": expansion_ok,
                "inherited_classifier_checksum_valid": inherited_checksum_ok,
                "old_rows_changed": trainability.get("old_rows_changed") if stage != "base" else None,
                "global_order": payload["tool_id_order"] == list(range(current_total)),
            }
            previous_total = current_total
            previous_checksum = payload["classifier_weight_checksum"]
        checkpoint_checks[method] = method_checks
    checks["checkpoint_inheritance_and_old_row_trainability"] = checkpoint_checks

    base_checkpoint_hashes = {}
    for method in METHODS:
        path = method_root(inscl_root, method) / "checkpoints" / "base.pt"
        if path.exists():
            base_checkpoint_hashes[method] = sha256_file(path)
    checks["shared_base_checkpoint"] = {
        "pass": len(base_checkpoint_hashes) == len(METHODS)
        and len(set(base_checkpoint_hashes.values())) == 1,
        "sha256_by_method": base_checkpoint_hashes,
        "reason": "Base has no replay, so all methods must inherit the exact same trained base checkpoint.",
    }

    metrics_checks = {}
    prediction_diversity = {}
    for method in METHODS:
        path = method_root(inscl_root, method) / "metrics.json"
        if not path.exists():
            metrics_checks[method] = {"pass": False, "status": "missing"}
            prediction_diversity[method] = {"pass": False, "status": "missing"}
            continue
        metrics = read_json(path)
        rows = metrics.get("cumulative_global_eval", [])
        expected_totals = read_json(data_manifest_path)["stage_total_tool_counts"]
        evaluated_stages = [row["checkpoint"] for row in rows]
        matrix = metrics.get("matrix", {})
        matrix_complete = all(
            set(matrix.get(stage, {})) == set(STAGES[: STAGES.index(stage) + 1]) for stage in STAGES
        )
        metrics_checks[method] = {
            "pass": evaluated_stages == list(STAGES)
            and matrix_complete
            and all(row["candidate_tools"] == expected_totals[row["checkpoint"]] for row in rows),
            "evaluated_stages": evaluated_stages,
            "candidate_counts": {row["checkpoint"]: row["candidate_tools"] for row in rows},
            "matrix_complete": matrix_complete,
        }
        prediction_rows = []
        for checkpoint_stage, task_results in matrix.items():
            for eval_stage, result in task_results.items():
                top10_fraction = sum(float(row["fraction"]) for row in result.get("top1_top10", []))
                prediction_rows.append(
                    {
                        "checkpoint": checkpoint_stage,
                        "eval_task": eval_stage,
                        "valid_samples": int(result.get("valid_samples", 0)),
                        "top1_unique_tools": int(result.get("top1_unique_tools", 0)),
                        "top10_prediction_fraction": top10_fraction,
                        "extreme_collapse": top10_fraction >= 0.8,
                    }
                )
        prediction_diversity[method] = {
            "pass": bool(prediction_rows)
            and not any(row["extreme_collapse"] for row in prediction_rows),
            "rows": prediction_rows,
        }
    checks["global_evaluation"] = metrics_checks
    checks["prediction_diversity"] = prediction_diversity
    checks["artifact_completeness"] = _artifact_completeness(inscl_root)

    preflight_names = {
        "model_independence",
        "data_leakage",
        "instruction_mapping",
        "method_configuration_fairness",
        "replay_fairness",
    }
    preflight_pass = all(checks[name].get("pass", False) for name in preflight_names)
    post_training_pass = all(
        all(stage_result.get("pass", False) for stage_result in method_result.values())
        for check_name in (
            "checkpoint_inheritance_and_old_row_trainability",
            "replay_integrity",
        )
        for method_result in checks[check_name].values()
    ) and checks["shared_base_checkpoint"].get("pass", False) \
        and all(row.get("pass", False) for row in checks["replay_reproducibility"].values()) \
        and all(row.get("pass", False) for row in checks["instruction_level_insinfo"].values()) \
        and all(row.get("pass", False) for row in checks["global_evaluation"].values()) \
        and all(row.get("pass", False) for row in checks["prediction_diversity"].values()) \
        and checks["artifact_completeness"].get("pass", False)
    audit = {
        "created_at": utc_timestamp(),
        "baseline": "InsCL-Tool with deterministic tag approximation",
        "hybrid_baseline_retained_as": "ToolHCL_InsCL_Hybrid",
        "preflight_pass": preflight_pass,
        "post_training_pass": post_training_pass,
        "checks": checks,
    }
    write_json(root / "implementation_audit.json", audit)

    lines = [
        "# Faithful InsCL-Tool Implementation Audit",
        "",
        "## Scope",
        "",
        "The previous `tool_inscl/` implementation is retained as `ToolHCL_InsCL_Hybrid`. It combines ToolHCL Box routing and prompt pools with replay and is not used by this baseline.",
        "",
        "The new baseline is a neutral LLaMA-3-8B LoRA encoder plus one unified global classifier. InsCL affects replay selection only.",
        "",
        "## Preflight Checks",
        "",
        "| Check | Status | Evidence |",
        "|---|---|---|",
    ]
    for name in sorted(preflight_names):
        row = checks[name]
        lines.append(f"| {name} | {'PASS' if row.get('pass') else 'FAIL/PENDING'} | `{json.dumps(row, ensure_ascii=False)[:500]}` |")
    lines.extend(
        [
            "",
            "## Model Independence",
            "",
            f"Forbidden ToolHCL model symbol findings: {len(checks['model_independence']['forbidden_findings'])}.",
            "The faithful package does not import ToolHCL model, router, prompt, box, or loss modules.",
            "",
            "## Data Audit",
            "",
            "The source ToolHCL split contains exact query overlap. Source files remain unchanged; the faithful shared training cache removes every training query whose SHA-256 appears in any eval split. All three methods use that same filtered cache.",
            "",
            "## Method Approximation",
            "",
            "No local instruction-tuned tagger, Phrase-BERT checkpoint, or complete local MiniLM weights were found. The `sentence-transformers` package is installed, but its cached MiniLM snapshot has tokenizer/config files only. Formal tags are deterministic and instruction-level, so the method is explicitly reported as `InsCL-Tool with deterministic tag approximation`.",
            "Instruction embeddings use the complete frozen LLaMA Transformer and query-count-weighted empirical OT mass. POT is unavailable in the experiment environment, so OT uses the recorded torch weighted-Sinkhorn fallback.",
            "",
            "## Post-training Checks",
            "",
            f"Post-training audit status: `{'PASS' if post_training_pass else 'PENDING/FAIL'}`. See `implementation_audit.json` for per-stage evidence.",
            f"Required artifact and smoke-test status: `{'PASS' if checks['artifact_completeness']['pass'] else 'PENDING/FAIL'}`.",
        ]
    )
    (root / "implementation_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return audit

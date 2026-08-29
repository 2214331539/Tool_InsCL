import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .config import STAGES, method_root, shared_root
from .utils import canonical_json_hash, iter_jsonl, read_json, utc_timestamp, write_json, write_jsonl


def cosine_cost(left, right, device="cpu"):
    left = torch.nn.functional.normalize(left.to(device=device, dtype=torch.float32), p=2, dim=1)
    right = torch.nn.functional.normalize(right.to(device=device, dtype=torch.float32), p=2, dim=1)
    return (1.0 - left @ right.T).clamp_(0.0, 2.0)


def weighted_sinkhorn(cost, source_mass, target_mass, reg=0.05, max_iter=300, tol=1e-7):
    device = cost.device
    a = torch.as_tensor(source_mass, dtype=torch.float32, device=device)
    b = torch.as_tensor(target_mass, dtype=torch.float32, device=device)
    a = a / a.sum()
    b = b / b.sum()
    kernel = torch.exp(-cost / max(float(reg), 1e-6)).clamp_min_(1e-30)
    u = torch.ones_like(a)
    v = torch.ones_like(b)
    iterations = 0
    for iteration in range(int(max_iter)):
        previous = u
        u = a / (kernel @ v).clamp_min(1e-30)
        v = b / (kernel.T @ u).clamp_min(1e-30)
        iterations = iteration + 1
        if torch.max(torch.abs(u - previous)).item() < tol:
            break
    plan = (u[:, None] * kernel) * v[None, :]
    row_error = torch.max(torch.abs(plan.sum(dim=1) - a)).item()
    col_error = torch.max(torch.abs(plan.sum(dim=0) - b)).item()
    return float(torch.sum(plan * cost).item()), {
        "iterations": iterations,
        "max_row_marginal_error": row_error,
        "max_col_marginal_error": col_error,
    }


def exact_integer_allocation(total, weights, keys):
    if total < 0:
        raise ValueError("Allocation total cannot be negative")
    values = np.asarray([max(float(weights.get(key, 0.0)), 0.0) for key in keys], dtype=np.float64)
    if not np.isfinite(values).all() or values.sum() <= 0:
        values = np.ones(len(keys), dtype=np.float64)
    raw = values / values.sum() * int(total)
    result = np.floor(raw).astype(int)
    remainder = int(total) - int(result.sum())
    order = sorted(range(len(keys)), key=lambda idx: (-(raw[idx] - result[idx]), idx))
    for idx in order[:remainder]:
        result[idx] += 1
    output = {key: int(value) for key, value in zip(keys, result)}
    if sum(output.values()) != int(total):
        raise RuntimeError("Integer allocation failed to preserve total budget")
    return raw, output


def _instruction_quota(total, instruction_ids, scores, capacities, seed):
    result = {instruction_id: 0 for instruction_id in instruction_ids}
    remaining = int(total)
    rng = np.random.default_rng(seed)
    tie = {instruction_id: float(rng.random()) for instruction_id in instruction_ids}
    while remaining > 0:
        active = [key for key in instruction_ids if result[key] < capacities[key]]
        if not active:
            raise RuntimeError(f"Instruction capacity exhausted with {remaining} replay rows unallocated")
        values = np.asarray([max(float(scores.get(key, 0.0)), 0.0) for key in active], dtype=np.float64)
        if not np.isfinite(values).all() or values.sum() <= 0:
            values = np.ones(len(active), dtype=np.float64)
        raw = values / values.sum() * remaining
        floor = np.floor(raw).astype(int)
        added = 0
        for idx, key in enumerate(active):
            take = min(int(floor[idx]), capacities[key] - result[key])
            result[key] += take
            added += take
        remaining -= added
        if remaining <= 0:
            break
        order = sorted(
            range(len(active)),
            key=lambda idx: (-(raw[idx] - floor[idx]), tie[active[idx]], active[idx]),
        )
        progressed = False
        for idx in order:
            key = active[idx]
            if result[key] >= capacities[key]:
                continue
            result[key] += 1
            remaining -= 1
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            raise RuntimeError("Instruction replay apportionment made no progress")
    if sum(result.values()) != int(total):
        raise RuntimeError("Instruction replay quota does not match task budget")
    return result


def _rows_by_stage_and_tool(inscl_root):
    output = {}
    for stage in STAGES:
        by_tool = defaultdict(list)
        for row in iter_jsonl(shared_root(inscl_root) / "data" / f"train_{stage}.jsonl"):
            by_tool[int(row["positive_tool_id"])].append(row)
        output[stage] = by_tool
    return output


def _tags(inscl_root):
    path = method_root(inscl_root, "inscl") / "tags" / "normalized_tags.jsonl"
    return {int(row["positive_tool_id"]): row["tags"] for row in iter_jsonl(path)}


def instruction_insinfo(old_tasks, stage_tools, tags_by_tool):
    unique_tools = sorted(set().union(*(set(stage_tools[stage]) for stage in old_tasks)))
    frequency = Counter()
    for tool_id in unique_tools:
        frequency.update(sorted(set(tags_by_tool.get(tool_id, []))))
    n = len(unique_tools)
    scores = {}
    for tool_id in unique_tools:
        tags = set(tags_by_tool.get(tool_id, []))
        score = (
            math.fsum(math.log(n / frequency[tag]) for tag in sorted(tags) if frequency[tag] > 0)
            if n
            else 0.0
        )
        scores[tool_id] = float(max(score, 1e-8))
    return scores, frequency, n


def _build_random_manifest(stage, old_tasks, stage_rows, budget, seed):
    _, allocation = exact_integer_allocation(budget, {task: 1.0 for task in old_tasks}, old_tasks)
    selected = []
    for offset, task in enumerate(old_tasks):
        rows = [row for rows in stage_rows[task].values() for row in rows]
        if allocation[task] > len(rows):
            raise RuntimeError(f"Random replay budget exceeds {task} capacity")
        rng = np.random.default_rng(seed + 100 * STAGES.index(stage) + offset)
        indices = rng.choice(len(rows), size=allocation[task], replace=False)
        for idx in sorted(int(value) for value in indices):
            row = dict(rows[idx])
            row.update({"replay_for_stage": stage, "replay_method": "random_replay"})
            selected.append(row)
    if len(selected) != budget or len({row["sample_id"] for row in selected}) != budget:
        raise RuntimeError("Random replay manifest has wrong size or duplicate sample IDs")
    return selected, allocation


def _build_inscl_manifest(stage, old_tasks, stage_rows, allocation, tags_by_tool, seed):
    scores, frequency, unique_count = instruction_insinfo(old_tasks, stage_rows, tags_by_tool)
    selected, instruction_allocations = [], {}
    for offset, task in enumerate(old_tasks):
        by_tool = stage_rows[task]
        instruction_ids = sorted(by_tool)
        capacities = {tool_id: len(by_tool[tool_id]) for tool_id in instruction_ids}
        task_scores = {tool_id: scores[tool_id] for tool_id in instruction_ids}
        quotas = _instruction_quota(
            allocation[task], instruction_ids, task_scores, capacities,
            seed + 1000 * STAGES.index(stage) + offset,
        )
        instruction_allocations[task] = {str(key): value for key, value in quotas.items() if value > 0}
        for tool_id in instruction_ids:
            num = quotas[tool_id]
            if num <= 0:
                continue
            rows = by_tool[tool_id]
            rng = np.random.default_rng(seed + 100000 * STAGES.index(stage) + tool_id)
            indices = rng.choice(len(rows), size=num, replace=False)
            for idx in sorted(int(value) for value in indices):
                row = dict(rows[idx])
                row.update(
                    {
                        "replay_for_stage": stage,
                        "replay_method": "inscl",
                        "instruction_id": f"tool_api_{tool_id}",
                        "instruction_insinfo": scores[tool_id],
                        "instruction_replay_quota": num,
                        "instruction_tags": tags_by_tool.get(tool_id, []),
                    }
                )
                selected.append(row)
    expected = sum(allocation.values())
    if len(selected) != expected or len({row["sample_id"] for row in selected}) != expected:
        raise RuntimeError("InsCL replay manifest has wrong size or duplicate sample IDs")
    statistics = {
        "historical_unique_instruction_count": unique_count,
        "tag_frequency_by_unique_instruction": dict(frequency.most_common()),
        "insinfo_by_tool_id": {str(key): value for key, value in scores.items()},
        "instruction_replay_allocations": instruction_allocations,
    }
    return selected, statistics


def build_replay_assets(inscl_root, replay_ratio=0.25, seed=42, sinkhorn_device="cuda:0", reg=0.05, max_iter=300, tol=1e-7):
    inscl = method_root(inscl_root, "inscl")
    random_root = method_root(inscl_root, "random_replay")
    instructions = list(iter_jsonl(inscl / "instructions" / "tool_instructions.jsonl"))
    embedding_payload = torch.load(inscl / "embeddings" / "instruction_embeddings.pt", map_location="cpu", weights_only=False)
    embedding_index = {instruction_id: idx for idx, instruction_id in enumerate(embedding_payload["instruction_ids"])}
    embeddings = embedding_payload["embeddings"]
    stage_rows = _rows_by_stage_and_tool(inscl_root)
    tags_by_tool = _tags(inscl_root)
    instruction_by_tool = {int(row["positive_tool_id"]): row for row in instructions}

    stage_support = {}
    stage_mass = {}
    for stage in STAGES:
        tools = sorted(stage_rows[stage])
        missing = [tool_id for tool_id in tools if tool_id not in instruction_by_tool]
        if missing:
            raise RuntimeError(f"{stage} tools missing instructions: {missing[:10]}")
        counts = np.asarray([len(stage_rows[stage][tool_id]) for tool_id in tools], dtype=np.float64)
        stage_support[stage] = tools
        stage_mass[stage] = counts / counts.sum()

    distances = {stage: {} for stage in STAGES}
    allocations = {}
    all_insinfo = {}
    for stage_index, stage in enumerate(STAGES):
        current_count = sum(len(rows) for rows in stage_rows[stage].values())
        budget = 0 if stage == "base" else int(round(current_count * replay_ratio))
        old_tasks = list(STAGES[:stage_index])
        allocation_record = {
            "stage": stage,
            "current_train_count": current_count,
            "replay_ratio": replay_ratio,
            "total_replay_budget": budget,
            "old_tasks": old_tasks,
        }
        if stage == "base":
            allocation_record.update({"raw_float_allocation": {}, "final_integer_allocation": {}})
            write_json(inscl / "replay" / "allocation_base.json", allocation_record)
            allocations[stage] = allocation_record
            continue

        current_ids = [f"tool_api_{tool_id}" for tool_id in stage_support[stage]]
        current_emb = embeddings[[embedding_index[key] for key in current_ids]]
        for old in old_tasks:
            old_ids = [f"tool_api_{tool_id}" for tool_id in stage_support[old]]
            old_emb = embeddings[[embedding_index[key] for key in old_ids]]
            cost = cosine_cost(current_emb, old_emb, device=sinkhorn_device)
            value, diagnostic = weighted_sinkhorn(
                cost,
                stage_mass[stage],
                stage_mass[old],
                reg=reg,
                max_iter=max_iter,
                tol=tol,
            )
            distances[stage][old] = {
                "distance": value,
                "backend": "torch_weighted_sinkhorn",
                "current_instruction_count": len(current_ids),
                "old_instruction_count": len(old_ids),
                "current_probability_mass_sum": float(stage_mass[stage].sum()),
                "old_probability_mass_sum": float(stage_mass[old].sum()),
                **diagnostic,
            }
            del cost
            if torch.cuda.is_available() and str(sinkhorn_device).startswith("cuda"):
                torch.cuda.empty_cache()
        weights = {old: distances[stage][old]["distance"] for old in old_tasks}
        raw, dynamic_allocation = exact_integer_allocation(budget, weights, old_tasks)
        allocation_record.update(
            {
                "raw_float_allocation": {task: float(value) for task, value in zip(old_tasks, raw)},
                "final_integer_allocation": dynamic_allocation,
                "distance_weights": weights,
                "sum_final_allocation": sum(dynamic_allocation.values()),
            }
        )
        write_json(inscl / "replay" / f"allocation_{stage}.json", allocation_record)
        allocations[stage] = allocation_record

        random_rows, random_allocation = _build_random_manifest(stage, old_tasks, stage_rows, budget, seed)
        write_jsonl(random_root / "replay" / f"replay_manifest_{stage}.jsonl", random_rows)
        write_json(
            random_root / "replay" / f"allocation_{stage}.json",
            {
                "stage": stage,
                "current_train_count": current_count,
                "total_replay_budget": budget,
                "final_integer_allocation": random_allocation,
                "policy": "uniform_old_task_allocation_and_uniform_sample_without_replacement",
                "seed": seed,
            },
        )
        inscl_rows, insinfo_stats = _build_inscl_manifest(
            stage, old_tasks, stage_rows, dynamic_allocation, tags_by_tool, seed
        )
        write_jsonl(inscl / "replay" / f"replay_manifest_{stage}.jsonl", inscl_rows)
        all_insinfo[stage] = insinfo_stats

        random_rebuilt, _ = _build_random_manifest(stage, old_tasks, stage_rows, budget, seed)
        inscl_rebuilt, _ = _build_inscl_manifest(
            stage, old_tasks, stage_rows, dynamic_allocation, tags_by_tool, seed
        )
        if canonical_json_hash(random_rows) != canonical_json_hash(random_rebuilt):
            raise RuntimeError(f"Random replay reproducibility check failed for {stage}")
        if canonical_json_hash(inscl_rows) != canonical_json_hash(inscl_rebuilt):
            raise RuntimeError(f"InsCL replay reproducibility check failed for {stage}")

    write_json(
        inscl / "replay" / "wasserstein_distances.json",
        {
            "created_at": utc_timestamp(),
            "cost": "1 - cosine",
            "distribution": "query-count-weighted probability mass over unique Tool/API instructions",
            "uses_all_positive_instructions": True,
            "sinkhorn_reg": reg,
            "sinkhorn_max_iter": max_iter,
            "distances": distances,
        },
    )
    write_json(
        inscl / "replay" / "insinfo_statistics.json",
        {
            "created_at": utc_timestamp(),
            "unit": "unique Tool/API instruction",
            "formula": "sum_tag log(N / instruction_frequency(tag))",
            "stages": all_insinfo,
        },
    )
    fairness = {}
    for stage in STAGES[1:]:
        random_count = sum(1 for _ in iter_jsonl(random_root / "replay" / f"replay_manifest_{stage}.jsonl"))
        inscl_count = sum(1 for _ in iter_jsonl(inscl / "replay" / f"replay_manifest_{stage}.jsonl"))
        fairness[stage] = {"random_replay": random_count, "inscl": inscl_count, "equal": random_count == inscl_count}
        if random_count != inscl_count:
            raise RuntimeError(f"Replay fairness failed for {stage}")
    write_json(inscl / "replay" / "replay_fairness.json", fairness)
    return {"distances": distances, "allocations": allocations, "fairness": fairness}

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from .config import STAGES, asset_root, source_paths
from .utils import (
    canonical_json_hash,
    ensure_dir,
    iter_jsonl,
    read_json,
    sha256_file,
    sha256_text,
    utc_timestamp,
    write_json,
    write_jsonl,
)


TARGET_RE = re.compile(r"<<(.+?)&&(.+?)>>")


def normalize_name(value):
    return re.sub(r"[^a-zA-Z0-9]", "", str(value or "")).lower()


def _field(pattern, text):
    # ToolHCL's schema delimiters are capitalized. Case-insensitive matching
    # incorrectly treats prose such as "sports api:" as the API field.
    match = re.search(pattern, text or "", flags=re.S)
    return match.group(1).strip() if match else ""


def parse_tool_text(text):
    text = str(text or "")
    return {
        "tool_name": _field(r"Tool:\s*(.*?)(?:\.\s*Description:|\.\s*API:|$)", text),
        "tool_description": _field(r"Description:\s*(.*?)\.\s*API:", text),
        "api_name": _field(r"API:\s*(.*?)(?:\.\s*API Description:|$)", text),
        "api_description": _field(r"API Description:\s*(.*)$", text),
        "raw_text": text,
    }


def parse_tool_entry(tool_id, entry, introduced_stage):
    if isinstance(entry, dict) and "text" in entry:
        info = parse_tool_text(entry.get("text", ""))
        info["category"] = entry.get("l1_domain", "")
    elif isinstance(entry, dict):
        info = {
            "tool_name": entry.get("tool_name", ""),
            "tool_description": entry.get("tool_description", entry.get("description", "")),
            "api_name": entry.get("api_name", ""),
            "api_description": entry.get("api_description", entry.get("raw_intent", "")),
            "category": entry.get("l1_domain", entry.get("category", "")),
            "raw_text": entry.get("raw_text", entry.get("text", "")),
        }
    else:
        info = parse_tool_text(entry)
        info["category"] = ""
    info.update({"tool_id": int(tool_id), "introduced_stage": introduced_stage})
    return info


def load_tool_registry(toolhcl_root):
    registry = {}
    stage_ids = {}
    for stage in STAGES:
        path = source_paths(toolhcl_root, stage)["tools"]
        payload = read_json(path)
        iterable = (
            [(row.get("tool_id", row.get("id", idx)), row) for idx, row in enumerate(payload)]
            if isinstance(payload, list)
            else payload.items()
        )
        ids = []
        for raw_id, entry in iterable:
            tool_id = int(raw_id)
            if tool_id in registry:
                raise RuntimeError(f"Duplicate global tool_id={tool_id} in {path}")
            registry[tool_id] = parse_tool_entry(tool_id, entry, stage)
            ids.append(tool_id)
        stage_ids[stage] = sorted(ids)

    ordered = sorted(registry)
    if ordered != list(range(len(ordered))):
        raise RuntimeError("Global tool IDs are not contiguous from zero")
    cumulative = 0
    stage_totals = {}
    for stage in STAGES:
        expected = list(range(cumulative, cumulative + len(stage_ids[stage])))
        if stage_ids[stage] != expected:
            raise RuntimeError(f"{stage} tool IDs do not append contiguously")
        cumulative += len(stage_ids[stage])
        stage_totals[stage] = cumulative
    return registry, stage_ids, stage_totals


def extract_query_target(item):
    query = target = ""
    for message in item.get("conversations", []):
        if message.get("role") == "user":
            query = str(message.get("content", "")).strip()
        elif message.get("role") == "assistant":
            target = str(message.get("content", "")).strip()
    match = TARGET_RE.fullmatch(target)
    if not query or not match:
        return None
    return query, match.group(1).strip(), match.group(2).strip()


def extract_query(item):
    for message in item.get("conversations", []):
        if message.get("role") == "user":
            query = str(message.get("content", "")).strip()
            if query:
                return query
    return ""


def target_key(tool_name, api_name):
    return f"{normalize_name(api_name)}for{normalize_name(tool_name)}"


def cumulative_target_map(registry, stage):
    stage_idx = STAGES.index(stage)
    mapping = {}
    collisions = defaultdict(list)
    for tool_id, tool in registry.items():
        if STAGES.index(tool["introduced_stage"]) > stage_idx:
            continue
        key = target_key(tool["tool_name"], tool["api_name"])
        if not key.strip("for"):
            continue
        collisions[key].append(tool_id)
        mapping[key] = tool_id
    ambiguous = {key: ids for key, ids in collisions.items() if len(ids) > 1}
    return mapping, ambiguous


def parse_split(path, stage, split, target_map, allowed_tool_ids=None):
    payload = read_json(path)
    rows, failures = [], Counter()
    allowed_tool_ids = set(target_map.values()) if allowed_tool_ids is None else set(allowed_tool_ids)
    for raw_index, item in enumerate(payload):
        parsed = extract_query_target(item)
        query = extract_query(item)
        tool_name = parsed[1] if parsed else ""
        api_name = parsed[2] if parsed else ""
        direct_label = item.get("target_tool_id")
        if not query:
            failures["missing_query"] += 1
            continue
        if direct_label is not None:
            try:
                label = int(direct_label)
            except (TypeError, ValueError):
                failures["invalid_target_tool_id"] += 1
                continue
            if label not in allowed_tool_ids:
                failures["target_tool_id_not_in_cumulative_tools"] += 1
                continue
            target_split = str(item.get("target_split", "")).strip()
            if target_split and target_split != stage:
                failures["target_split_mismatch"] += 1
                continue
        else:
            if parsed is None:
                failures["invalid_conversation_or_target"] += 1
                continue
            key = target_key(tool_name, api_name)
            if key not in target_map:
                failures["target_not_in_cumulative_tool_map"] += 1
                continue
            label = int(target_map[key])
        query_hash = sha256_text(query)
        rows.append(
            {
                "sample_id": f"{stage}_{split}_{raw_index:08d}",
                "source_task": stage,
                "split": split,
                "raw_index": raw_index,
                "source_id": item.get("source_id"),
                "query": query,
                "query_hash": query_hash,
                "positive_tool_id": label,
                "target_tool_name": tool_name,
                "target_api_name": api_name,
                "record_hash": sha256_text(f"{query}\0{label}"),
            }
        )
    return rows, dict(failures), len(payload)


def prepare_data(toolhcl_root, inscl_root, exclude_eval_query_overlap=True):
    shared = asset_root(inscl_root)
    data_dir = ensure_dir(shared / "data")
    registry, stage_ids, stage_totals = load_tool_registry(toolhcl_root)

    parsed_eval = {}
    eval_query_hashes = set()
    source_info = {}
    ambiguities = {}
    parse_stats = {"train": {}, "eval": {}}
    for stage in STAGES:
        paths = source_paths(toolhcl_root, stage)
        mapping, ambiguous = cumulative_target_map(registry, stage)
        ambiguities[stage] = {key: ids for key, ids in ambiguous.items()}
        eval_rows, failures, raw_count = parse_split(
            paths["eval"], stage, "eval", mapping, range(stage_totals[stage])
        )
        parsed_eval[stage] = eval_rows
        eval_query_hashes.update(row["query_hash"] for row in eval_rows)
        parse_stats["eval"][stage] = {
            "raw_count": raw_count,
            "parsed_count": len(eval_rows),
            "failures": failures,
        }
        source_info[stage] = {
            key: {"path": str(value.resolve()), "sha256": sha256_file(value)}
            for key, value in paths.items()
        }

    train_rows_by_stage = {}
    eval_rows_by_stage = {}
    removed_hashes = {}
    all_kept_train_hashes = set()
    all_eval_hashes = set()
    for stage in STAGES:
        paths = source_paths(toolhcl_root, stage)
        mapping, _ = cumulative_target_map(registry, stage)
        train_rows, failures, raw_count = parse_split(
            paths["train"], stage, "train", mapping, range(stage_totals[stage])
        )
        before = len(train_rows)
        removed = [row for row in train_rows if row["query_hash"] in eval_query_hashes]
        if exclude_eval_query_overlap:
            train_rows = [row for row in train_rows if row["query_hash"] not in eval_query_hashes]
        removed_hashes[stage] = sorted({row["query_hash"] for row in removed})
        train_rows_by_stage[stage] = train_rows
        eval_rows_by_stage[stage] = parsed_eval[stage]
        all_kept_train_hashes.update(row["query_hash"] for row in train_rows)
        all_eval_hashes.update(row["query_hash"] for row in parsed_eval[stage])
        parse_stats["train"][stage] = {
            "raw_count": raw_count,
            "parsed_before_leak_filter": before,
            "removed_eval_query_overlap_records": len(removed),
            "removed_eval_query_overlap_unique_queries": len(removed_hashes[stage]),
            "kept_count": len(train_rows),
            "unique_positive_tools": len({row["positive_tool_id"] for row in train_rows}),
            "label_min": min(row["positive_tool_id"] for row in train_rows),
            "label_max": max(row["positive_tool_id"] for row in train_rows),
            "failures": failures,
        }
        write_jsonl(data_dir / f"train_{stage}.jsonl", train_rows)
        write_jsonl(data_dir / f"eval_{stage}.jsonl", parsed_eval[stage])

    residual = sorted(all_kept_train_hashes.intersection(all_eval_hashes))
    if exclude_eval_query_overlap and residual:
        raise RuntimeError(f"Data leakage filter failed: {len(residual)} train/eval query hashes remain")

    registry_rows = [registry[idx] for idx in range(len(registry))]
    write_jsonl(data_dir / "tool_registry.jsonl", registry_rows)
    write_json(data_dir / "removed_eval_query_hashes.json", removed_hashes)
    manifest = {
        "created_at": utc_timestamp(),
        "toolhcl_root": str(Path(toolhcl_root).resolve()),
        "source_dataset_root": os.environ.get("TOOL_INSCL_DATASET_ROOT"),
        "inscl_root": str(Path(inscl_root).resolve()),
        "exclude_eval_query_overlap": bool(exclude_eval_query_overlap),
        "source_files": source_info,
        "parse_stats": parse_stats,
        "stage_new_tool_counts": {stage: len(stage_ids[stage]) for stage in STAGES},
        "stage_total_tool_counts": stage_totals,
        "global_tool_id_order": "contiguous_zero_based",
        "global_tool_count": len(registry),
        "target_key_collision_counts": {stage: len(value) for stage, value in ambiguities.items()},
        "train_eval_leakage": {
            "eval_unique_query_hashes": len(eval_query_hashes),
            "residual_query_hash_overlap": len(residual),
            "residual_query_hash_examples": residual[:20],
        },
        "cache_files": {
            stage: {
                "train": str((data_dir / f"train_{stage}.jsonl").resolve()),
                "eval": str((data_dir / f"eval_{stage}.jsonl").resolve()),
            }
            for stage in STAGES
        },
    }
    manifest["manifest_content_hash"] = canonical_json_hash(manifest)
    write_json(shared / "data_manifest.json", manifest)
    return manifest


def load_stage_rows(inscl_root, stage, split="train"):
    return list(iter_jsonl(asset_root(inscl_root) / "data" / f"{split}_{stage}.jsonl"))

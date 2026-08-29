from collections import Counter, defaultdict
from pathlib import Path

from .config import STAGES, asset_root
from .utils import iter_jsonl, read_json, sha256_text, utc_timestamp, write_json, write_jsonl


def instruction_text(tool):
    fields = [
        f"Tool Name: {tool.get('tool_name', '')}",
        f"API Name: {tool.get('api_name', '')}",
        f"Tool Description: {tool.get('tool_description', '')}",
        f"API Description: {tool.get('api_description', '')}",
        f"Tool Category: {tool.get('category', '')}",
    ]
    capability = tool.get("api_description") or tool.get("tool_description") or tool.get("raw_text") or ""
    fields.append(f"This API is used to: {capability}")
    return "Tool/API Instruction:\n" + "\n".join(fields)


def build_instructions(inscl_root):
    shared = asset_root(inscl_root)
    data_manifest = read_json(shared / "data_manifest.json")
    registry = {row["tool_id"]: row for row in iter_jsonl(shared / "data" / "tool_registry.jsonl")}
    counts_by_tool = defaultdict(Counter)
    sample_ids_by_tool = defaultdict(list)
    label_stage_violations = []
    for stage in STAGES:
        for row in iter_jsonl(shared / "data" / f"train_{stage}.jsonl"):
            tool_id = int(row["positive_tool_id"])
            counts_by_tool[tool_id][stage] += 1
            sample_ids_by_tool[tool_id].append(row["sample_id"])
            introduced = registry[tool_id]["introduced_stage"]
            if STAGES.index(introduced) > STAGES.index(stage):
                label_stage_violations.append(
                    {"sample_id": row["sample_id"], "tool_id": tool_id, "introduced_stage": introduced}
                )
    if label_stage_violations:
        raise RuntimeError(f"Training labels reference future tools: {label_stage_violations[:5]}")

    rows = []
    for tool_id in sorted(counts_by_tool):
        tool = registry[tool_id]
        text = instruction_text(tool)
        query_counts = {stage: int(counts_by_tool[tool_id].get(stage, 0)) for stage in STAGES}
        rows.append(
            {
                "instruction_id": f"tool_api_{tool_id}",
                "positive_tool_id": tool_id,
                "introduced_stage": tool["introduced_stage"],
                "tool_name": tool.get("tool_name", ""),
                "tool_description": tool.get("tool_description", ""),
                "api_name": tool.get("api_name", ""),
                "api_description": tool.get("api_description", ""),
                "tool_category": tool.get("category", ""),
                "instruction_text": text,
                "instruction_text_hash": sha256_text(text),
                "query_count_by_source_task": query_counts,
                "total_train_query_count": sum(query_counts.values()),
                "train_sample_ids_hash": sha256_text("\n".join(sorted(sample_ids_by_tool[tool_id]))),
            }
        )

    output = asset_root(inscl_root) / "instructions" / "tool_instructions.jsonl"
    write_jsonl(output, rows)
    stage_summary = {}
    for stage in STAGES:
        active = [row for row in rows if row["query_count_by_source_task"][stage] > 0]
        stage_summary[stage] = {
            "unique_instructions": len(active),
            "query_mass_total": sum(row["query_count_by_source_task"][stage] for row in active),
            "introduced_instruction_count": sum(row["introduced_stage"] == stage for row in active),
        }
    manifest = {
        "created_at": utc_timestamp(),
        "mapping": {
            "original_inscl_instruction": "unique Tool/API endpoint schema",
            "original_inscl_input": "user query",
            "original_inscl_output": "global positive_tool_id",
        },
        "source": (
            "training splits after exact-query leakage filtering"
            if data_manifest.get("exclude_eval_query_overlap", True)
            else "original training splits with exact eval-query overlap retained"
        ),
        "instruction_count": len(rows),
        "stage_summary": stage_summary,
        "output": str(output.resolve()),
        "label_stage_violation_count": 0,
    }
    write_json(asset_root(inscl_root) / "instructions" / "manifest.json", manifest)
    return rows, manifest

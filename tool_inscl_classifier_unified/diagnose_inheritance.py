import json
from pathlib import Path

from .utils import ensure_dir, write_json

from .checkpoint import inspect_checkpoint
from .config import STAGES


def diagnose(checkpoint_dir, output_dir):
    checkpoint_dir = Path(checkpoint_dir)
    output_dir = ensure_dir(output_dir)
    report = {"pass": True, "failures": [], "stages": {}}
    previous_total = 0
    for stage in STAGES:
        path = checkpoint_dir / f"{stage}.pt"
        payload = inspect_checkpoint(path)
        metadata = payload["metadata"]
        old = int(metadata["old_num_tools"])
        new = int(metadata["new_num_tools"])
        total = int(metadata["total_num_tools"])
        failures = []
        if old != previous_total:
            failures.append(f"old_num_tools={old}, expected={previous_total}")
        if old + new != total or total != int(payload["num_tools"]):
            failures.append("old/new/total metadata mismatch")
        state_keys = sorted(payload["classifier_state_dict"])
        if state_keys != ["bias", "weight"]:
            failures.append(f"classifier is split or malformed: {state_keys}")
        summary = metadata.get("parameter_summary", {})
        if summary.get("unified_classifier_all_rows_trainable") is not True:
            failures.append("all classifier rows are not marked trainable")
        if summary.get("uses_split_classifier") is not False:
            failures.append("split classifier is still enabled")
        if stage != "base":
            if not metadata.get("old_rows_changed_first_update"):
                failures.append("historical rows did not change on first update")
            if float(metadata.get("old_rows_gradient_norm_first_update") or 0.0) <= 0:
                failures.append("historical rows had no gradient")
            if metadata.get("old_rows_checksum_before") == metadata.get("old_rows_checksum_after"):
                failures.append("historical rows checksum did not change")
        report["stages"][stage] = {
            "checkpoint": str(path.resolve()),
            "old_num_tools": old,
            "new_num_tools": new,
            "total_num_tools": total,
            "classifier_state_keys": state_keys,
            "old_rows_gradient_norm_first_update": metadata.get(
                "old_rows_gradient_norm_first_update"
            ),
            "old_rows_changed_first_update": metadata.get("old_rows_changed_first_update"),
            "pass": not failures,
            "failures": failures,
        }
        report["failures"].extend(f"{stage}: {failure}" for failure in failures)
        previous_total = total
    report["pass"] = not report["failures"]
    write_json(Path(output_dir) / "unified_inheritance_report.json", report)
    lines = [
        "# Unified Classifier Inheritance Report",
        "",
        f"Overall: **{'PASS' if report['pass'] else 'FAIL'}**",
        "",
        "| Stage | Old | New | Total | Old gradient | Old changed | Status |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for stage, row in report["stages"].items():
        lines.append(
            f"| {stage} | {row['old_num_tools']} | {row['new_num_tools']} | "
            f"{row['total_num_tools']} | {row['old_rows_gradient_norm_first_update']} | "
            f"{row['old_rows_changed_first_update']} | {'PASS' if row['pass'] else 'FAIL'} |"
        )
    if report["failures"]:
        lines.extend(["", "## Failures", *[f"- {item}" for item in report["failures"]]])
    (Path(output_dir) / "unified_inheritance_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    if not report["pass"]:
        raise RuntimeError("Unified classifier inheritance diagnostic failed")
    return report


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.checkpoint_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

from tool_inscl_faithful.utils import ensure_dir, write_json

from .checkpoint import inspect_checkpoint
from .config import STAGES


def diagnose(checkpoint_dir, output_dir):
    checkpoint_dir = Path(checkpoint_dir)
    stages = {}
    failures = []
    previous_total = 0
    for stage in STAGES:
        path = checkpoint_dir / f"{stage}.pt"
        payload = inspect_checkpoint(path)
        old = int(payload["old_num_tools"])
        new = int(payload["new_num_tools"])
        total = int(payload["total_num_tools"])
        stage_pass = old == previous_total and old + new == total
        if not stage_pass:
            failures.append(
                f"{stage}: old={old}, expected_previous_total={previous_total}, new={new}, total={total}"
            )
        stages[stage] = {
            "checkpoint": str(path.resolve()),
            "old_num_tools": old,
            "new_num_tools": new,
            "total_num_tools": total,
            "expected_previous_total": previous_total,
            "pass": stage_pass,
        }
        previous_total = total
    report = {"pass": not failures, "failures": failures, "stages": stages}
    output_dir = ensure_dir(output_dir)
    write_json(Path(output_dir) / "inheritance_report.json", report)
    lines = ["# Classifier-Aligned Inheritance Report", "", f"Overall: **{'PASS' if report['pass'] else 'FAIL'}**", ""]
    lines.extend(
        [
            "| stage | old | new | total | expected old | status |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for stage, row in stages.items():
        lines.append(
            f"| {stage} | {row['old_num_tools']} | {row['new_num_tools']} | "
            f"{row['total_num_tools']} | {row['expected_previous_total']} | "
            f"{'PASS' if row['pass'] else 'FAIL'} |"
        )
    if failures:
        lines.extend(["", "## Failures", "", *[f"- {failure}" for failure in failures]])
    (Path(output_dir) / "inheritance_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError("; ".join(failures))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    print(diagnose(args.checkpoint_dir, args.output_dir))


if __name__ == "__main__":
    main()

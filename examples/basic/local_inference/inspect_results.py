"""Inspect canonical Apollo evidence; exact-text checks are smoke checks, not a benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def inspect(directory: Path, inputs: Path) -> dict:
    expected = read_rows(inputs)
    results = read_rows(directory / "workflow_results.jsonl")
    trajectories = read_rows(directory / "trajectories.jsonl")
    by_id = {row["input_id"]: row for row in results}
    by_task = {row["task_id"]: row for row in trajectories}
    issues = []
    if not expected:
        issues.append("no input rows; nothing was validated")
    if len({row["id"] for row in expected}) != len(expected):
        issues.append("duplicate input identities")
    if len(by_task) != len(trajectories):
        issues.append("duplicate trajectory identities")
    if len(by_id) != len(results) or set(by_id) != {row["id"] for row in expected}:
        issues.append("input/result identity mismatch or duplicate results")
    rows = []
    for source in expected:
        result = by_id.get(source["id"], {})
        output = result.get("output") or {}
        trajectory = by_task.get(output.get("trajectory_ref"), {})
        responses = [
            turn["generation_response"]
            for turn in trajectory.get("turns", [])
            if turn.get("generation_response")
        ]
        text = output.get("final_text", "")
        valid = result.get("status") == "completed" and bool(text.strip()) and bool(responses)
        if not valid:
            issues.append(
                f"{source['id']}: incomplete execution, empty text, or missing trajectory"
            )
        rows.append(
            {
                "id": source["id"],
                "status": result.get("status"),
                "text": text,
                "expected": source.get("expected"),
                "exact_text_match": text.strip() == source.get("expected"),
                "output_truncated": trajectory.get("output_truncated"),
                "termination_reason": trajectory.get("termination_reason"),
                "responses": [
                    {
                        "finish_reason": response.get("finish_reason"),
                        "usage": response.get("usage") or None,
                        "backend_metadata": response.get("backend_metadata"),
                        "content": response.get("content"),
                    }
                    for response in responses
                ],
            }
        )
    return {
        "expected_inputs": len(expected),
        "result_count": len(results),
        "trajectory_count": len(trajectories),
        "execution_issues": issues,
        "exact_text_matches": sum(row["exact_text_match"] for row in rows),
        "truncated": sum(row["output_truncated"] is True for row in rows),
        "rows": rows,
        "note": "Inspect mismatches for answer vs formatting errors. Missing usage stays null. "
        "Fake-provider reports are not evidence of real inference; check the server manifest "
        "and response metadata alongside this report.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.directory, args.inputs)
    print(json.dumps(report, indent=2))
    return 1 if report["execution_issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

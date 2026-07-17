"""Write or verify JSON Schema snapshots for the minimum contract set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TypeAlias

from pydantic import BaseModel

from alphaapollo.schema.inference import InferenceCaptureRecord
from alphaapollo.schema.models import (
    Artifact,
    CandidateSubmission,
    ProblemSpec,
    SolutionPackage,
    ToolCallRecord,
    TrajectoryEvent,
    VerificationReport,
)

ModelType: TypeAlias = type[BaseModel]
MODELS: dict[str, ModelType] = {
    "artifact": Artifact,
    "inference_capture_record": InferenceCaptureRecord,
    "candidate_submission": CandidateSubmission,
    "problem_spec": ProblemSpec,
    "solution_package": SolutionPackage,
    "tool_call_record": ToolCallRecord,
    "trajectory_event": TrajectoryEvent,
    "verification_report": VerificationReport,
}
SNAPSHOT_DIR = Path(__file__).with_name("json")


def rendered_schemas() -> dict[str, str]:
    return {
        f"{name}.json": json.dumps(
            model.model_json_schema(), indent=2, sort_keys=True
        )
        + "\n"
        for name, model in MODELS.items()
    }


def write_snapshots() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in rendered_schemas().items():
        (SNAPSHOT_DIR / filename).write_text(content, encoding="utf-8")


def check_snapshots() -> list[str]:
    mismatches: list[str] = []
    rendered = rendered_schemas()
    for name, model in MODELS.items():
        filename = f"{name}.json"
        path = SNAPSHOT_DIR / filename
        if not path.exists():
            mismatches.append(filename)
            continue
        try:
            actual = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mismatches.append(filename)
            continue
        if actual != model.model_json_schema():
            mismatches.append(filename)
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        write_snapshots()
        return 0
    mismatches = check_snapshots()
    if mismatches:
        parser.error(
            "JSON Schema snapshots are missing or stale: "
            + ", ".join(mismatches)
            + "; run python -m alphaapollo.schema.export --write"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

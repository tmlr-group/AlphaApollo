"""Direct consumes the existing FlashInfer failure policy without rewriting it."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation_queue"))
from flashinfer_bench.evaluation_queue.failure_policy import failure_feedback  # noqa: E402


def classify(result):
    report = result["metadata"]["flashinfer"]
    if report.get("scorable") is True:
        if type(result.get("correct")) is not bool:
            raise ValueError("Scorable result requires an explicit boolean correctness verdict")
        return "scored", None
    traces = json.loads(
        result.get("workspace_file_contents", {}).get("flashinfer/traces.json", "[]")
    )
    failure = failure_feedback(report, traces)
    if failure is None:
        raise RuntimeError("Unclassified outcome cannot consume a round")
    return "candidate_failure", failure

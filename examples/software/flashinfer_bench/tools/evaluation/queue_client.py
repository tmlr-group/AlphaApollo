"""CPU-only Workflow scorer facade. Waiting never consumes another model turn."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

from queue_state import atomic, digest

ROOT = Path("/scoring-queue")


def validate(self, task):
    from flashinfer_bench.data import Definition, Trace

    b = task.metadata["flashinfer"]
    Definition.model_validate(b["definition"])
    for row in b["workloads"]:
        Trace.model_validate(row)
    assert b["inventory"]["target_gpu"] == "NVIDIA A100-PCIE-40GB"


def score(self, task, response):
    payload = {
        "request_id": self.queue_request_id,
        "task_id": task.task_id,
        "answer": response.raw_output,
        "wall_time_sec": response.wall_time_sec,
        "metadata": task.metadata,
    }
    ident = digest(payload)
    inbox = ROOT / "inbox" / f"{ident}.json"
    outbox = ROOT / "outbox" / f"{ident}.json"
    if inbox.exists():
        assert json.loads(inbox.read_text()) == payload
    else:
        atomic(inbox, payload)
    while True:
        if outbox.exists():
            answer = json.loads(outbox.read_text())
            if answer["status"] == "blocked":
                raise RuntimeError(
                    "Persistent scorer engineering failure; preserved candidate: "
                    + json.dumps(answer.get("error"))
                )
            result = answer["result"]
            response.workspace_file_contents.update(result["workspace_file_contents"])
            response.workspace_file_contents["flashinfer/resource-assignment.json"] = json.dumps(
                result["resource_assignment"]
            )
            return SimpleNamespace(
                correct=result["correct"], score=result["score"], metadata=result["metadata"]
            )
        time.sleep(3)


def install():
    from alphadiana.benchmarks.flashinfer_bench import FlashInferScorer

    FlashInferScorer.validate_task = validate
    FlashInferScorer.score = score

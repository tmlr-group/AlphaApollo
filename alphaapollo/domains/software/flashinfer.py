"""FlashInfer feedback and candidate retention for the native Workflow runner.

Diana owns dataset eligibility, source admission and official evaluation. Apollo
owns the search budget and selection. Workload data never enters agent inputs.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import replace
from pathlib import Path

from alphaapollo.reasoning.verification.base import VerificationResult, Verifier

# The standard per-task runner composes distinct verifier instances in threads.
# Serialize FlashInfer scoring across those instances, without changing other domains.
_SCORING_LOCK = threading.RLock()

PROMPT_VERSION = "flashinfer-pi-iterative-v1"


def load_tasks(data):
    """Use the same reviewed inventory as Direct, with an explicit agent prompt."""
    from alphadiana.benchmarks.flashinfer_bench import FlashInferBenchmark
    from alphadiana.data_preprocess.flashinfer import digest

    tasks = FlashInferBenchmark().load_tasks(data)
    for task in tasks:
        binding = task.metadata["flashinfer"]
        task.problem = (
            f"Implement this FlashInfer-Bench definition using {binding['language']}.\n"
            "Write one complete main.py exporting run. Inputs and outputs follow the "
            "definition order; use return-style, not destination-passing. Handle all "
            "valid shapes. You may edit and inspect your source. Do not read benchmark "
            "datasets, workloads, optimized solutions or evaluator artifacts, or import "
            "flashinfer_bench. Official feedback will be supplied between revisions. "
            "The reference specifies semantics, not an optimized solution.\n"
            + json.dumps(binding["definition"], ensure_ascii=False, indent=2)
        )
        binding.update(prompt_version=PROMPT_VERSION, prompt_sha256=digest(task.problem))
    return tasks


class FlashInferVerifier(Verifier):
    """Serialized official scoring with bounded, branch-local incumbent retention."""

    def __init__(self, options):
        from alphadiana.benchmarks.flashinfer_bench import FlashInferScorer

        allowed = {
            "data",
            "prepared_inputs",
            "prepared_sha256",
            "revision_budget",
            "evidence_directory",
            "allow_execution",
        }
        if set(options) - allowed:
            raise ValueError(
                f"Unknown FlashInfer verifier options: {sorted(set(options) - allowed)}"
            )
        self._budget = options["revision_budget"]
        if type(self._budget) is not int or self._budget < 0:
            raise ValueError("revision_budget must be a nonnegative integer")
        content = Path(options["prepared_inputs"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != options["prepared_sha256"]:
            raise ValueError("prepared FlashInfer input digest changed")
        rows = [json.loads(line) for line in content.decode().splitlines() if line.strip()]
        tasks = load_tasks(options["data"])
        expected = [{"id": task.task_id, "problem": task.problem} for task in tasks]
        if rows != expected:
            raise ValueError("prepared inputs differ from the reviewed FlashInfer inventory")
        self._tasks = {task.task_id: task for task in tasks}
        self._evidence = Path(options["evidence_directory"])
        self._scorer = FlashInferScorer()
        self._scorer.setup({"allow_execution": options.get("allow_execution", False)})
        self._lock = _SCORING_LOCK
        self._counts = {}
        self._best = {}
        self._latest = {}
        self._finished = set()

    def prepare_inputs(self, inputs):
        for item in inputs:
            task = self._tasks.get(item.input_id)
            if task is None or task.problem != item.problem:
                raise ValueError("input does not match prepared FlashInfer task")
            self._scorer.validate_task(task)

    def _key(self, request):
        task_id = request.metadata.get("workflow_input_id")
        task = self._tasks.get(task_id)
        if task is None or request.problem != task.problem:
            raise ValueError("candidate does not match prepared FlashInfer task")
        return task_id, request.branch_id

    def select_candidate_ref(self, request):
        with self._lock:
            key = self._key(request)
            if request.metadata.get("workflow_step_id") == "finish":
                retained = self._best.get(key, self._latest.get(key))
                if retained is not None:
                    return retained.candidate_ref
            return request.candidate_ref

    def verify_batch(self, requests):
        # Protect state and official GPU timing across all concurrent branches.
        with self._lock:
            return [self._verify(request) for request in requests]

    def _verify(self, request):
        from alphadiana.harness.base import AgentResponse

        key = self._key(request)
        if key in self._finished:
            raise ValueError("FlashInfer branch already finished")
        if request.metadata.get("workflow_step_id") == "finish":
            retained = self._best.get(key, self._latest.get(key))
            if retained is None:
                raise ValueError("cannot finish before evaluating a candidate")
            if (request.candidate, request.candidate_ref) != (
                retained.candidate,
                retained.candidate_ref,
            ):
                raise ValueError("final candidate differs from the retained source")
            if not retained.details["valid"]:
                raise RuntimeError(
                    "No valid official FlashInfer evaluation; inspect retained evidence"
                )
            self._finished.add(key)
            return replace(
                retained,
                request_id=request.request_id,
                details={
                    **retained.details,
                    "evaluation_rounds": self._counts[key],
                    "selection_metric": "all-correct geometric mean speedup; incorrect=0",
                    "final_selection": True,
                },
            )
        if self._counts.get(key, 0) >= self._budget + 1:
            raise ValueError("FlashInfer revision budget exhausted")
        artifact = request.metadata.get("candidate_artifact", {})
        if artifact.get("path") != "main.py" or artifact.get("sha256") != request.candidate_sha256:
            raise ValueError("FlashInfer requires a frozen, hash-bound main.py candidate")
        directory = self._evidence / hashlib.sha256(request.request_id.encode()).hexdigest()
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "candidate.py").write_text(request.candidate, encoding="utf-8")
        (directory / "request.json").write_text(
            json.dumps(
                {
                    "request_id": request.request_id,
                    "task_id": key[0],
                    "branch_id": key[1],
                    "candidate_ref": request.candidate_ref,
                    "candidate_sha256": request.candidate_sha256,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        response = AgentResponse(
            answer=request.candidate,
            raw_output=request.candidate,
            wall_time_sec=request.metadata.get("candidate_runtime_seconds", 0),
        )
        try:
            score = self._scorer.score(self._tasks[key[0]], response)
        finally:
            for name, contents in response.workspace_file_contents.items():
                # These names belong to the installed Diana scorer, not the agent.
                if not name.startswith("flashinfer/") or Path(name).name != name.split("/")[1]:
                    raise ValueError("unexpected scorer evidence filename")
                (directory / Path(name).name).write_text(contents, encoding="utf-8")
        evidence = score.metadata["flashinfer"]
        valid = evidence.get("scorable") is True
        correct = score.correct if valid else None
        speedup = None
        if correct:
            values = [row["speedup_factor"] for row in evidence["workloads"]]
            speedup = math.exp(sum(math.log(value) for value in values) / len(values))
        objective = speedup if correct else (0.0 if valid else None)
        # Feedback contains statuses and measured metrics, never workload inputs/UUIDs.
        feedback = json.dumps(
            {
                "category": evidence["category"],
                "all_workloads_correct": correct,
                "counts": evidence.get("counts"),
                "geometric_mean_speedup": speedup,
                "candidate_error": evidence.get("candidate_error"),
                "statuses": [row["status"] for row in evidence.get("workloads", [])],
            },
            ensure_ascii=False,
        )
        result = VerificationResult(
            request_id=request.request_id,
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            verdict="pass" if correct else ("fail" if valid else "inconclusive"),
            feedback=feedback,
            details={
                "benchmark": "flashinfer_bench",
                "task_id": key[0],
                "valid": valid,
                "benchmark_success": correct,
                "official_score": score.score,
                "score": objective,
                "geometric_mean_speedup": speedup,
                "category": evidence["category"],
                "evidence_directory": str(directory),
            },
        )
        self._counts[key] = self._counts.get(key, 0) + 1
        self._latest[key] = result
        if valid and (key not in self._best or objective > self._best[key].details["score"]):
            self._best[key] = result
        return result

    def close(self):
        self._scorer.teardown()

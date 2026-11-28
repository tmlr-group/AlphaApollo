"""Minimal single-GPU evaluator for the `run.py` queue, using Diana's official scorer.

Serves `inbox/<key>.json` requests from `settings.queue_directory` one at a time
and writes `outbox/<key>.json`. Each request's `timing_protocol`,
`numerical_protocol` and `evidence_encoding`, plus the worker's per-workload
timeout, are applied to the official evaluator configuration, checked against the
configuration the evaluator reports, and recorded; a request whose settings cannot
be applied is answered `blocked`, never scored under other settings. The worker
owns no GPU lease or sandbox: run one worker per queue (a lock enforces this), on
one operator-allocated GPU, in an approved isolated environment.
"""

import argparse
import copy
import fcntl
import json
import math
import sys
import time
import traceback
from pathlib import Path

TIMING_KEYS = ("warmup_runs", "iterations", "num_trials")
NUMERICAL_KEYS = ("atol", "rtol", "required_matched_ratio")
ENCODINGS = ("ieee754_nonfinite_strings_v1",)
# docs/domains/software/eval_setting.md: 60 seconds per candidate workload.
DEFAULT_TIMEOUT_SECONDS = 60


def load_tasks(dataset_root, manifest, stage, definitions):
    from alphadiana.benchmarks.flashinfer_bench import FlashInferBenchmark

    data = {"dataset_root": str(dataset_root), "manifest_path": str(manifest), "stage": stage}
    if definitions:
        data["definitions"] = definitions
    return {task.task_id: task for task in FlashInferBenchmark().load_tasks(data)}


def requested_settings(job, timeout_seconds):
    """Validate the request's evaluation protocol before any GPU work."""
    settings = {"timeout_seconds": timeout_seconds}
    timing = job.get("timing_protocol")
    if timing is not None:
        if (
            not isinstance(timing, dict)
            or set(timing) != set(TIMING_KEYS)
            or any(type(timing[key]) is not int for key in TIMING_KEYS)
            or timing["warmup_runs"] < 0
            or timing["iterations"] < 1
            or timing["num_trials"] < 1
        ):
            raise ValueError(f"Unsupported timing_protocol: {timing!r}")
        settings.update(timing)
    numerical = job.get("numerical_protocol")
    if numerical is not None:
        if (
            not isinstance(numerical, dict)
            or not numerical
            or not set(numerical) <= set(NUMERICAL_KEYS)
            or any(
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
                for value in numerical.values()
            )
        ):
            raise ValueError(f"Unsupported numerical_protocol: {numerical!r}")
        settings.update(numerical)
    encoding = job.get("evidence_encoding")
    if encoding is not None and encoding not in ENCODINGS:
        raise ValueError(f"Unsupported evidence_encoding: {encoding!r}")
    return settings


def apply_settings(runtime, settings):
    """Replace the official evaluator configuration; refuse silent drift."""
    before = runtime.config.model_dump(mode="json")
    after = {**before, **settings}
    runtime.config = type(runtime.config).model_validate(after)
    if runtime.config.model_dump(mode="json") != after:
        raise ValueError("Evaluator configuration did not accept the requested settings")
    return {key: before[key] for key in settings}


def verify_applied(report, settings):
    """The evaluator's own record must show every requested setting."""
    resolved = report.get("resolved_eval_config") or {}
    official = report.get("official_config") or {}
    for key, value in settings.items():
        actual = official.get(key) if key == "timeout_seconds" else resolved.get(key)
        if actual != value:
            raise ValueError(f"Evaluator ran with {key}={actual!r}, not {value!r}")


def encode_nonfinite(value):
    """ieee754_nonfinite_strings_v1: NaN/Infinity become strings, not invalid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    if isinstance(value, dict):
        return {key: encode_nonfinite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_nonfinite(item) for item in value]
    return value


def score(job, tasks, make_scorer, *, timeout_seconds=DEFAULT_TIMEOUT_SECONDS):
    """Score one request with the frozen task binding and its requested protocol."""
    from alphadiana.harness.base import AgentResponse

    task = tasks.get(job["task_id"])
    if task is None:
        raise ValueError(f"Unknown task: {job['task_id']}")
    expected = task.metadata["flashinfer"]
    binding = job["metadata"]["flashinfer"]
    for key, value in expected.items():
        # Apollo's prompt differs from Diana's Direct prompt; the rest must match.
        if key not in ("prompt_version", "prompt_sha256") and binding.get(key) != value:
            raise ValueError(f"Frozen task mismatch: {key}")
    settings = requested_settings(job, timeout_seconds)
    # The loaded task stays the frozen reference for later requests.
    task = copy.copy(task)
    task.metadata = job["metadata"]
    response = AgentResponse(
        answer=job["answer"], raw_output=job["answer"], wall_time_sec=job["wall_time_sec"]
    )
    scorer = make_scorer()
    scorer.setup({"allow_execution": True})
    try:
        scorer.validate_task(task)
        previous = apply_settings(scorer._runtime, settings)
        result = scorer.score(task, response)
    finally:
        scorer.teardown()
    report = result.metadata.get("flashinfer", {})
    policy = {
        "worker": "alphaapollo.flashinfer.reference_queue_worker.v1",
        "requested": settings,
        "previous": previous,
        "evidence_encoding": job.get("evidence_encoding"),
    }
    if report.get("category") == "infrastructure_or_adapter":
        # The official evaluator raised; report its failure, not a settings diff.
        raise RuntimeError(
            f"Official evaluation failed: {report.get('exception_type')}: {report.get('exception')}"
        )
    if (
        report.get("category") == "candidate_format_error"
        and result.correct is False
        and report.get("scorable") is not True
        and "official_config" not in report
        and "resolved_eval_config" not in report
    ):
        # The scorer rejected the source before running the evaluator, so no
        # setting was exercised; the chain feeds this failure back to the model.
        policy["status"] = "not_executed"
    else:
        # Scored and incomplete evaluations both ran the evaluator: its own
        # record must show every requested setting.
        verify_applied(report, settings)
        policy.update(status="applied", applied=settings)
    report["evaluation_policy"] = policy
    return encode_nonfinite(
        {
            "correct": result.correct,
            "score": result.score,
            "metadata": result.metadata,
            "workspace_file_contents": response.workspace_file_contents,
        }
    )


def publish(path, value):
    encoded = json.dumps(value, allow_nan=False)  # Serialize before touching the outbox.
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(encoded)
    temp.replace(path)


def answer_request(path, outbox, tasks, make_scorer, timeout_seconds):
    """Always leave an outbox answer when possible; a lost answer hangs the chain."""
    try:
        job = json.loads(path.read_text())
        result = score(job, tasks, make_scorer, timeout_seconds=timeout_seconds)
        answer = {"status": "complete", "result": result}
        publish(outbox / path.name, answer)
    except Exception as exc:
        traceback.print_exc()
        # The chain stops on a blocked answer and keeps its exact source.
        answer = {"status": "blocked", "error": f"{type(exc).__name__}: {exc}"}
        publish(outbox / path.name, answer)
    return answer


def serve(
    queue,
    tasks,
    make_scorer,
    *,
    max_jobs=None,
    poll_seconds=2.0,
    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
):
    queue = Path(queue)
    inbox, outbox = queue / "inbox", queue / "outbox"
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)
    with (queue / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another worker already serves {queue}") from None
        done, unanswerable = 0, set()
        while max_jobs is None or done < max_jobs:
            pending = [
                p
                for p in sorted(inbox.glob("*.json"))
                if p.name not in unanswerable and not (outbox / p.name).exists()
            ]
            if not pending:
                time.sleep(poll_seconds)
                continue
            path = pending[0]
            try:
                answer = answer_request(path, outbox, tasks, make_scorer, timeout_seconds)
            except Exception:
                # Even the blocked answer could not be written (e.g. disk full):
                # keep serving and never rescore this request silently.
                traceback.print_exc()
                unanswerable.add(path.name)
                answer = {"status": "unanswered"}
            print(path.name, answer["status"], answer.get("result", {}).get("correct"), flush=True)
            done += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage", default="full", choices=("smoke10", "full", "selected"))
    parser.add_argument("--definitions", nargs="*", default=None)
    parser.add_argument("--timeout-seconds", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--max-jobs", type=int, default=None)
    args = parser.parse_args(argv)
    from alphadiana.benchmarks.flashinfer_bench import FlashInferScorer

    tasks = load_tasks(args.dataset_root, args.manifest, args.stage, args.definitions)
    print("serving", sorted(tasks), flush=True)
    serve(
        args.queue,
        tasks,
        FlashInferScorer,
        max_jobs=args.max_jobs,
        timeout_seconds=args.timeout_seconds,
    )


if __name__ == "__main__":
    sys.exit(main())

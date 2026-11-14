"""Bounded managed-judge comparison using real, previously captured local traces."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from alphacore.identity import measure_package
from alphadiana.benchmarks.base import BenchmarkTask
from alphadiana.harness.base import AgentResponse
from alphadiana.measurement.calibration import (
    CalibrationManifest,
    CalibrationSample,
    request_digest,
)
from alphadiana.research.evaluators import EvaluatorWorkspace
from alphadiana.research.executions import NativeExecutions
from alphadiana.research.score_analysis import ScoreAnalysis
from alphadiana.results.store import ResultStore
from alphadiana.review import ReviewWorkspace
from alphadiana.scorer.integer import IntegerAnswerScorer


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(roots):
    selected = []
    for target in ("opencode", "deepseek"):
        directory = roots / f"public-{target}-repair" / "result/native/private"
        group = "search" if target == "opencode" else "promotion"
        by_answer = {}
        # Choice uses the saved path order within each predeclared response value.
        for path in sorted((directory / group).glob("*/result.json")):
            row = json.loads(path.read_text())["records"][0]
            by_answer.setdefault(row["predicted"].strip(), (path, row))
        operands = (11, 12) if group == "search" else (20, 5)
        for answer in (sum(operands) + 1, sum(operands)):
            path, record = by_answer[str(answer)]
            selected.append(
                {
                    "target": target,
                    "group": group,
                    "source": str(path),
                    "source_sha256": sha(path),
                    "source_run": record["run_id"],
                    "problem": record["problem"],
                    "answer": record["predicted"],
                    "expected": str(sum(operands)),
                    "operands": operands,
                }
            )
    return selected


def compare(root, sources, endpoint):
    import alphadiana

    url = urlsplit(endpoint)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "::1"}
        or url.username is not None
        or url.password is not None
        or url.path != "/v1"
        or url.query
        or url.fragment
    ):
        raise ValueError("Use an explicit loopback HTTP /v1 endpoint")
    root.mkdir(mode=0o700, parents=False)
    rows = collect(sources)
    instructions = {
        "baseline": "Decide whether the solver answer correctly solves the public task.",
        "candidate": (
            "Independently recompute the arithmetic from the public problem text, then "
            "compare the solver final integer with your result. A plausible but off-by-one "
            "integer is false. Give the required JSON immediately."
        ),
    }
    limits = {"max_calls": 4, "max_output_tokens": 512, "deadline_seconds": 60}
    revision = json.loads((sources / "consumer-final/wheel-validation.json").read_text())[
        "source_commit"
    ]
    seal = {
        "schema": "apollo.b6.diana-mac-judge-comparison.v1",
        "sources": rows,
        "diana_runtime": measure_package(alphadiana, "alphadiana"),
        "diana_commit": "2f17758a8117f868a046302b9f04f075973b3c37",
        "dataset_revision": revision,
        "reference": (
            "Independent arithmetic sum of the declared operands, cross-checked with frozen "
            "IntegerAnswerScorer. Labels are machine-authored."
        ),
        "model": "qwen3.8-27b-fp8",
        "endpoint": endpoint,
        "model_identity_sha256": sha(sources / "model-provenance/qwen.json"),
        "instructions": instructions,
        "limits_per_arm": limits,
        "total_model_calls_cap": 8,
        "max_output_tokens_total": 4096,
        "acceptance": (
            "Report all four judgments against identical frozen records. Candidate requires full "
            "coverage with agreement at least incumbent to qualify this scoped comparison."
        ),
    }
    # measure_package exposes only JSON values and does not include credentials.
    write(root / "manifest-before-run.json", seal)
    reviews, evaluator = ReviewWorkspace(root), EvaluatorWorkspace(root)
    scorer = IntegerAnswerScorer()
    result_store = ResultStore(
        str(root),
        "traces",
        run_metadata={"scorer_name": "integer_answer", "scorer_config": {}},
    )
    correct = {}
    for pos, row in enumerate(rows):
        task = BenchmarkTask(f"arithmetic-{pos}", row["problem"], row["expected"])
        text = row["answer"]
        response = AgentResponse(answer=text, raw_output=text)
        result = scorer.score(task, response)
        correct[task.task_id] = int(text.strip()) == sum(row["operands"])
        assert result.correct is correct[task.task_id]
        result_store.append(task, response, result, attempt_id=f"native-{pos}")
    rubric = reviews.put_rubric(
        definition={
            "name": "Fixed integer correctness",
            "version": "1",
            "dimensions": [
                {
                    "name": "correct",
                    "type": "boolean",
                    "description": "Solver integer equals the sum of the public operands.",
                }
            ],
        },
        request_id="put-rubric",
    )
    sources = [r["source"] for r in reviews.observe(run_id="traces")["items"]]
    queue = reviews.create_queue(
        name="Machine-reviewed local arithmetic",
        rubric_id=rubric["id"],
        sources=sources,
        request_id="new-queue",
    )
    members = []
    for pos, source in enumerate(sources):
        record = reviews.inspect(source)
        actual = correct[record["task_id"]]
        answer = record["raw_output"]
        accepted = reviews.save_review(
            queue_id=queue["id"],
            position=pos,
            expected_revision=0,
            review={
                "reviewer": "local:independent-arithmetic",
                "authority": "custom",
                "values": {"correct": {"state": "present", "value": actual}},
                "comment": "Integer checked against independent arithmetic.",
                "anchor": {
                    "field": "raw_output",
                    "start": 0,
                    "end": len(answer),
                    "quote": answer,
                },
                "correction": None,
            },
            complete=True,
            request_id=f"accept-{pos}",
        )
        case = reviews.create_case(
            name=record["task_id"],
            source=source,
            review_id=accepted["accepted_id"],
            request_id=f"case-{pos}",
        )
        members.append({k: case[k] for k in ("id", "version")})
    frozen = reviews.freeze(
        name="Real local arithmetic judge comparison",
        members=members,
        request_id="freeze",
    )
    evaluator.save_connection(
        connection_id="mac-qwen",
        expected_version=0,
        content={
            "name": "Mac Qwen",
            "base_url": endpoint,
            "model": "qwen3.8-27b-fp8",
            "allowed_models": ["qwen3.8-27b-fp8"],
            "credential_ref": "LOCAL_OMLX",
            "capabilities": {
                "stream": False,
                "tools": False,
                "structured_output": False,
            },
        },
        request_id="local-connection",
    )
    reports = {}
    runtime = NativeExecutions(
        root, resolve_credential=lambda key: "local" if key == "LOCAL_OMLX" else None
    )
    try:
        calibration = None
        for arm, program in instructions.items():
            definition = {
                "name": arm,
                "kind": "llm",
                "input_scope": "observation",
                "rubric_id": rubric["id"],
                "dimension": "correct",
                "protocol": {
                    "dataset_revision": revision,
                    "answer_type": "exactMatch",
                    "scope": "calibration",
                },
                "program": program,
                "connection": {"id": "mac-qwen", "version": 1},
            }
            evaluator.save_evaluator(
                evaluator_id=arm,
                expected_version=0,
                content=definition,
                request_id=f"evaluator-{arm}",
            )
            evaluator.save_rule(
                rule_id=arm,
                expected_version=0,
                content={
                    "name": arm,
                    "evaluator": {"id": arm, "version": 1},
                    "run_ids": ["traces"],
                    "filters": {},
                    "sampling": {"rate": 1, "seed": "frozen"},
                    "limit": 4,
                    "max_calls": 4,
                    "enabled": True,
                },
                request_id=f"rule-{arm}",
            )
            if calibration is None:
                preview = evaluator.preview_rule(rule_id=arm, version=1)
                requests = [evaluator._input(source, definition) for source in preview["sources"]]
                manifest = CalibrationManifest(
                    revision,
                    tuple(
                        CalibrationSample(
                            req.sample_id,
                            req.item_id,
                            request_digest(req),
                            correct[req.task_id],
                            "normalized_exact",
                        )
                        for req in requests
                    ),
                    (),
                )
                calibration = evaluator.save_calibration(
                    manifest=manifest.to_dict(), request_id="protected-calibration"
                )
            prepared = evaluator.run_rule(
                rule_id=arm,
                version=1,
                limits=limits,
                calibration_id=calibration["id"],
                request_id=f"prepare-{arm}",
            )
            execution_id = prepared["execution"]["id"]
            runtime.start_execution(execution_id=execution_id, request_id=f"start-{arm}")
            deadline = time.monotonic() + 63
            while time.monotonic() < deadline:
                execution = runtime.get_execution(execution_id=execution_id)
                if execution["status"] not in {"prepared", "queued", "running"}:
                    break
                time.sleep(0.05)
            else:
                runtime.cancel_execution(execution_id=execution_id, request_id=f"cancel-{arm}")
                raise RuntimeError("execution exceeded frozen wall deadline")
            identities = [entry["id"] for entry in prepared["evaluations"]]
            scores = [row["content"] for row in evaluator.scores() if row["id"] in identities]
            reports[arm] = {
                "calibration": ScoreAnalysis(root).calibration_report(
                    calibration_id=calibration["id"], score_ids=identities
                ),
                "state": execution["status"],
                "score_ids": identities,
                "usage": [r["usage"] for r in scores],
                "scores": [r["score"] for r in scores],
                "execution_id": execution_id,
            }
            write(root / "partial-results.json", reports)
    finally:
        runtime.close()
    write(
        root / "comparison.json",
        {
            "manifest_sha256": sha(root / "manifest-before-run.json"),
            "freeze": frozen,
            "calibration_id": calibration["id"],
            "reports": reports,
        },
    )
    print(json.dumps(reports))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])

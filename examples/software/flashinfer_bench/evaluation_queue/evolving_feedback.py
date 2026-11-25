"""Experiment-scoped continuation policy authorized by the user on Nov 18.

Official artifacts are immutable. Zero search reward and continued evolution
do not certify an unclassified official execution error as a valid score.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from failure_policy import failure_feedback


def wrap_verifier(original, output, previous):
    output, previous = Path(output), Path(previous)
    prior = {}
    contention = previous / "gpu-contention.json"
    contention_time = json.loads(contention.read_text())["time"] if contention.exists() else None
    for path in (previous / "smoke10/verifier").glob("*/request.json"):
        if (path.parent / "evaluation.json").exists():
            if (
                contention_time is not None
                and (path.parent / "evaluation.json").stat().st_mtime >= contention_time
            ):
                continue
            request = json.loads(path.read_text())
            if request["request_id"] in prior:
                raise ValueError("duplicate prior evaluation request")
            prior[request["request_id"]] = (path.parent, request)

    def verify(self, request):
        if (output / "gpu-contention.json").exists():
            raise RuntimeError("Evaluation GPU contention; no official scoring")
        key = self._key(request)
        if key in self._finished:
            raise ValueError("FlashInfer branch already finished")
        if request.metadata.get("workflow_step_id") == "finish":
            retained = self._best.get(key, self._latest.get(key))
            if retained is None or (request.candidate, request.candidate_ref) != (
                retained.candidate,
                retained.candidate_ref,
            ):
                raise ValueError("Final candidate differs from retained source")
            if not retained.details.get("search_evaluation_accepted"):
                raise RuntimeError("No accepted evaluation to finish")
            if self._counts[key] != self._budget + 1:
                raise RuntimeError("Evolution budget has not been completed")
            self._finished.add(key)
            return replace(
                retained,
                request_id=request.request_id,
                details={
                    **retained.details,
                    "evaluation_rounds": self._counts[key],
                    "final_selection": True,
                    "selection_metric": "all-correct geometric mean speedup; failed candidate=0",
                },
            )

        source = prior.get(request.request_id)
        self._scorer.queue_request_id = request.request_id
        real_score = self._scorer.score
        if source:
            directory, old = source
            candidate = (directory / "candidate.py").read_text()
            if (
                old["candidate_sha256"] != request.candidate_sha256
                or candidate != request.candidate
                or old["task_id"] != key[0]
                or old["candidate_ref"] != request.candidate_ref
            ):
                raise ValueError("Replay candidate identity differs")
            report = json.loads((directory / "evaluation.json").read_text())

            def replay_score(task, response):
                for file in directory.glob("*.json"):
                    if file.name not in {"request.json", "reuse.json", "search-feedback.json"}:
                        response.workspace_file_contents["flashinfer/" + file.name] = (
                            file.read_text()
                        )
                correct = report.get("definition_passed") if report.get("scorable") else None
                return SimpleNamespace(
                    correct=correct,
                    score=float(correct) if correct is not None else None,
                    metadata={"flashinfer": report},
                )

            self._scorer.score = replay_score
        try:
            result = original(self, request)
        finally:
            self._scorer.score = real_score
        directory = Path(result.details["evidence_directory"])
        if source:
            (directory / "reuse.json").write_text(
                json.dumps(
                    {
                        "source": str(source[0]),
                        "new_gpu_evaluation": False,
                        "evaluation_sha256": hashlib.sha256(
                            (source[0] / "evaluation.json").read_bytes()
                        ).hexdigest(),
                    },
                    indent=2,
                )
            )
        if (output / "gpu-contention.json").exists():
            raise RuntimeError("GPU contention during evaluation; evidence retained")
        report = json.loads((directory / "evaluation.json").read_text())
        traces_path = directory / "traces.json"
        traces = json.loads(traces_path.read_text()) if traces_path.exists() else []
        failure = failure_feedback(report, traces)
        details = {
            **result.details,
            "search_evaluation_accepted": True,
            "failure_policy": "zero_reward_then_revise_v1",
        }
        feedback = json.loads(result.feedback)
        if failure:
            details.update(score=0.0, search_reward=0.0, failure_kind=failure["failure_kind"])
            feedback.update(failure)
            feedback["next_action"] = "Fix the reported candidate error in the next revision."
            # valid and official_score retain the original scorer's values.
            result = replace(result, verdict="fail")
        result = replace(result, details=details, feedback=json.dumps(feedback))
        self._latest[key] = result
        best = self._best.get(key)
        if best is None or best.candidate_ref == result.candidate_ref:
            self._best[key] = result
        elif result.details["score"] > best.details["score"] or (
            result.details["score"] == best.details["score"]
            and result.details["valid"]
            and not best.details["valid"]
        ):
            self._best[key] = result
        (directory / "search-feedback.json").write_text(
            json.dumps(
                {
                    "request_id": request.request_id,
                    "score": result.details["score"],
                    "official_valid": result.details["valid"],
                    "official_score": result.details["official_score"],
                    "feedback": feedback,
                    "continued": True,
                },
                indent=2,
            )
        )
        return result

    return verify


def install():
    from alphaapollo.domains.software.flashinfer import FlashInferVerifier

    FlashInferVerifier._verify = wrap_verifier(FlashInferVerifier._verify, "/output", "/history")

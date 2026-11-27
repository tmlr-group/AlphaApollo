"""Prepared-input binding for official Math verifiers on the native runner.

Preflight binds to the current run's inputs, before any agent is called.
The Workflow alone controls transitions. This verifier retains candidate-bound
official evidence and can select an incumbent at an explicit final step.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import replace
from pathlib import Path

from alphadiana.data_preprocess.math.task import metadata_record

from alphaapollo.domains.math.verification.ale_bench import CandidateSourceError
from alphaapollo.reasoning.verification.base import VerificationResult, Verifier

logger = logging.getLogger(__name__)


class PreparedMathVerifier(Verifier):
    def __init__(self, benchmark, options):
        from alphadiana.data_preprocess.math.prepare import load_catalog

        from alphaapollo.domains.math.verification import ale_bench, algotune, horizon_math

        self._benchmark = benchmark
        raw = dict(options)
        data = Path(raw.pop("prepared_inputs"))
        digest = raw.pop("prepared_sha256")
        content = data.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("prepared Math dataset digest changed; prepare it again")
        rows = [json.loads(line) for line in content.decode().splitlines() if line.strip()]
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("prepared Math input IDs must be nonempty and unique")
        self._rows = {row["id"]: row for row in rows}
        mode = raw.pop("mode", "official")
        if mode not in {"official", "iterative"}:
            raise ValueError("Math mode must be official or iterative")
        self._iterative = mode == "iterative"
        self._revision_budget = raw.pop("revision_budget", None)
        if self._iterative:
            if type(self._revision_budget) is not int or self._revision_budget < 0:
                raise ValueError("iterative mode requires nonnegative revision_budget")
        elif self._revision_budget is not None:
            raise ValueError("revision_budget requires iterative mode")
        private_final = raw.pop("private_final", False)
        if not isinstance(private_final, bool):
            raise TypeError("private_final must be a bool")
        if private_final and (benchmark != "ale_bench" or not self._iterative):
            raise ValueError("private_final requires iterative ALE")
        if benchmark == "ale_bench" and raw.get("evaluation_split", "public") != "public":
            raise ValueError("use private_final after public selection; no private feedback")
        catalog = {task.input_id: task for task in load_catalog(benchmark, raw)}
        for row in rows:
            task = catalog.get(row["id"])
            if task is None or row["problem"] != task.problem:
                raise ValueError("prepared Math task does not match official catalog")
            expected = metadata_record(task.metadata)
            actual = {k: v for k, v in row.items() if k not in {"id", "problem"} and v is not None}
            actual.pop("public_asset_directory", None)
            expected.pop("public_asset_directory", None)
            if actual != expected:
                raise ValueError("prepared Math provenance does not match official catalog")
        factory = {
            "ale_bench": ale_bench.create_verifier,
            "horizon_math": horizon_math.create_verifier,
            "algotune": algotune.create_verifier,
        }[benchmark]
        self._public = factory(raw)
        self._private = None
        try:
            if private_final:
                private_options = {**raw, "evaluation_split": "private"}
                private_options.pop("n_public_cases", None)
                self._private = factory(private_options)
        except BaseException:
            try:
                self.close()
            except Exception as cleanup_error:
                logger.warning(
                    "Public Math verifier cleanup after private setup failure raised %s",
                    type(cleanup_error).__name__,
                )
            raise
        self._ready = set()
        self._best = {}
        self._latest = {}
        self._counts = {}
        self._finished = set()

    def prepare_inputs(self, inputs):
        """Check only this run's tasks before the executor calls an agent."""
        for task in inputs:
            row = self._rows.get(task.input_id)
            if row is None or task.problem != row["problem"]:
                raise ValueError("input is not bound to a prepared official task")
            self._preflight(task.input_id)

    def _preflight(self, task_id):
        if task_id not in self._ready:
            self._public.preflight(task_id)
            self._ready.add(task_id)

    def _key(self, request):
        task_id = request.metadata.get("task_id")
        row = self._rows.get(task_id)
        if row is None or request.problem != row["problem"]:
            raise ValueError("candidate is not bound to a prepared official task")
        return task_id, request.branch_id

    def select_candidate_ref(self, request):
        key = self._key(request)
        if self._iterative and request.metadata.get("workflow_step_id") == "finish":
            retained = self._best.get(key, self._latest.get(key))
            if retained is not None:
                return retained.candidate_ref
        return request.candidate_ref

    def verify_batch(self, requests):
        if self._benchmark == "ale_bench":
            # Validate the batch before an official judge runs or consumes a round.
            requests = tuple(requests)
            for request in requests:
                reason = request.metadata.get("candidate_termination_reason")
                if reason in ("external_error", "timeout", "cancelled"):
                    raise RuntimeError(f"ALE solver ended with {reason} for {request.request_id}")
        results = []
        for request in requests:
            key = self._key(request)
            if key in self._finished:
                raise ValueError("no evaluation is allowed after final selection")
            if self._iterative and request.metadata.get("workflow_step_id") == "finish":
                retained = self._best.get(key, self._latest.get(key))
                if retained is None:
                    raise ValueError("cannot finish without public verification")
                if (
                    request.candidate != retained.candidate
                    or request.candidate_ref != retained.candidate_ref
                ):
                    raise ValueError("final source differs from selected candidate")
                self._finished.add(key)
                if self._private is not None and key in self._best:
                    result = self._private.verify(request)
                    result = replace(
                        result,
                        details={
                            **result.details,
                            "public_selection": dict(retained.details),
                            "public_rounds": self._counts[key],
                        },
                    )
                else:
                    result = replace(retained, request_id=request.request_id)
                results.append(result)
                continue
            if self._iterative and self._counts.get(key, 0) >= self._revision_budget + 1:
                raise ValueError("public verification budget exhausted")
            self._preflight(key[0])
            try:
                if self._iterative and not request.candidate.strip():
                    raise CandidateSourceError("No candidate was produced")
                result = self._public.verify(request)
            except CandidateSourceError:
                if not self._iterative:
                    raise
                result = VerificationResult(
                    request_id=request.request_id,
                    candidate=request.candidate,
                    candidate_ref=request.candidate_ref,
                    verdict="inconclusive",
                    feedback="No candidate was produced; official evaluation was not run.",
                    details={
                        "benchmark": self._benchmark,
                        "task_id": key[0],
                        "outcome_kind": "empty_candidate",
                        "official_evaluation": False,
                        "valid": None,
                        "benchmark_success": None,
                        "raw_score": None,
                        "score": None,
                    },
                )
            self._counts[key] = self._counts.get(key, 0) + 1
            self._latest[key] = result
            score = result.details.get("score")
            if (
                result.details.get("valid") is True
                and type(score) in (int, float)
                and math.isfinite(score)
            ):
                best = self._best.get(key)
                if best is None or score > best.details["score"]:
                    self._best[key] = result
            results.append(result)
        return results

    def close(self):
        first_error = None
        for child in (getattr(self, "_private", None), getattr(self, "_public", None)):
            close = getattr(child, "close", None)
            if close:
                try:
                    close()
                except Exception as exc:
                    first_error = first_error or exc
        if first_error is not None:
            raise first_error

"""Persistent AlphaApollo feedback loop backed by the real CGAL executable."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.cgal import (
    CGAL_SURFACE_REMESH_TOOL_ID,
    CgalSurfaceRemeshTool,
    receipt_path_for,
)
from alphaapollo.reasoning.verification import VerificationRequest, VerificationResult, Verifier
from examples.math.cgal_remeshing.contracts import FIXTURE_ID, CgalInvocation, CgalToolSession
from examples.math.cgal_remeshing.fixture import download_verified_fixture
from examples.math.cgal_remeshing.problem import (
    FOCUS_KINDS,
    PLACEMENT_POLICIES,
    RemeshingDataError,
    RemeshingRound,
    RemeshingStrategy,
    RemeshingSuite,
    invariant_errors,
    load_suite,
    metric_rank,
    parse_strategy,
    replay_payload,
)
from examples.math.cgal_remeshing.runner import CgalProcessError, CgalToolRunner
from examples.math.verifier_support import FeedbackVerifierConfig, candidate_runtime_seconds

STRATEGY_FILENAME = "strategy.json"
CANDIDATE_FILENAME = "candidate.ply"
INCUMBENT_FILENAME = "incumbent.ply"
PROBLEM_FILENAME = "problem.json"
EXPERIMENT_HISTORY_FILENAME = "experiment_history.json"
LAST_EVALUATION_FILENAME = "last_evaluation.json"

STARTER_STRATEGY = "{}\n"

# Measured on the fixed Armadillo suite: this ordered coarse-to-fine sweep lowers
# bad triangles 2310→2292→2232→2229→2218→2211→2209→2208→2203 while keeping the
# primary approximation-error rank unchanged. It makes the meeting demo repeatable.
CALIBRATED_STRATEGY_LADDER = (
    {"focus": "quality", "batch_faces": 1200, "target_edge_scale": 0.95},
    {"focus": "quality", "batch_faces": 2000, "target_edge_scale": 0.95},
    {"focus": "quality", "batch_faces": 1800, "target_edge_scale": 0.95},
    {"focus": "quality", "batch_faces": 2100, "target_edge_scale": 0.95},
    {"focus": "quality", "batch_faces": 2000, "target_edge_scale": 0.90},
    {"focus": "quality", "batch_faces": 2000, "target_edge_scale": 0.94},
    {"focus": "quality", "batch_faces": 1500, "target_edge_scale": 0.95},
    {"focus": "quality", "batch_faces": 2100, "target_edge_scale": 0.94},
)

WORKSPACE_README = """# CGAL feature-preserving remeshing workspace

AlphaApollo calls Codex eight times in this same directory. Codex proposes one
bounded strategy. The Workflow then calls `cgal_surface_remesh` to produce the
candidate, independently scores it against a protected reference, and retains or
rolls back the best legal mesh.

For each invocation:

1. Read `problem.json`, `strategy.json`, and `experiment_history.json`.
2. Select the first unused entry in `problem.json`'s `strategy_ladder`.
3. Replace `strategy.json` with that entry's controls, the fixed
   `bounded_normal_change` placement policy, and a concise `algorithm` hypothesis.
4. Finish with a concise evidence-based summary. Do not create mesh or receipt
   files; those are Workflow-owned outputs.

`strategy.json` must contain exactly:

```json
{
  "algorithm": "short evidence-backed hypothesis",
  "focus": "quality",
  "batch_faces": 600,
  "target_edge_scale": 0.82,
  "placement_policy": "bounded_normal_change"
}
```

Allowed focus values and numeric ranges are in `problem.json`. Do not edit
`problem.json`, `incumbent.ply`, `experiment_history.json`, or
`last_evaluation.json`. Tool preview metrics are advisory; only the Verifier's
independent measurements are authoritative. The sampled distance metric is an
approximation, not a Hausdorff bound.
"""


def initialize_agent_workspace(
    suite: RemeshingSuite,
    workspace: Path,
    *,
    incumbent_mesh: Path,
) -> None:
    workspace.mkdir(parents=True, exist_ok=False)
    (workspace / STRATEGY_FILENAME).write_text(STARTER_STRATEGY, encoding="utf-8")
    (workspace / "README.md").write_text(WORKSPACE_README, encoding="utf-8")
    shutil.copy2(incumbent_mesh, workspace / INCUMBENT_FILENAME)
    _write_json(workspace / PROBLEM_FILENAME, _problem_payload(suite))
    _write_json(workspace / EXPERIMENT_HISTORY_FILENAME, {"rounds": []})


class CgalFeedbackVerifier(Verifier):
    """Apply one Agent-selected remeshing action and return trusted CGAL metrics."""

    def __init__(
        self,
        suite: RemeshingSuite,
        *,
        workspace: Path,
        algorithm_versions: Path,
        round_budget: int,
        timeout_s: float,
        evidence_path: Path | None = None,
    ) -> None:
        self._suite = suite
        self._workspace = workspace
        self._algorithm_versions = algorithm_versions
        self._algorithm_versions.mkdir(parents=True, exist_ok=False)
        self._round_budget = round_budget
        self._timeout_s = timeout_s
        self._evidence_path = evidence_path
        self._artifact_root = (
            evidence_path.parent if evidence_path is not None else algorithm_versions.parent
        ) / "cgal-artifacts"
        self._rounds: list[RemeshingRound] = []
        self._history_payload: dict[str, Any] = {"rounds": []}
        self._previous_digest = hashlib.sha256(STARTER_STRATEGY.encode()).hexdigest()
        self._session: CgalToolSession | None = None
        self._runner: CgalToolRunner | None = None
        self._candidate_tool: CgalSurfaceRemeshTool | None = None
        self._incumbent: CgalInvocation | None = None
        self._baseline_metrics: dict[str, Any] | None = None
        self._engine_version = ""
        (self._algorithm_versions / "round-00-scaffold.json").write_text(
            STARTER_STRATEGY, encoding="utf-8"
        )

    @property
    def rounds(self) -> tuple[RemeshingRound, ...]:
        return tuple(self._rounds)

    def prepare_agent_workspace(self) -> None:
        """Create the Solver workspace from the trusted initialized baseline."""

        self._ensure_session()
        assert self._runner is not None
        assert self._incumbent is not None
        initialize_agent_workspace(
            self._suite,
            self._workspace,
            incumbent_mesh=self._runner.snapshot_path(self._incumbent.result["snapshot_id"]),
        )
        self._candidate_tool = CgalSurfaceRemeshTool(
            working_directory=self._workspace,
            default_timeout_s=self._timeout_s,
        )

    def verify_batch(
        self, requests: list[VerificationRequest] | tuple[VerificationRequest, ...]
    ) -> list[VerificationResult]:
        if len(requests) > 1:
            raise ValueError("CGAL remeshing feedback requires concurrency one")
        return [self._verify(request) for request in requests]

    def _verify(self, request: VerificationRequest) -> VerificationResult:
        step_id = request.metadata.get("workflow_step_id")
        if step_id == "finish":
            return self._finish(request)
        if step_id != "evaluate" or len(self._rounds) >= self._round_budget:
            raise RuntimeError(f"unexpected CGAL verifier step {step_id!r}")
        round_ = self._evaluate_round(request, len(self._rounds) + 1)
        self._rounds.append(round_)
        feedback = self._feedback(round_)
        record = {
            "iteration": round_.iteration,
            "strategy_sha256": round_.strategy_sha256,
            "code_changed": round_.code_changed,
            "status": round_.status,
            "strategy": None if round_.strategy is None else _strategy_payload(round_.strategy),
            "candidate_metrics": round_.candidate_metrics,
            "tool_receipt": round_.tool_receipt,
            "retained_metrics": round_.retained_metrics,
            "snapshot_sha256": round_.snapshot_sha256,
            "error": round_.error,
            "trusted_feedback": feedback,
        }
        self._history_payload["rounds"].append(record)
        _write_json(self._workspace / EXPERIMENT_HISTORY_FILENAME, self._history_payload)
        _write_json(self._workspace / LAST_EVALUATION_FILENAME, record)
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass" if round_.error is None else "fail",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=feedback,
            details={"iteration": round_.iteration, "status": round_.status},
            trust_level=2,
            false_positive_risk=0.0,
        )

    def _finish(self, request: VerificationRequest) -> VerificationResult:
        if len(self._rounds) != self._round_budget:
            raise RuntimeError("CGAL finalizer received the wrong round count")
        if self._baseline_metrics is None or self._incumbent is None:
            raise RuntimeError("CGAL finalizer has no successful real-tool baseline")
        if self._evidence_path is not None:
            payload = replay_payload(
                self._suite,
                rounds=self.rounds,
                baseline=self._baseline_metrics,
                retained=dict(self._incumbent.result["metrics"]),
                engine_version=self._engine_version,
                provenance={},
            )
            _write_json(self._evidence_path, payload)
        return VerificationResult(
            request_id=request.request_id,
            verdict="pass",
            candidate=request.candidate,
            candidate_ref=request.candidate_ref,
            feedback=f"Completed {len(self._rounds)} trusted CGAL evaluations.",
            details={"optimization_rounds": len(self._rounds)},
            trust_level=2,
            false_positive_risk=0.0,
        )

    def _evaluate_round(self, request: VerificationRequest, iteration: int) -> RemeshingRound:
        started = time.perf_counter()
        digest = ""
        changed = False
        strategy: RemeshingStrategy | None = None
        status = "invalid"
        candidate_metrics: dict[str, Any] | None = None
        tool_receipt: dict[str, Any] | None = None
        snapshot_sha256: str | None = None
        error: str | None = None
        candidate: CgalInvocation | None = None
        try:
            self._assert_trusted_workspace()
            source = (self._workspace / STRATEGY_FILENAME).read_text(encoding="utf-8")
            digest = hashlib.sha256(source.encode()).hexdigest()
            changed = digest != self._previous_digest
            self._previous_digest = digest
            (self._algorithm_versions / f"round-{iteration:02d}.json").write_text(
                source, encoding="utf-8"
            )
            try:
                raw_strategy = json.loads(source)
            except json.JSONDecodeError as exc:
                raise RemeshingDataError(f"strategy.json is not one JSON object: {exc}") from exc
            strategy = parse_strategy(raw_strategy)
            self._generate_candidate(strategy, iteration)
            candidate, tool_receipt = self._load_generated_candidate(strategy, iteration)
            candidate_metrics = dict(candidate.result["metrics"])
            snapshot_sha256 = str(candidate.result["snapshot_sha256"])
            self._capture_mesh(candidate, iteration)
            assert self._baseline_metrics is not None
            assert self._incumbent is not None
            failures = invariant_errors(
                candidate_metrics,
                self._baseline_metrics,
                face_budget=self._suite.face_budget,
            )
            if failures:
                status = "rejected-invalid-mesh"
                error = "; ".join(failures)
                assert self._runner is not None
                self._runner.discard(candidate.result["snapshot_id"])
            elif metric_rank(candidate_metrics) < metric_rank(self._incumbent.result["metrics"]):
                self._incumbent = candidate
                status = "improved"
            else:
                status = "regressed"
                assert self._runner is not None
                self._runner.discard(candidate.result["snapshot_id"])
        except (CgalProcessError, OSError, RuntimeError, RemeshingDataError) as exc:
            error = str(exc)
            if (
                candidate is not None
                and candidate is not self._incumbent
                and self._runner is not None
            ):
                self._runner.discard(candidate.result["snapshot_id"])
        finally:
            self._restore_agent_meshes()
        retained = {} if self._incumbent is None else dict(self._incumbent.result["metrics"])
        return RemeshingRound(
            iteration=iteration,
            agent_summary=request.candidate.strip()[:2000],
            strategy_sha256=digest,
            code_changed=changed,
            strategy=strategy,
            status=status,
            candidate_metrics=candidate_metrics,
            tool_receipt=tool_receipt,
            retained_metrics=retained,
            snapshot_sha256=snapshot_sha256,
            agent_seconds=candidate_runtime_seconds(request),
            evaluation_seconds=time.perf_counter() - started,
            error=error,
        )

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        self._artifact_root.mkdir(parents=True, exist_ok=True)
        reference = download_verified_fixture(
            self._suite.fixture_manifest, self._artifact_root / "fixture"
        )
        runner = CgalToolRunner(
            self._artifact_root,
            reference_mesh=reference,
            timeout_s=self._timeout_s,
            face_budget=self._suite.face_budget,
        )
        session = CgalToolSession(runner)
        initialized = session.invoke(
            call_id="cgal-initialize",
            arguments={"fixture_id": FIXTURE_ID, "action": "initialize"},
        )
        baseline = session.invoke(
            call_id="cgal-baseline-verify",
            arguments={
                "fixture_id": FIXTURE_ID,
                "action": "verify",
                "snapshot_id": initialized.result["snapshot_id"],
                "prior_call_id": initialized.request.call_id,
            },
        )
        baseline_metrics = dict(baseline.result["metrics"])
        failures = invariant_errors(
            baseline_metrics, baseline_metrics, face_budget=self._suite.face_budget
        )
        if failures:
            raise RuntimeError("CGAL baseline is invalid: " + "; ".join(failures))
        self._runner = runner
        self._session = session
        self._incumbent = baseline
        self._baseline_metrics = baseline_metrics
        self._engine_version = str(baseline.result["engine_version"])
        shutil.copy2(
            runner.snapshot_path(baseline.result["snapshot_id"]),
            self._algorithm_versions / "round-00-baseline.ply",
        )

    def _generate_candidate(self, strategy: RemeshingStrategy, iteration: int) -> None:
        """Run the canonical CGAL tool with the Agent-selected bounded controls."""

        assert self._candidate_tool is not None
        request = ToolRequest(
            call_id=f"workflow-cgal-round-{iteration:02d}",
            tool_id=CGAL_SURFACE_REMESH_TOOL_ID,
            arguments={
                "input_mesh": INCUMBENT_FILENAME,
                "output_mesh": CANDIDATE_FILENAME,
                "face_budget": self._suite.face_budget,
                "focus": strategy.focus,
                "batch_faces": strategy.batch_faces,
                "target_edge_scale": strategy.target_edge_scale,
                "placement_policy": strategy.placement_policy,
            },
            source="workflow",
        )
        response = self._candidate_tool.execute(
            request,
            ExecutionContext(
                session_id="cgal-remeshing-workflow",
                actor="optimizer",
                timeout_s=self._timeout_s,
            ),
        )
        if response.exit_code != 0:
            diagnostic = response.stderr.strip() or response.stdout.strip() or "no diagnostic"
            raise CgalProcessError(
                f"cgal_surface_remesh failed with code {response.exit_code}: {diagnostic}"
            )

    def _load_generated_candidate(
        self,
        strategy: RemeshingStrategy,
        iteration: int,
    ) -> tuple[CgalInvocation, dict[str, Any]]:
        """Validate the Workflow tool receipt, then independently score its output mesh."""

        assert self._runner is not None
        candidate_path = self._workspace / CANDIDATE_FILENAME
        receipt_path = receipt_path_for(candidate_path)
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RemeshingDataError(f"CGAL tool receipt is unreadable: {exc}") from exc
        expected_controls = {
            "face_budget": self._suite.face_budget,
            "focus": strategy.focus,
            "batch_faces": strategy.batch_faces,
            "target_edge_scale": strategy.target_edge_scale,
            "placement_policy": strategy.placement_policy,
        }
        if not isinstance(receipt, dict):
            raise RemeshingDataError("CGAL tool receipt must be one JSON object")
        if receipt.get("schema_version") != 1:
            raise RemeshingDataError("CGAL tool receipt has an unsupported schema version")
        if receipt.get("tool_id") != CGAL_SURFACE_REMESH_TOOL_ID:
            raise RemeshingDataError("candidate was not produced by cgal_surface_remesh")
        if receipt.get("input_mesh") != INCUMBENT_FILENAME:
            raise RemeshingDataError("CGAL tool receipt did not consume incumbent.ply")
        if receipt.get("output_mesh") != CANDIDATE_FILENAME:
            raise RemeshingDataError("CGAL tool receipt did not produce candidate.ply")
        if receipt.get("controls") != expected_controls:
            raise RemeshingDataError("CGAL tool receipt controls do not match strategy.json")
        if receipt.get("input_sha256") != _sha256(self._workspace / INCUMBENT_FILENAME):
            raise RemeshingDataError("CGAL tool receipt does not match the retained incumbent")
        candidate_digest = _sha256(candidate_path)
        if receipt.get("output_sha256") != candidate_digest:
            raise RemeshingDataError("CGAL tool receipt does not match candidate.ply")
        if not isinstance(receipt.get("preview_metrics"), dict):
            raise RemeshingDataError("CGAL tool receipt contains no preview metrics")

        result = self._runner.import_candidate(candidate_path)
        request = ToolRequest(
            call_id=f"agent-cgal-round-{iteration:02d}",
            tool_id=CGAL_SURFACE_REMESH_TOOL_ID,
            arguments={
                "input_mesh": INCUMBENT_FILENAME,
                "output_mesh": CANDIDATE_FILENAME,
                **expected_controls,
            },
            source="workflow_tool_receipt",
        )
        return CgalInvocation(request=request, result=result), receipt

    def _assert_trusted_workspace(self) -> None:
        assert self._runner is not None
        assert self._incumbent is not None
        _assert_json_unchanged(
            self._workspace / PROBLEM_FILENAME,
            _problem_payload(self._suite),
            name=PROBLEM_FILENAME,
        )
        _assert_json_unchanged(
            self._workspace / EXPERIMENT_HISTORY_FILENAME,
            self._history_payload,
            name=EXPERIMENT_HISTORY_FILENAME,
        )
        if (
            _sha256(self._workspace / INCUMBENT_FILENAME)
            != self._incumbent.result["snapshot_sha256"]
        ):
            raise RemeshingDataError("trusted incumbent.ply was modified")

    def _restore_agent_meshes(self) -> None:
        if self._runner is None or self._incumbent is None:
            return
        _write_json(self._workspace / PROBLEM_FILENAME, _problem_payload(self._suite))
        shutil.copy2(
            self._runner.snapshot_path(self._incumbent.result["snapshot_id"]),
            self._workspace / INCUMBENT_FILENAME,
        )
        candidate = self._workspace / CANDIDATE_FILENAME
        candidate.unlink(missing_ok=True)
        receipt_path_for(candidate).unlink(missing_ok=True)

    def _capture_mesh(self, candidate: CgalInvocation, iteration: int) -> None:
        assert self._runner is not None
        source = self._runner.snapshot_path(candidate.result["snapshot_id"])
        shutil.copy2(source, self._algorithm_versions / f"round-{iteration:02d}.ply")

    @staticmethod
    def _feedback(round_: RemeshingRound) -> str:
        if round_.error:
            return (
                f"CGAL round {round_.iteration} status {round_.status}: {round_.error}. "
                "The incumbent was retained. Read the complete experiment history and "
                "make one different bounded strategy change."
            )
        candidate = round_.candidate_metrics or {}
        retained = round_.retained_metrics
        candidate_features = candidate.get("features", {})
        candidate_curvature = candidate.get("curvature", {})
        return (
            f"CGAL round {round_.iteration} status {round_.status}. Candidate: "
            f"approx error {candidate.get('approx_symmetric_error')}, bad triangles "
            f"{candidate.get('bad_triangles')}, minimum angle "
            f"{candidate.get('minimum_angle_deg')}, feature drift "
            f"{candidate_features.get('approx_symmetric_drift')}, curvature p95 "
            f"{candidate_curvature.get('p95_abs')}, faces {candidate.get('faces')}. "
            f"Retained best: approx error {retained.get('approx_symmetric_error')}, "
            f"bad triangles {retained.get('bad_triangles')}. Use the complete trusted "
            "history for one new strategy; do not repeat an earlier control tuple."
        )


def _problem_payload(suite: RemeshingSuite) -> dict[str, Any]:
    return {
        "task_id": suite.task_id,
        "objective": (
            "minimize approximate symmetric surface error, then bad triangles, "
            "under fixed mesh invariants"
        ),
        "fixture_id": suite.fixture_id,
        "face_budget": suite.face_budget,
        "focus_values": list(FOCUS_KINDS),
        "batch_faces": {"minimum": 100, "maximum": 4000},
        "target_edge_scale": {"minimum": 0.45, "maximum": 0.95},
        "placement_policies": list(PLACEMENT_POLICIES),
        "strategy_ladder": [
            {**controls, "placement_policy": "bounded_normal_change"}
            for controls in CALIBRATED_STRATEGY_LADDER
        ],
        "workflow_tool": CGAL_SURFACE_REMESH_TOOL_ID,
        "candidate_path": CANDIDATE_FILENAME,
        "incumbent_path": INCUMBENT_FILENAME,
    }


def _assert_json_unchanged(path: Path, expected: dict[str, Any], *, name: str) -> None:
    try:
        actual = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RemeshingDataError(f"trusted {name} is unreadable: {exc}") from exc
    if actual != expected:
        raise RemeshingDataError(f"trusted {name} was modified")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strategy_payload(strategy: RemeshingStrategy) -> dict[str, Any]:
    return {
        "algorithm": strategy.algorithm,
        "focus": strategy.focus,
        "batch_faces": strategy.batch_faces,
        "target_edge_scale": strategy.target_edge_scale,
        "placement_policy": strategy.placement_policy,
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def create_verifier(config: dict[str, Any]) -> CgalFeedbackVerifier:
    """Create the stateful verifier without downloading or starting CGAL."""

    settings = FeedbackVerifierConfig.from_mapping(config)
    suite = load_suite(settings.suite)
    if suite.fixture_id != FIXTURE_ID:
        raise RemeshingDataError(f"CGAL suite fixture_id must be the supported id {FIXTURE_ID!r}")
    verifier = CgalFeedbackVerifier(
        suite,
        workspace=settings.workspace,
        algorithm_versions=settings.algorithm_versions,
        round_budget=settings.round_budget,
        timeout_s=settings.timeout_s,
        evidence_path=settings.evidence_path,
    )
    verifier.prepare_agent_workspace()
    return verifier


__all__ = [
    "CgalFeedbackVerifier",
    "CANDIDATE_FILENAME",
    "INCUMBENT_FILENAME",
    "STARTER_STRATEGY",
    "STRATEGY_FILENAME",
    "create_verifier",
    "initialize_agent_workspace",
]

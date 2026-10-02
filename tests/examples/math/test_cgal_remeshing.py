"""Contract and process-boundary tests for the CGAL remeshing example."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.execution.tools import ToolCatalog
from alphaapollo.common.execution.tools.cgal import (
    CGAL_SURFACE_REMESH_SPEC,
    CGAL_SURFACE_REMESH_TOOL_ID,
)
from alphaapollo.reasoning.verification import VerificationRequest
from alphaapollo.workflows.config import load_workflow_config
from examples.math.cgal_remeshing.contracts import (
    CGAL_REMESH_SPEC,
    FIXTURE_ID,
    TOOL_ID,
    CgalToolSession,
)
from examples.math.cgal_remeshing.problem import (
    RemeshingDataError as StrategyError,
)
from examples.math.cgal_remeshing.problem import (
    RemeshingRound,
    invariant_errors,
    load_suite,
    metric_rank,
    parse_strategy,
)
from examples.math.cgal_remeshing.runner import CgalProcessError, CgalToolRunner
from examples.math.cgal_remeshing.smoke import write_small_fixture
from examples.math.cgal_remeshing.verifier import CgalFeedbackVerifier

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SUITE_PATH = REPOSITORY_ROOT / "examples" / "math" / "cgal_remeshing" / "instances" / "suite.json"
WORKFLOW_PATH = REPOSITORY_ROOT / "examples" / "math" / "cgal_remeshing" / "workflow.yaml"


class RecordingRunner:
    """Return valid results while exposing whether policy failures reached execution."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.discarded: list[str] = []

    def invoke(self, request: Mapping[str, Any]) -> dict[str, Any]:
        copied = dict(request)
        self.requests.append(copied)
        sequence = len(self.requests)
        snapshot_id = (
            f"mesh-{sequence:02d}"
            if copied["action"] in {"initialize", "rebalance"}
            else str(copied["snapshot_id"])
        )
        return {
            "status": "VERIFIED" if copied["action"] == "verify" else "COMPLETED",
            "snapshot_id": snapshot_id,
            "snapshot_sha256": f"digest-{sequence}",
            "metrics": {"faces": 50_000},
            "engine_version": "CGAL 6.1.1",
            "hotspots": [{"kind": "head", "token": f"head:round-{sequence}"}],
            "donors": [{"kind": "flat", "token": f"flat:round-{sequence}"}],
        }

    def discard(self, snapshot_id: str) -> None:
        self.discarded.append(snapshot_id)


def test_suite_and_strategy_have_one_strict_bounded_contract() -> None:
    suite = load_suite(SUITE_PATH)
    raw_strategy = {
        "algorithm": "repair the worst triangle-quality region",
        "focus": "quality",
        "batch_faces": 600,
        "target_edge_scale": 0.82,
        "placement_policy": "bounded_normal_change",
    }
    strategy = parse_strategy(raw_strategy)

    assert suite.face_budget == 50_000
    assert len(suite.sha256) == 64
    assert strategy.batch_faces == 600
    with pytest.raises(StrategyError, match="fields must be exactly"):
        parse_strategy({**raw_strategy, "unexpected": True})


def test_packaged_workflow_exposes_cgal_directly_to_the_solver() -> None:
    workflow = load_workflow_config(WORKFLOW_PATH)

    optimizer = next(role for role in workflow.roles if role.id == "optimizer")
    verifier = next(role for role in workflow.roles if role.id == "verifier")
    assert optimizer.tools == (CGAL_SURFACE_REMESH_TOOL_ID,)
    assert verifier.tools == ()


def test_finalizer_refuses_to_publish_a_toolless_round(tmp_path: Path) -> None:
    verifier = CgalFeedbackVerifier(
        load_suite(SUITE_PATH),
        workspace=tmp_path / "agent",
        algorithm_versions=tmp_path / "versions",
        round_budget=1,
        timeout_s=30,
    )
    verifier._rounds.append(
        RemeshingRound(
            iteration=1,
            agent_summary="",
            strategy_sha256="",
            code_changed=False,
            strategy=None,
            status="invalid",
            candidate_metrics=None,
            tool_receipt=None,
            retained_metrics={},
            snapshot_sha256=None,
            agent_seconds=1.0,
            evaluation_seconds=1.0,
            error="external agent failed",
        )
    )

    with pytest.raises(RuntimeError, match="tool-less rounds: 1"):
        verifier._finish(VerificationRequest(request_id="finish", problem="p", candidate=""))


def test_metric_rank_and_invariants_prefer_legal_lower_error() -> None:
    baseline = {
        "connected_components": 1,
        "boundary_cycles": 0,
        "euler_characteristic": 2,
        "faces": 50_000,
        "degenerate_triangles": 0,
        "self_intersects": False,
        "approx_symmetric_error": 0.2,
        "bad_triangles": 100,
        "minimum_angle_deg": 2.0,
        "features": {
            "reference_sharp_edges": 120,
            "candidate_sharp_edges": 100,
            "approx_symmetric_drift": 0.01,
        },
        "curvature": {
            "mean_abs": 0.1,
            "p95_abs": 0.2,
            "max_abs": 0.3,
            "non_finite_vertices": 0,
        },
    }
    improved = dict(baseline, approx_symmetric_error=0.19, bad_triangles=120)

    assert invariant_errors(improved, baseline, face_budget=50_000) == []
    assert metric_rank(improved) < metric_rank(baseline)
    assert invariant_errors(
        dict(improved, faces=49_998, self_intersects=True),
        baseline,
        face_budget=50_000,
    ) == [
        "face count is 49998, expected 50000",
        "candidate is self-intersecting or missing the self-intersection audit",
    ]

    drifted = dict(
        improved,
        features={**improved["features"], "approx_symmetric_drift": 0.011},
    )
    assert invariant_errors(drifted, baseline, face_budget=50_000) == [
        "approximate sharp-feature drift is 0.011, exceeding baseline limit 0.0105"
    ]


def test_small_real_tool_fixture_is_deterministic_and_closed(tmp_path: Path) -> None:
    first = tmp_path / "first.off"
    second = tmp_path / "second.off"
    write_small_fixture(first)
    write_small_fixture(second)

    assert first.read_bytes() == second.read_bytes()
    lines = first.read_text(encoding="utf-8").splitlines()
    assert lines[:2] == ["OFF", "218 432 0"]
    assert len(lines) == 2 + 218 + 432


def _initialize(session: CgalToolSession, call_id: str = "call-1") -> None:
    session.invoke(
        call_id=call_id,
        arguments={"fixture_id": FIXTURE_ID, "action": "initialize"},
    )


def test_agent_tool_spec_is_model_visible_and_has_closed_bounded_schema() -> None:
    catalog = ToolCatalog((CGAL_SURFACE_REMESH_SPEC,))

    assert [spec.tool_id for spec in catalog.list_specs()] == [CGAL_SURFACE_REMESH_TOOL_ID]
    assert CGAL_SURFACE_REMESH_SPEC.model_visible is True
    assert CGAL_SURFACE_REMESH_SPEC.parameters["additionalProperties"] is False
    assert set(CGAL_SURFACE_REMESH_SPEC.parameters["required"]) == {
        "input_mesh",
        "output_mesh",
        "face_budget",
        "focus",
        "batch_faces",
        "target_edge_scale",
        "placement_policy",
    }
    properties = CGAL_SURFACE_REMESH_SPEC.parameters["properties"]
    batch_faces = properties["batch_faces"]
    assert {key: batch_faces[key] for key in ("type", "minimum", "maximum")} == {
        "type": "integer",
        "minimum": 100,
        "maximum": 4000,
    }
    assert "not the output face count" in batch_faces["description"]
    assert CGAL_REMESH_SPEC.model_visible is False
    assert ToolCatalog((CGAL_REMESH_SPEC,)).list_specs() == ()
    assert ToolCatalog((CGAL_REMESH_SPEC,)).get(TOOL_ID) is CGAL_REMESH_SPEC


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"fixture_id": FIXTURE_ID, "action": "analyze"}, "first CGAL call"),
        (
            {
                "fixture_id": FIXTURE_ID,
                "action": "initialize",
                "prior_call_id": "fabricated",
            },
            "first CGAL call",
        ),
    ],
)
def test_first_call_must_be_unlinked_initialize(arguments: dict[str, Any], message: str) -> None:
    runner = RecordingRunner()
    session = CgalToolSession(runner)

    with pytest.raises(ValueError, match=message):
        session.invoke(call_id="call-1", arguments=arguments)

    assert runner.requests == []


def test_duplicate_call_id_and_forged_prior_snapshot_are_rejected_before_execution() -> None:
    runner = RecordingRunner()
    session = CgalToolSession(runner)
    _initialize(session)

    with pytest.raises(ValueError, match="duplicate CGAL call_id"):
        session.invoke(
            call_id="call-1",
            arguments={"fixture_id": FIXTURE_ID, "action": "initialize"},
        )
    with pytest.raises(ValueError, match="immediate prior call 'call-1'"):
        session.invoke(
            call_id="call-2",
            arguments={
                "fixture_id": FIXTURE_ID,
                "action": "analyze",
                "snapshot_id": "mesh-01",
                "prior_call_id": "fabricated",
            },
        )
    with pytest.raises(ValueError, match="current snapshot 'mesh-01'"):
        session.invoke(
            call_id="call-2",
            arguments={
                "fixture_id": FIXTURE_ID,
                "action": "analyze",
                "snapshot_id": "mesh-forged",
                "prior_call_id": "call-1",
            },
        )

    assert len(runner.requests) == 1


def test_rebalance_requires_every_control_and_current_feedback_tokens() -> None:
    runner = RecordingRunner()
    session = CgalToolSession(runner)
    _initialize(session)
    base = {
        "fixture_id": FIXTURE_ID,
        "action": "rebalance",
        "snapshot_id": "mesh-01",
        "prior_call_id": "call-1",
        "focus_token": "head:round-1",
        "donor_token": "flat:round-1",
        "batch_faces": 500,
        "target_edge_scale": 0.75,
        "placement_policy": "bounded_normal_change",
    }

    for field in (
        "focus_token",
        "donor_token",
        "batch_faces",
        "target_edge_scale",
        "placement_policy",
    ):
        incomplete = dict(base)
        incomplete.pop(field)
        with pytest.raises(ValueError, match=f"rebalance request is missing:.*{field}"):
            session.invoke(call_id=f"missing-{field}", arguments=incomplete)

    forged = dict(base, focus_token="head:fabricated")
    with pytest.raises(ValueError, match="focus_token was not issued"):
        session.invoke(call_id="forged-token", arguments=forged)
    assert len(runner.requests) == 1


def test_feedback_token_expires_after_immediate_next_result() -> None:
    runner = RecordingRunner()
    session = CgalToolSession(runner)
    _initialize(session)
    session.invoke(
        call_id="call-2",
        arguments={
            "fixture_id": FIXTURE_ID,
            "action": "analyze",
            "snapshot_id": "mesh-01",
            "prior_call_id": "call-1",
        },
    )

    with pytest.raises(ValueError, match="focus_token was not issued"):
        session.invoke(
            call_id="call-3",
            arguments={
                "fixture_id": FIXTURE_ID,
                "action": "rebalance",
                "snapshot_id": "mesh-01",
                "prior_call_id": "call-2",
                "focus_token": "head:round-1",
                "donor_token": "flat:round-2",
                "batch_faces": 500,
                "target_edge_scale": 0.75,
                "placement_policy": "bounded_normal_change",
            },
        )

    assert len(runner.requests) == 2


def _make_runner(
    tmp_path: Path, script_body: str, *, reference_inside_workspace: bool = True
) -> tuple[CgalToolRunner, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    reference = (
        workspace / "reference.ply" if reference_inside_workspace else tmp_path / "outside.ply"
    )
    reference.write_bytes(b"reference mesh")
    script = tmp_path / "fake_cgal.py"
    script.write_text(script_body, encoding="utf-8")
    runner = CgalToolRunner(
        workspace,
        reference_mesh=reference,
        command=(sys.executable, str(script), str(workspace)),
        timeout_s=5,
    )
    return runner, workspace


def _success_script(*, digest: str | None = None, write_output: bool = True) -> str:
    return f"""
import hashlib
import json
import pathlib
import sys

request = json.load(sys.stdin)
output = request.get("output_path")
if output is not None and {write_output!r}:
    pathlib.Path(output).write_bytes(b"candidate mesh")
result = {{
    "status": "COMPLETED",
    "engine_version": "CGAL 6.1.1",
    "metrics": {{"faces": 50000}},
    "hotspots": [{{"kind": "head"}}],
    "donors": [{{"kind": "flat"}}],
}}
if {digest!r} is not None:
    result["snapshot_sha256"] = {digest!r}
print(json.dumps(result))
"""


@pytest.mark.parametrize(
    ("script_body", "message"),
    [
        ("import sys; print('not-json')", "malformed JSON"),
        ("import sys; print('CGAL crashed', file=sys.stderr); raise SystemExit(7)", "code 7"),
        (_success_script(write_output=False), "without writing its candidate mesh"),
        (_success_script(digest="0" * 64), "digest does not match"),
    ],
)
def test_runner_fails_closed_on_untrustworthy_process_results(
    tmp_path: Path, script_body: str, message: str
) -> None:
    runner, _ = _make_runner(tmp_path, script_body)

    with pytest.raises(CgalProcessError, match=message):
        runner.invoke({"action": "initialize"})


def test_runner_publishes_digest_bound_snapshot_and_feedback(tmp_path: Path) -> None:
    runner, workspace = _make_runner(tmp_path, _success_script())

    result = runner.invoke({"action": "initialize"})

    snapshot = workspace / "candidate-01.ply"
    expected_digest = hashlib.sha256(b"candidate mesh").hexdigest()
    assert result["snapshot_id"] == "mesh-01"
    assert result["snapshot_sha256"] == expected_digest
    assert runner.snapshot_path("mesh-01") == snapshot
    assert result["hotspots"] == [{"kind": "head", "token": f"head:{expected_digest[:16]}"}]
    assert result["donors"] == [{"kind": "flat", "token": f"flat:{expected_digest[:16]}"}]


def test_reject_last_candidate_discards_it_and_restores_parent_tokens() -> None:
    runner = RecordingRunner()
    session = CgalToolSession(runner)
    _initialize(session)
    candidate = session.invoke(
        call_id="call-2",
        arguments={
            "fixture_id": FIXTURE_ID,
            "action": "rebalance",
            "snapshot_id": "mesh-01",
            "prior_call_id": "call-1",
            "focus_token": "head:round-1",
            "donor_token": "flat:round-1",
            "batch_faces": 500,
            "target_edge_scale": 0.75,
            "placement_policy": "bounded_normal_change",
        },
    )

    assert session.reject_last_candidate() == candidate
    assert runner.discarded == ["mesh-02"]
    session.invoke(
        call_id="call-3",
        arguments={
            "fixture_id": FIXTURE_ID,
            "action": "rebalance",
            "snapshot_id": "mesh-01",
            "prior_call_id": "call-1",
            "focus_token": "head:round-1",
            "donor_token": "flat:round-1",
            "batch_faces": 500,
            "target_edge_scale": 0.75,
            "placement_policy": "bounded_normal_change",
        },
    )


def test_reject_candidate_unwinds_verification_tail_and_next_round_continues() -> None:
    runner = RecordingRunner()
    session = CgalToolSession(runner)
    _initialize(session)
    candidate = session.invoke(
        call_id="call-2",
        arguments={
            "fixture_id": FIXTURE_ID,
            "action": "rebalance",
            "snapshot_id": "mesh-01",
            "prior_call_id": "call-1",
            "focus_token": "head:round-1",
            "donor_token": "flat:round-1",
            "batch_faces": 500,
            "target_edge_scale": 0.75,
            "placement_policy": "bounded_normal_change",
        },
    )
    verified = session.invoke(
        call_id="call-2-verify",
        arguments={
            "fixture_id": FIXTURE_ID,
            "action": "verify",
            "snapshot_id": "mesh-02",
            "prior_call_id": "call-2",
        },
    )
    assert verified.result["snapshot_sha256"] != candidate.result["snapshot_sha256"]

    assert session.reject_candidate(candidate) is candidate
    assert runner.discarded == ["mesh-02"]
    assert [item.request.call_id for item in session.history] == ["call-1"]
    session.invoke(
        call_id="call-3",
        arguments={
            "fixture_id": FIXTURE_ID,
            "action": "rebalance",
            "snapshot_id": "mesh-01",
            "prior_call_id": "call-1",
            "focus_token": "head:round-1",
            "donor_token": "flat:round-1",
            "batch_faces": 300,
            "target_edge_scale": 0.8,
            "placement_policy": "bounded_normal_change",
        },
    )


def test_runner_rejects_reference_mesh_outside_workspace(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reference_mesh must be inside"):
        _make_runner(tmp_path, _success_script(), reference_inside_workspace=False)

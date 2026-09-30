"""BIO-PR-22 retrieval: the ranking, then the same contract through the model.

The constructed snapshot follows the shape frozen in
`docs/apollo-bio/yiming-tool-handoff.md`. One captured PubMed snapshot is replayed
offline so the acceptance path uses real public records rather than only invented ones.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, NamedTuple

import anyio
import pytest

from alphaapollo.common.environment.bio import build_bio_tool_bridge
from alphaapollo.common.execution import (
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.bio import (
    BIO_TOOL_SPECS,
    RETRIEVAL_TOOL_ID,
    SNAPSHOT_MEDIA_TYPE,
    BioRetrieveInput,
    BioScientificToolExecutor,
    EvidenceRetriever,
    EvidenceSnapshot,
    SnapshotUnavailableError,
    create_retrieval_sandbox,
)
from alphaapollo.common.execution.tools.bio.mcp import build_bio_mcp_server
from alphaapollo.common.execution.tools.bio.retrieval import BioRetrieveResult
from alphaapollo.common.execution.tools.bio.retrieval_sandbox import _RETRIEVAL_INTERPRETER
from alphaapollo.common.execution.tools.schemas import ToolCallRecord

CAPTURED_SNAPSHOT = Path(__file__).parent / "fixtures" / "pubmed-evidence-snapshot.jsonl"
# Pins the fixture by content: editing the captured corpus must fail loudly.
CAPTURED_SNAPSHOT_DIGEST = "sha256:f43f32fde7427cd0e05ffec7536830610f443236c0df9de52aa03494b3119d2b"
PROVIDER = "constructed-fixture"
REVISION = "constructed-snapshot-v1"
QUERY_DIGEST = f"sha256:{'b' * 64}"
CANDIDATES = ("PERT_A", "PERT_B")


def _line(
    record_id: str,
    candidate_id: str,
    evidence_kind: str,
    *,
    score: float,
    url: str | None = "https://example.invalid/record",
    published_at: str | None = "2025",
) -> dict[str, Any]:
    line = {
        "record_id": record_id,
        "candidate_id": candidate_id,
        "evidence_kind": evidence_kind,
        "title": f"Constructed evidence for {candidate_id}",
        "summary": "Constructed test content; not biological evidence.",
        "source_id": f"constructed:{record_id}",
        "retrieval_score": score,
    }
    if url is not None:
        line["source_url"] = url
    if published_at is not None:
        line["published_at"] = published_at
    return line


def _snapshot_lines() -> list[dict[str, Any]]:
    """PERT_A matches two kinds; PERT_B matches none, so a no-match pair always exists."""

    return [
        _line("REC-002", "PERT_A", "gene", score=0.7),
        _line("REC-001", "PERT_A", "gene", score=0.9),
        _line("REC-003", "PERT_A", "literature", score=0.5),
        _line("REC-004", "PERT_A", "gene", score=0.9),
    ]


def _payload(lines: list[dict[str, Any]] | None = None) -> bytes:
    rows = _snapshot_lines() if lines is None else lines
    return ("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n").encode()


def _digest(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _snapshot(lines: list[dict[str, Any]] | None = None) -> EvidenceSnapshot:
    payload = _payload(lines)
    return EvidenceSnapshot.from_jsonl(
        payload,
        provider=PROVIDER,
        revision=REVISION,
        digest=f"sha256:{hashlib.sha256(payload).hexdigest()}",
        query_digest=QUERY_DIGEST,
    )


# --- the model-visible request ------------------------------------------------------


def test_the_tool_declares_exactly_the_arguments_a_model_may_supply() -> None:
    spec = next(spec for spec in BIO_TOOL_SPECS if spec.tool_id == RETRIEVAL_TOOL_ID)

    assert set(spec.parameters["properties"]) == {
        "candidate_ids",
        "evidence_kinds",
        "max_records_per_candidate",
    }
    assert spec.parameters["required"] == ("candidate_ids", "evidence_kinds")
    assert spec.parameters["additionalProperties"] is False
    forbidden = {"provider", "snapshot_id", "query", "index_path", "url", "source_url"}
    assert not forbidden.intersection(spec.parameters["properties"])


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"candidate_ids": [], "evidence_kinds": ["gene"]}, "empty candidates"),
        ({"candidate_ids": ["A", "A"], "evidence_kinds": ["gene"]}, "duplicate candidates"),
        ({"candidate_ids": ["A"], "evidence_kinds": []}, "empty kinds"),
        ({"candidate_ids": ["A"], "evidence_kinds": ["gene", "gene"]}, "duplicate kinds"),
        ({"candidate_ids": ["A"], "evidence_kinds": ["genome"]}, "unknown kind"),
        ({"candidate_ids": [""], "evidence_kinds": ["gene"]}, "blank candidate"),
        (
            {"candidate_ids": ["A"], "evidence_kinds": ["gene"], "max_records_per_candidate": 0},
            "below the bound",
        ),
        (
            {"candidate_ids": ["A"], "evidence_kinds": ["gene"], "max_records_per_candidate": 21},
            "above the bound",
        ),
        (
            {"candidate_ids": ["A"], "evidence_kinds": ["gene"], "provider": "pubmed"},
            "hidden provider",
        ),
        (
            {"candidate_ids": ["A"], "evidence_kinds": ["gene"], "query": "STAT1"},
            "hidden query",
        ),
    ],
)
def test_the_request_model_refuses_invalid_or_hidden_arguments(arguments, reason: str) -> None:
    with pytest.raises(ValueError):
        BioRetrieveInput.model_validate(arguments)
    assert reason


def test_the_published_record_bound_matches_the_catalog() -> None:
    declared = BioRetrieveInput.model_json_schema()["properties"]["max_records_per_candidate"]

    assert (declared["minimum"], declared["maximum"]) == (1, 20)


# --- ranking over a bound snapshot --------------------------------------------------


def test_every_requested_candidate_and_kind_reports_a_disposition() -> None:
    result = EvidenceRetriever(_snapshot()).retrieve(
        candidate_ids=["PERT_A", "PERT_B"],
        evidence_kinds=["literature", "gene"],
        max_records_per_candidate=5,
    )

    reported = [
        (row["candidate_id"], row["evidence_kind"], row["status"])
        for row in result["candidate_dispositions"]
    ]
    assert reported == [
        ("PERT_A", "literature", "matched"),
        ("PERT_A", "gene", "matched"),
        ("PERT_B", "literature", "no_match"),
        ("PERT_B", "gene", "no_match"),
    ]


def test_records_are_ordered_by_score_then_record_id() -> None:
    result = EvidenceRetriever(_snapshot()).retrieve(
        candidate_ids=["PERT_A"],
        evidence_kinds=["gene"],
        max_records_per_candidate=5,
    )

    # REC-001 and REC-004 tie at 0.9, so the record ID breaks the tie deterministically.
    assert [row["record_id"] for row in result["rows"]] == ["REC-001", "REC-004", "REC-002"]


def test_candidates_follow_the_request_and_kinds_follow_the_catalog() -> None:
    """Two requests differing only in how kinds were listed stay comparable."""

    retriever = EvidenceRetriever(_snapshot())
    first = retriever.retrieve(
        candidate_ids=["PERT_B", "PERT_A"],
        evidence_kinds=["gene", "literature"],
        max_records_per_candidate=5,
    )
    second = retriever.retrieve(
        candidate_ids=["PERT_B", "PERT_A"],
        evidence_kinds=["literature", "gene"],
        max_records_per_candidate=5,
    )

    assert first == second
    assert [row["candidate_id"] for row in first["candidate_dispositions"]][:2] == [
        "PERT_B",
        "PERT_B",
    ]
    assert [row["evidence_kind"] for row in first["candidate_dispositions"]][:2] == [
        "literature",
        "gene",
    ]


@pytest.mark.parametrize("seed", [1, 7, 99])
def test_a_shuffled_snapshot_produces_the_same_ranking(seed: int) -> None:
    ordered = _snapshot_lines()
    shuffled = list(ordered)
    random.Random(seed).shuffle(shuffled)

    expected = EvidenceRetriever(_snapshot(ordered)).retrieve(
        candidate_ids=["PERT_A", "PERT_B"],
        evidence_kinds=["gene", "literature"],
        max_records_per_candidate=5,
    )
    actual = EvidenceRetriever(_snapshot(shuffled)).retrieve(
        candidate_ids=["PERT_A", "PERT_B"],
        evidence_kinds=["gene", "literature"],
        max_records_per_candidate=5,
    )

    assert [row["record_id"] for row in actual["rows"]] == [
        row["record_id"] for row in expected["rows"]
    ]
    assert actual["candidate_dispositions"] == expected["candidate_dispositions"]


def test_the_record_bound_is_applied_per_candidate_and_kind() -> None:
    result = EvidenceRetriever(_snapshot()).retrieve(
        candidate_ids=["PERT_A"],
        evidence_kinds=["gene", "literature"],
        max_records_per_candidate=1,
    )

    counts = {
        (row["candidate_id"], row["evidence_kind"]): row["record_count"]
        for row in result["candidate_dispositions"]
    }
    assert counts == {("PERT_A", "gene"): 1, ("PERT_A", "literature"): 1}
    assert result["record_count"] == 2


def test_the_result_names_the_snapshot_and_query_it_was_drawn_from() -> None:
    snapshot = _snapshot()
    result = EvidenceRetriever(snapshot).retrieve(
        candidate_ids=["PERT_A"], evidence_kinds=["gene"], max_records_per_candidate=5
    )

    assert result["provider"] == PROVIDER
    assert result["snapshot_revision"] == REVISION
    assert result["snapshot_digest"] == snapshot.digest
    assert result["query_digest"] == QUERY_DIGEST
    assert result["ranking_revision"] == "apollo-bio-retrieval-v1"


def test_every_returned_record_carries_a_citation() -> None:
    result = EvidenceRetriever(_snapshot()).retrieve(
        candidate_ids=["PERT_A"],
        evidence_kinds=["gene", "literature"],
        max_records_per_candidate=5,
    )

    assert result["rows"]
    for row in result["rows"]:
        assert row["source_id"]
        assert row["record_id"]


def test_one_public_record_may_support_several_candidates() -> None:
    """A real corpus reuses a record across candidates; that is not a corrupt snapshot."""

    shared = [
        _line("REC-SHARED", "PERT_A", "gene", score=0.9),
        _line("REC-SHARED", "PERT_B", "gene", score=0.8),
    ]

    result = EvidenceRetriever(_snapshot(shared)).retrieve(
        candidate_ids=["PERT_A", "PERT_B"],
        evidence_kinds=["gene"],
        max_records_per_candidate=5,
    )

    assert [(row["candidate_id"], row["record_id"]) for row in result["rows"]] == [
        ("PERT_A", "REC-SHARED"),
        ("PERT_B", "REC-SHARED"),
    ]


# --- a failure is never dressed as a no-match ---------------------------------------


def test_one_bad_line_refuses_the_snapshot_rather_than_being_skipped() -> None:
    """Silently dropping a line would report a smaller corpus as if it were complete."""

    good = json.dumps(_line("REC-001", "PERT_A", "gene", score=0.9), sort_keys=True)
    payload = (
        good + "\n" + '{"record_id": \n' + good.replace("REC-001", "REC-002") + "\n"
    ).encode()

    with pytest.raises(SnapshotUnavailableError, match="line 2 is not JSON"):
        EvidenceSnapshot.from_jsonl(
            payload,
            provider=PROVIDER,
            revision=REVISION,
            digest="sha256:x",
            query_digest=QUERY_DIGEST,
        )


def test_one_non_object_line_refuses_the_snapshot_rather_than_being_skipped() -> None:
    good = json.dumps(_line("REC-001", "PERT_A", "gene", score=0.9), sort_keys=True)
    payload = (good + "\n" + '["not an object"]' + "\n").encode()

    with pytest.raises(SnapshotUnavailableError, match="line 2 is not an object"):
        EvidenceSnapshot.from_jsonl(
            payload,
            provider=PROVIDER,
            revision=REVISION,
            digest="sha256:x",
            query_digest=QUERY_DIGEST,
        )


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (b"", "no records"),
        (b"   \n\n", "no records"),
        (b'{"record_id": ', "not JSON"),
        (b'["not", "an", "object"]', "not an object"),
        (b"\xff\xfe not utf-8", "not valid UTF-8"),
    ],
)
def test_an_unreadable_snapshot_raises_instead_of_reporting_no_match(payload, reason) -> None:
    with pytest.raises(SnapshotUnavailableError):
        EvidenceSnapshot.from_jsonl(
            payload,
            provider=PROVIDER,
            revision=REVISION,
            digest="sha256:x",
            query_digest=QUERY_DIGEST,
        )
    assert reason


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda row: row | {"label": True}, id="unknown-field"),
        pytest.param(lambda row: {k: v for k, v in row.items() if k != "source_id"}, id="missing"),
        pytest.param(lambda row: row | {"retrieval_score": float("inf")}, id="infinite-score"),
        pytest.param(lambda row: row | {"retrieval_score": "high"}, id="non-numeric-score"),
        pytest.param(lambda row: row | {"evidence_kind": "rumour"}, id="unknown-kind"),
        pytest.param(lambda row: row | {"title": ""}, id="empty-title"),
    ],
)
def test_a_malformed_record_refuses_the_whole_snapshot(mutate) -> None:
    lines = _snapshot_lines()
    lines[0] = mutate(lines[0])

    with pytest.raises(SnapshotUnavailableError):
        _snapshot(lines)


def test_a_repeated_record_for_one_candidate_refuses_the_snapshot() -> None:
    duplicate = [
        _line("REC-001", "PERT_A", "gene", score=0.9),
        _line("REC-001", "PERT_A", "gene", score=0.4),
    ]

    with pytest.raises(SnapshotUnavailableError, match="repeats record_id"):
        _snapshot(duplicate)


def test_a_snapshot_without_its_binding_is_refused() -> None:
    with pytest.raises(ValueError, match="must be a non-empty string"):
        EvidenceSnapshot(
            _snapshot_lines(),
            provider="",
            revision=REVISION,
            digest="d",
            query_digest=QUERY_DIGEST,
        )


# --- the bounded result contract ----------------------------------------------------


def _result_payload() -> dict[str, Any]:
    return EvidenceRetriever(_snapshot()).retrieve(
        candidate_ids=["PERT_A", "PERT_B"],
        evidence_kinds=["gene", "literature"],
        max_records_per_candidate=5,
    )


def test_the_result_round_trips_through_its_bounded_model() -> None:
    assert BioRetrieveResult.model_validate_json(json.dumps(_result_payload()))


def test_the_result_model_refuses_an_undeclared_field() -> None:
    with pytest.raises(ValueError):
        BioRetrieveResult.model_validate_json(json.dumps(_result_payload() | {"hit_score": 1.0}))


def test_the_result_model_refuses_a_disposition_that_miscounts_its_records() -> None:
    payload = _result_payload()
    payload["candidate_dispositions"][0]["record_count"] += 1

    with pytest.raises(ValueError, match="disagrees with the records it covers"):
        BioRetrieveResult.model_validate_json(json.dumps(payload))


def test_the_result_model_refuses_a_matched_status_without_records() -> None:
    payload = _result_payload()
    empty = next(row for row in payload["candidate_dispositions"] if row["record_count"] == 0)
    empty["status"] = "matched"

    with pytest.raises(ValueError, match="status must follow"):
        BioRetrieveResult.model_validate_json(json.dumps(payload))


def test_the_result_model_refuses_a_record_without_a_disposition() -> None:
    payload = _result_payload()
    payload["candidate_dispositions"] = [
        row for row in payload["candidate_dispositions"] if row["evidence_kind"] != "gene"
    ]

    with pytest.raises(ValueError):
        BioRetrieveResult.model_validate_json(json.dumps(payload))


def test_the_result_model_refuses_a_duplicate_candidate_and_kind_pair() -> None:
    payload = _result_payload()
    payload["candidate_dispositions"].append(payload["candidate_dispositions"][0])

    with pytest.raises(ValueError, match="exactly one disposition"):
        BioRetrieveResult.model_validate_json(json.dumps(payload))


def test_the_result_model_refuses_a_non_finite_score() -> None:
    payload = _result_payload()
    payload["rows"][0]["retrieval_score"] = float("nan")

    with pytest.raises(ValueError):
        BioRetrieveResult.model_validate(payload)


def test_the_result_model_refuses_a_count_above_the_requested_bound() -> None:
    payload = _result_payload()
    payload["max_records_per_candidate"] = 1

    with pytest.raises(ValueError, match="exceeds the requested record bound"):
        BioRetrieveResult.model_validate_json(json.dumps(payload))


# --- the same contract, reached the way a model reaches it ---------------------------


class _RetrievalBackend:
    """In-memory container double; canonical host staging and receipt code stays real."""

    image_digest = f"sha256:{'a' * 64}"

    def __init__(self, *, fail: bool = False) -> None:
        self.files: dict[str, bytes] = {}
        self.fail = fail
        self.requests: list[dict[str, Any]] = []
        self.operation_argv: list[list[str]] = []

    def copy_in(self, host_src: str, container_path: str) -> None:
        self.files[container_path] = Path(host_src).read_bytes()

    def copy_out(self, container_path: str, host_dest: str) -> None:
        Path(host_dest).write_bytes(self.files[container_path])

    def exec_argv(self, argv) -> ToolCallRecord:
        if argv[:2] == ["mkdir", "-p"]:
            return ToolCallRecord(tool_id="retrieval-test", exit_code=0)
        if argv[0] == "sha256sum":
            digest = hashlib.sha256(self.files[argv[1]]).hexdigest()
            return ToolCallRecord(
                tool_id="retrieval-test", stdout=f"{digest}  {argv[1]}\n", exit_code=0
            )
        request = json.loads(self.files["/workspace/request.json"])
        self.operation_argv.append(list(argv))
        self.requests.append(request)
        if self.fail:
            return ToolCallRecord(tool_id="retrieval-test", exit_code=1)
        try:
            data = self._run(request)
        except (RuntimeError, TypeError, ValueError):
            return ToolCallRecord(tool_id="retrieval-test", exit_code=1)
        self.files["/workspace/result.json"] = json.dumps(
            {
                "schema_version": 1,
                "tool_id": request["tool_id"],
                "call_id": request["call_id"],
                "status": "ok",
                "outputs": [],
                "data": data,
            },
            allow_nan=False,
        ).encode()
        return ToolCallRecord(tool_id="retrieval-test", exit_code=0)

    def release(self) -> None:
        return None

    def _run(self, request: dict[str, Any]) -> dict[str, Any]:
        arguments = request["arguments"]
        staged = next(
            item for item in request["inputs"] if item["logical_name"] == "evidence_snapshot"
        )
        snapshot = EvidenceSnapshot.from_jsonl(
            self.files[f"/workspace/{staged['relative_path']}"],
            provider=arguments["provider"],
            revision=arguments["snapshot_revision"],
            digest=arguments["snapshot_digest"],
            query_digest=arguments["query_digest"],
        )
        return EvidenceRetriever(snapshot).retrieve(
            candidate_ids=arguments["candidate_ids"],
            evidence_kinds=arguments["evidence_kinds"],
            max_records_per_candidate=arguments["max_records_per_candidate"],
        )


class _Manager:
    def __init__(self, backend: _RetrievalBackend) -> None:
        self.backend = backend

    def acquire(self, *, kind: str, profile):
        assert kind == "podman"
        return self.backend


class _Fixture(NamedTuple):
    store: ArtifactStore
    executor: BioScientificToolExecutor
    context: ExecutionContext
    backend: _RetrievalBackend
    snapshot_id: str


def _model_setup(tmp_path: Path, *, payload: bytes | None = None, fail: bool = False) -> _Fixture:
    store = ArtifactStore(tmp_path / "artifacts")
    backend = _RetrievalBackend(fail=fail)
    sandbox = create_retrieval_sandbox(
        image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
        artifact_store=store,
        snapshot_payload=_payload() if payload is None else payload,
        provider=PROVIDER,
        snapshot_revision=REVISION,
        query_digest=QUERY_DIGEST,
        expected_digest=_digest(_payload() if payload is None else payload),
        manager=_Manager(backend),
    )
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=CANDIDATES,
        allowed_tool_ids=(RETRIEVAL_TOOL_ID,),
        retrieval_sandbox=sandbox,
    )
    return _Fixture(
        store, executor, ExecutionContext("model-session"), backend, sandbox.snapshot_artifact.id
    )


def _call(fixture: _Fixture, arguments: dict[str, Any]) -> ToolResponse:
    bridge = build_bio_tool_bridge(fixture.executor, max_tool_calls=1)
    dispatched = bridge.dispatch(
        {
            "id": "model-call-retrieve",
            "type": "function",
            "function": {"name": RETRIEVAL_TOOL_ID, "arguments": json.dumps(arguments)},
        },
        fixture.context,
    )
    assert dispatched.refusal_code is None, dispatched.refusal_code
    assert dispatched.response is not None
    return dispatched.response


def _error_code(response: ToolResponse) -> str:
    assert response.exit_code != 0, response.stdout
    return json.loads(response.stderr)["error"]["code"]


def test_a_model_supplies_only_candidates_kinds_and_a_bound(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    response = _call(
        fixture,
        {"candidate_ids": ["PERT_A", "PERT_B"], "evidence_kinds": ["gene", "literature"]},
    )

    assert response.exit_code == 0, response.stderr
    result = json.loads(response.stdout)["result"]
    assert len(result["candidate_dispositions"]) == 4
    # The task binding reached the operation; the model never named any of it.
    request_arguments = fixture.backend.requests[0]["arguments"]
    assert request_arguments["provider"] == PROVIDER
    assert request_arguments["snapshot_digest"]
    assert request_arguments["query_digest"] == QUERY_DIGEST


def test_the_evidence_artifact_names_the_snapshot_it_read(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    response = _call(fixture, {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]})

    stored = json.loads(fixture.store.get(response.artifacts[0]))
    assert stored["kind"] == "retrieval_evidence"
    assert stored["provenance"]["input_artifact_ids"] == [fixture.snapshot_id]
    assert stored["revision"] == "apollo-bio-retrieval-v1"


def test_the_stored_evidence_carries_a_sandbox_receipt(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    response = _call(fixture, {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]})

    stored = json.loads(fixture.store.get(response.artifacts[0]))
    receipt = stored["sandbox_receipt"]
    assert receipt["image_digest"]
    assert receipt["request_digest"]
    assert receipt["output_digest"]
    assert receipt["exit_code"] == 0
    assert receipt["timed_out"] is False


def test_a_candidate_outside_the_frozen_task_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="unfrozen",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments={"candidate_ids": ["PERT_UNKNOWN"], "evidence_kinds": ["gene"]},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


@pytest.mark.parametrize(
    "arguments",
    [
        {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"], "provider": "pubmed"},
        {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"], "snapshot_id": "x"},
        {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"], "query": "STAT1"},
        {"candidate_ids": ["PERT_A"]},
        {"evidence_kinds": ["gene"]},
    ],
)
def test_a_hidden_or_incomplete_argument_is_refused(tmp_path: Path, arguments) -> None:
    fixture = _model_setup(tmp_path)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="hidden",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments=arguments,
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_arguments"


@pytest.mark.parametrize(
    "field",
    ["record_id", "candidate_id", "title", "summary", "source_id", "source_url", "published_at"],
)
@pytest.mark.parametrize("value", [42, {"error": "missing"}, ["not text"]])
def test_wrong_snapshot_field_types_are_backend_failures(tmp_path: Path, field, value) -> None:
    rows = _snapshot_lines()
    rows[0][field] = value
    fixture = _model_setup(tmp_path, payload=_payload(rows))

    response = _call(fixture, {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]})

    assert response.exit_code != 0
    assert _error_code(response) == "backend_failure"


def test_a_corrupt_snapshot_is_a_backend_failure_not_a_no_match(tmp_path: Path) -> None:
    """The most important distinction in this tool: unsearched is not searched-and-empty."""

    fixture = _model_setup(tmp_path, payload=b'{"record_id": \n')

    response = fixture.executor.execute(
        ToolRequest(
            call_id="corrupt-snapshot",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments={"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "backend_failure"
    assert response.stdout == ""


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "wrong-provider"),
        ("snapshot_revision", "wrong-revision"),
        ("snapshot_digest", "wrong-digest"),
        ("query_digest", "wrong-query"),
        ("max_records_per_candidate", 20),
    ],
)
def test_backend_cannot_relabel_the_bound_request(tmp_path, monkeypatch, field, value):
    fixture = _model_setup(tmp_path)
    original = fixture.backend._run
    monkeypatch.setattr(fixture.backend, "_run", lambda request: original(request) | {field: value})
    response = _call(fixture, {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]})
    assert _error_code(response) == "backend_failure"
    assert response.stdout == ""


def test_a_backend_that_fails_returns_a_typed_error(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path, fail=True)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="backend-failure",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments={"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]},
            source="test-model",
        ),
        fixture.context,
    )

    assert response.exit_code != 0
    assert response.stdout == ""


def test_a_no_match_run_still_succeeds_with_complete_coverage(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    response = _call(fixture, {"candidate_ids": ["PERT_B"], "evidence_kinds": ["drug"]})

    assert response.exit_code == 0, response.stderr
    result = json.loads(response.stdout)["result"]
    assert result["rows"] == []
    assert result["candidate_dispositions"] == [
        {
            "candidate_id": "PERT_B",
            "evidence_kind": "drug",
            "status": "no_match",
            "record_count": 0,
        }
    ]


def test_a_snapshot_that_lost_records_is_refused_before_any_query(tmp_path: Path) -> None:
    """A line-boundary truncation still parses, so only the recorded digest catches it."""

    payload = _payload()
    truncated = b"\n".join(payload.split(b"\n")[:2]) + b"\n"

    with pytest.raises(ValueError, match="does not match the digest preparation recorded"):
        create_retrieval_sandbox(
            image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
            artifact_store=ArtifactStore(tmp_path / "artifacts"),
            snapshot_payload=truncated,
            provider=PROVIDER,
            snapshot_revision=REVISION,
            query_digest=QUERY_DIGEST,
            expected_digest=_digest(payload),
            manager=_Manager(_RetrievalBackend()),
        )


def test_a_snapshot_with_the_wrong_record_count_is_refused(tmp_path: Path) -> None:
    payload = _payload()

    with pytest.raises(ValueError, match="recorded number of records"):
        create_retrieval_sandbox(
            image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
            artifact_store=ArtifactStore(tmp_path / "artifacts"),
            snapshot_payload=payload,
            provider=PROVIDER,
            snapshot_revision=REVISION,
            query_digest=QUERY_DIGEST,
            expected_digest=_digest(payload),
            expected_record_count=99,
            manager=_Manager(_RetrievalBackend()),
        )


def test_a_backend_that_drops_a_requested_pair_is_refused(tmp_path: Path) -> None:
    """The host must not publish partial coverage just because the backend returned it."""

    fixture = _model_setup(tmp_path)

    class _PartialBackend(_RetrievalBackend):
        def _run(self, request: dict[str, Any]) -> dict[str, Any]:
            data = super()._run(request)
            dropped = data["candidate_dispositions"][0]
            return {
                **data,
                "rows": [
                    row
                    for row in data["rows"]
                    if (row["candidate_id"], row["evidence_kind"])
                    != (dropped["candidate_id"], dropped["evidence_kind"])
                ],
                "candidate_dispositions": data["candidate_dispositions"][1:],
                "record_count": len(
                    [
                        row
                        for row in data["rows"]
                        if (row["candidate_id"], row["evidence_kind"])
                        != (dropped["candidate_id"], dropped["evidence_kind"])
                    ]
                ),
            }

    payload = _payload()
    executor = BioScientificToolExecutor(
        artifact_store=fixture.store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=CANDIDATES,
        allowed_tool_ids=(RETRIEVAL_TOOL_ID,),
        retrieval_sandbox=create_retrieval_sandbox(
            image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
            artifact_store=fixture.store,
            snapshot_payload=payload,
            provider=PROVIDER,
            snapshot_revision=REVISION,
            query_digest=QUERY_DIGEST,
            expected_digest=_digest(payload),
            manager=_Manager(_PartialBackend()),
        ),
    )

    response = executor.execute(
        ToolRequest(
            call_id="partial-coverage",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments={
                "candidate_ids": ["PERT_A", "PERT_B"],
                "evidence_kinds": ["gene", "literature"],
            },
            source="test-model",
        ),
        fixture.context,
    )

    assert response.exit_code != 0
    assert response.stdout == ""


def test_a_backend_that_times_out_is_reported_as_a_timeout(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    class _TimingOutBackend(_RetrievalBackend):
        def exec_argv(self, argv) -> ToolCallRecord:
            if argv[:2] == ["mkdir", "-p"] or argv[0] == "sha256sum":
                return super().exec_argv(argv)
            return ToolCallRecord(tool_id="retrieval-test", exit_code=124)

    payload = _payload()
    executor = BioScientificToolExecutor(
        artifact_store=fixture.store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=CANDIDATES,
        allowed_tool_ids=(RETRIEVAL_TOOL_ID,),
        retrieval_sandbox=create_retrieval_sandbox(
            image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
            artifact_store=fixture.store,
            snapshot_payload=payload,
            provider=PROVIDER,
            snapshot_revision=REVISION,
            query_digest=QUERY_DIGEST,
            expected_digest=_digest(payload),
            manager=_Manager(_TimingOutBackend()),
        ),
    )

    response = executor.execute(
        ToolRequest(
            call_id="timeout",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments={"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "backend_timeout"


@pytest.mark.parametrize(
    ("field", "length"),
    [("summary", 2001), ("title", 301)],
)
def test_an_unbounded_field_refuses_the_snapshot(field: str, length: int) -> None:
    """Model-visible stdout stays bounded; a whole paper must not arrive as evidence."""

    line = _line("REC-001", "PERT_A", "gene", score=0.9)
    line[field] = "x" * length

    with pytest.raises(SnapshotUnavailableError):
        _snapshot([line])


def test_the_retriever_refuses_an_evidence_kind_the_catalog_never_declared() -> None:
    with pytest.raises(ValueError, match="unknown evidence kinds"):
        EvidenceRetriever(_snapshot()).retrieve(
            candidate_ids=["PERT_A"],
            evidence_kinds=["rumour"],
            max_records_per_candidate=5,
        )


def test_the_captured_fixture_still_holds_the_records_that_were_fetched() -> None:
    """Content-addressed: editing the captured corpus must fail here, not silently pass."""

    payload = CAPTURED_SNAPSHOT.read_bytes()

    assert _digest(payload) == CAPTURED_SNAPSHOT_DIGEST
    assert len([line for line in payload.splitlines() if line.strip()]) == 6


def test_the_retrieval_image_packages_the_operation_it_dispatches() -> None:
    """A tool absent from the image fails as `unknown operation` on every real call."""

    examples = Path(__file__).resolve().parents[5] / "examples" / "bio"
    packaged = (examples / "build_retrieval_image.sh").read_text()
    staged = {
        line.rsplit("/", 1)[1].rstrip('" \\')
        for line in packaged.splitlines()
        if "tools/bio/" in line
    }

    assert staged == {"container_entrypoint.py", "retrieval.py", "retrieval_operation.py"}
    assert "Containerfile.retrieval" in packaged


def test_the_retrieval_image_carries_no_analysis_or_chemistry_dependency() -> None:
    """Retrieval reads staged JSONL, so it must not inherit the STATE or RDKit stack."""

    examples = Path(__file__).resolve().parents[5] / "examples" / "bio"
    containerfile = (examples / "Containerfile.retrieval").read_text()

    assert "FROM docker.io/library/python:3.12-slim@sha256:" in containerfile
    for absent in ("rdkit", "scanpy", "anndata", "numpy", "BASE_IMAGE"):
        assert absent not in containerfile, absent
    for absent in ("retrieval.py", "retrieval_operation.py"):
        assert absent not in (examples / "build_vc_image.sh").read_text(), absent


def test_the_bound_interpreter_is_the_one_the_retrieval_image_ships(tmp_path: Path) -> None:
    """The slim image keeps Python where the STATE-derived image does not."""

    containerfile = (
        Path(__file__).resolve().parents[5] / "examples" / "bio" / "Containerfile.retrieval"
    ).read_text()
    command = next(line for line in containerfile.splitlines() if line.startswith("CMD "))
    assert f'"{_RETRIEVAL_INTERPRETER}"' in command

    fixture = _model_setup(tmp_path)
    response = _call(fixture, {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]})

    assert response.exit_code == 0, response.stderr
    assert [argv[0] for argv in fixture.backend.operation_argv] == [_RETRIEVAL_INTERPRETER]


def test_the_container_entrypoint_registers_the_retrieval_operation(tmp_path: Path) -> None:
    """Import the entrypoint the way the image does, then dispatch through it."""

    package = Path(inspect.getfile(BioRetrieveResult)).parent
    staged = tmp_path / "bio_tool"
    staged.mkdir()
    for module in (
        "container_entrypoint.py",
        "retrieval.py",
        "retrieval_operation.py",
    ):
        (staged / module).write_bytes((package / module).read_bytes())

    sys.path.insert(0, str(staged))
    for name in ("container_entrypoint", "retrieval", "retrieval_operation"):
        sys.modules.pop(name, None)
    try:
        entrypoint = importlib.import_module("container_entrypoint")
        assert RETRIEVAL_TOOL_ID in entrypoint.OPERATIONS

        snapshot = staged / "snapshot.jsonl"
        snapshot.write_bytes(_payload())
        entrypoint.WORKSPACE = staged
        importlib.import_module("retrieval_operation")._WORKSPACE = staged
        result = entrypoint.dispatch(
            {
                "schema_version": 1,
                "tool_id": RETRIEVAL_TOOL_ID,
                "call_id": "container-call",
                "inputs": [
                    {
                        "logical_name": "evidence_snapshot",
                        "relative_path": "snapshot.jsonl",
                        "sha256": hashlib.sha256(_payload()).hexdigest(),
                        "media_type": SNAPSHOT_MEDIA_TYPE,
                    }
                ],
                "arguments": {
                    "candidate_ids": ["PERT_A"],
                    "evidence_kinds": ["gene"],
                    "max_records_per_candidate": 5,
                    "provider": PROVIDER,
                    "snapshot_revision": REVISION,
                    "snapshot_digest": _digest(_payload()),
                    "query_digest": QUERY_DIGEST,
                },
            }
        )
    finally:
        sys.path.remove(str(staged))
        for name in ("container_entrypoint", "retrieval", "retrieval_operation"):
            sys.modules.pop(name, None)

    assert result["data"]["record_count"] == 3
    assert result["outputs"] == []


@pytest.mark.skipif(
    not os.environ.get("BIO_RETRIEVAL_IMAGE"),
    reason="needs a digest-pinned tool image; set BIO_RETRIEVAL_IMAGE to a RepoDigest ref",
)
@pytest.mark.parametrize(
    "capture", ["valid", "replay", "broken_json", "wrong_type", "missing_field"]
)
def test_the_captured_snapshot_is_queried_inside_a_real_sandbox(
    tmp_path: Path, capture: str
) -> None:
    """Acceptance: the captured public corpus, queried by rootless Podman with no network.

    Opt-in because it needs a built image. Run:
        REF=$(podman image inspect <tool-image> --format '{{index .RepoDigests 0}}')
        BIO_RETRIEVAL_IMAGE="$REF" pytest -k real_sandbox
    """

    payload = CAPTURED_SNAPSHOT.read_bytes()
    if capture == "broken_json":
        payload = b'{"record_id":\n'
    elif capture in {"wrong_type", "missing_field"}:
        rows = [json.loads(line) for line in payload.splitlines()]
        if capture == "wrong_type":
            rows[0]["title"] = {"error": "invalid text"}
        else:
            del rows[0]["title"]
        payload = _payload(rows)
    store = ArtifactStore(tmp_path / "artifacts")
    sandbox = create_retrieval_sandbox(
        image=os.environ["BIO_RETRIEVAL_IMAGE"],
        artifact_store=store,
        snapshot_payload=payload,
        provider="pubmed-eutils",
        snapshot_revision="apollo-bio-pubmed-v1",
        query_digest=f"sha256:{'c' * 64}",
        expected_digest=_digest(payload),
        expected_record_count=len(payload.splitlines()),
        captured=True,
    )
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=("STAT1", "IRF1"),
        allowed_tool_ids=(RETRIEVAL_TOOL_ID,),
        retrieval_sandbox=sandbox,
    )

    response = executor.execute(
        ToolRequest(
            call_id=f"real-sandbox-{capture}",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments={
                "candidate_ids": ["STAT1", "IRF1"],
                "evidence_kinds": ["literature", "gene"],
                "max_records_per_candidate": 2,
            },
            source="test-model",
        ),
        ExecutionContext(f"real-session-{capture}"),
    )

    if capture not in {"valid", "replay"}:
        assert response.exit_code != 0
        assert _error_code(response) == "backend_failure"
        return

    assert response.exit_code == 0, response.stderr
    result = json.loads(response.stdout)["result"]
    dispositions = {
        (row["candidate_id"], row["evidence_kind"]): row["status"]
        for row in result["candidate_dispositions"]
    }
    assert dispositions[("STAT1", "literature")] == "matched"
    assert dispositions[("STAT1", "gene")] == "no_match"
    assert all(row["record_id"].startswith("PMID:") for row in result["rows"])

    stored = json.loads(store.get(response.artifacts[0]))
    receipt = stored["sandbox_receipt"]
    assert receipt["image_digest"] == os.environ["BIO_RETRIEVAL_IMAGE"].split("@", 1)[1]
    assert receipt["policy_digest"].startswith("sha256:")
    assert receipt["exit_code"] == 0 and receipt["timed_out"] is False
    assert stored["provenance"]["input_artifact_ids"] == [sandbox.snapshot_artifact.id]
    # Compare scientific content only; retain the transport IDs and receipt unchanged.
    # Both successful runs must match the same native projection despite new call IDs.
    assert _digest(payload) == CAPTURED_SNAPSHOT_DIGEST
    native = EvidenceRetriever(
        EvidenceSnapshot.from_jsonl(
            payload,
            provider="pubmed-eutils",
            revision="apollo-bio-pubmed-v1",
            digest=sandbox.snapshot_artifact.hash,
            query_digest=f"sha256:{'c' * 64}",
        )
    ).retrieve(
        candidate_ids=["STAT1", "IRF1"],
        evidence_kinds=["literature", "gene"],
        max_records_per_candidate=2,
    )
    assert stored["data"] == native


def test_the_tool_cannot_be_allowed_without_its_snapshot_binding(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires a task-bound retrieval sandbox"):
        BioScientificToolExecutor(
            artifact_store=ArtifactStore(tmp_path / "artifacts"),
            state_predictor=lambda **_: {},
            benchmark_validator=lambda **_: {},
            state_revision="unused-state",
            benchmark_revision="unused-benchmark",
            frozen_candidate_ids=CANDIDATES,
            allowed_tool_ids=(RETRIEVAL_TOOL_ID,),
        )


def test_a_binding_without_its_tool_is_refused_before_execution(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    sandbox = create_retrieval_sandbox(
        image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
        artifact_store=store,
        snapshot_payload=_payload(),
        provider=PROVIDER,
        snapshot_revision=REVISION,
        query_digest=QUERY_DIGEST,
        expected_digest=_digest(_payload()),
        manager=_Manager(_RetrievalBackend()),
    )

    with pytest.raises(ValueError, match="not allowed"):
        BioScientificToolExecutor(
            artifact_store=store,
            state_predictor=lambda **_: {},
            benchmark_validator=lambda **_: {},
            state_revision="unused-state",
            benchmark_revision="unused-benchmark",
            frozen_candidate_ids=CANDIDATES,
            allowed_tool_ids=("artifact_get",),
            retrieval_sandbox=sandbox,
        )


def test_the_snapshot_must_be_staged_under_its_own_media_type(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    sandbox = create_retrieval_sandbox(
        image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
        artifact_store=store,
        snapshot_payload=_payload(),
        provider=PROVIDER,
        snapshot_revision=REVISION,
        query_digest=QUERY_DIGEST,
        expected_digest=_digest(_payload()),
        manager=_Manager(_RetrievalBackend()),
    )

    assert sandbox.snapshot_artifact.type == SNAPSHOT_MEDIA_TYPE
    with pytest.raises(ValueError, match="wrong media type"):
        type(sandbox)(
            sandbox=sandbox.sandbox,
            snapshot_artifact=store.ref(
                store.put(b"{}", type_="application/json", created_by="test")
            ),
            provider=PROVIDER,
            snapshot_revision=REVISION,
            query_digest=QUERY_DIGEST,
        )


def test_the_result_never_publishes_a_host_path(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    response = _call(
        fixture, {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene", "literature"]}
    )

    assert str(tmp_path) not in response.stdout
    assert "/workspace" not in response.stdout


def test_retrieval_round_trips_through_mcp_with_visible_ids_only(tmp_path: Path) -> None:
    memory = pytest.importorskip("mcp.shared.memory")
    fixture = _model_setup(tmp_path)
    server, bridge = build_bio_mcp_server(
        fixture.executor, tool_ids=(RETRIEVAL_TOOL_ID,), max_tool_calls=1
    )

    async def run():
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            listed = await client.list_tools()
            called = await client.call_tool(
                RETRIEVAL_TOOL_ID,
                {"candidate_ids": ["PERT_A"], "evidence_kinds": ["gene"]},
            )
            return listed, called

    try:
        listed, called = anyio.run(run)
    finally:
        bridge.close()

    assert [tool.name for tool in listed.tools] == [RETRIEVAL_TOOL_ID]
    assert set(listed.tools[0].inputSchema["properties"]) == {
        "candidate_ids",
        "evidence_kinds",
        "max_records_per_candidate",
    }
    assert called.isError is False
    assert called.structuredContent["tool_id"] == RETRIEVAL_TOOL_ID


# --- captured public evidence -------------------------------------------------------


def test_the_captured_pubmed_snapshot_replays_offline() -> None:
    """Acceptance: real public records fetched once, then queried with no network."""

    payload = CAPTURED_SNAPSHOT.read_bytes()
    snapshot = EvidenceSnapshot.from_jsonl(
        payload,
        provider="pubmed-eutils",
        revision="apollo-bio-pubmed-v1",
        digest=f"sha256:{hashlib.sha256(payload).hexdigest()}",
        query_digest=f"sha256:{'c' * 64}",
    )

    result = EvidenceRetriever(snapshot).retrieve(
        candidate_ids=["STAT1", "IRF1", "PERT_ABSENT"],
        evidence_kinds=["literature", "gene"],
        max_records_per_candidate=2,
    )

    dispositions = {
        (row["candidate_id"], row["evidence_kind"]): row["status"]
        for row in result["candidate_dispositions"]
    }
    assert dispositions[("STAT1", "literature")] == "matched"
    assert dispositions[("IRF1", "literature")] == "matched"
    # The captured corpus holds only literature, so a real no-match is observable.
    assert dispositions[("STAT1", "gene")] == "no_match"
    assert dispositions[("PERT_ABSENT", "literature")] == "no_match"
    for row in result["rows"]:
        assert row["record_id"].startswith("PMID:")
        assert row["source_url"].startswith("https://pubmed.ncbi.nlm.nih.gov/")
        assert row["source_id"].startswith("pubmed:")


def test_the_captured_snapshot_is_served_through_the_model_path(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path, payload=CAPTURED_SNAPSHOT.read_bytes())
    executor = BioScientificToolExecutor(
        artifact_store=fixture.store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=("STAT1", "IRF1"),
        allowed_tool_ids=(RETRIEVAL_TOOL_ID,),
        retrieval_sandbox=create_retrieval_sandbox(
            image=f"localhost/alphaapollo-bio-retrieval@sha256:{'a' * 64}",
            artifact_store=fixture.store,
            snapshot_payload=CAPTURED_SNAPSHOT.read_bytes(),
            provider="pubmed-eutils",
            snapshot_revision="apollo-bio-pubmed-v1",
            query_digest=f"sha256:{'c' * 64}",
            expected_digest=CAPTURED_SNAPSHOT_DIGEST,
            expected_record_count=6,
            manager=_Manager(_RetrievalBackend()),
            captured=True,
        ),
    )

    response = executor.execute(
        ToolRequest(
            call_id="captured-replay",
            tool_id=RETRIEVAL_TOOL_ID,
            arguments={"candidate_ids": ["STAT1"], "evidence_kinds": ["literature"]},
            source="test-model",
        ),
        fixture.context,
    )

    assert response.exit_code == 0, response.stderr
    result = json.loads(response.stdout)["result"]
    assert result["provider"] == "pubmed-eutils"
    assert result["rows"]


# --- ownership boundary -------------------------------------------------------------


def test_retrieval_defines_no_sandbox_runner_receipt_or_network_call() -> None:
    """`BIO-PR-11` owns execution; the preparation step owns the network."""

    from alphaapollo.common.execution.tools.bio import retrieval

    imported = {
        node.module.split(".")[0]
        for node in ast.walk(ast.parse(inspect.getsource(retrieval)))
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(ast.parse(inspect.getsource(retrieval)))
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert not imported.intersection({"urllib", "requests", "httpx", "socket", "subprocess"})
    assert not imported.intersection({"pathlib", "os", "shutil"})
    assert not hasattr(retrieval, "BioSandboxReceipt")
    assert not hasattr(retrieval, "BioToolSandbox")


def test_the_ingestion_script_is_not_reachable_from_the_tool_surface() -> None:
    """A model-callable catalog must not expose the step that reaches the network."""

    package = Path(inspect.getfile(BioRetrieveResult)).parent
    for module in ("retrieval.py", "retrieval_operation.py", "retrieval_sandbox.py"):
        assert "build_evidence_snapshot" not in (package / module).read_text()
    assert all(spec.tool_id != "build_evidence_snapshot" for spec in BIO_TOOL_SPECS)


def test_the_ingestion_script_never_runs_at_agent_time() -> None:
    from alphaapollo.data_preprocess.bio import build_evidence_snapshot

    # The package exports `build_snapshot`, so this name must stay the module.
    assert inspect.ismodule(build_evidence_snapshot)
    # It is the only place that may reach a public source, and nothing in the tool
    # package imports it.
    assert "urllib" in inspect.getsource(build_evidence_snapshot)
    package = Path(inspect.getfile(BioRetrieveResult)).parent
    for module in package.glob("retrieval*.py"):
        assert "data_preprocess" not in module.read_text()

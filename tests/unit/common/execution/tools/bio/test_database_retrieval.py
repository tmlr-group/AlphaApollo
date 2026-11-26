"""Public retrieval activation, rate limits, cache reuse, and error replay contracts."""

from __future__ import annotations

import io
import json
import sqlite3
from contextlib import closing
from email.message import Message
from urllib.error import HTTPError

import pytest

from alphaapollo.domains.bio.tools import database_retrieval as retrieval
from alphaapollo.domains.bio.tools import scientific
from alphaapollo.domains.bio.tools.database_retrieval import (
    DatabaseRetrievalConfig,
    DatabaseRetrieveInput,
    DatabaseRetriever,
    preflight_databases,
)
from alphaapollo.domains.bio.tools.retrieval_http import (
    RetrievalHttpClient,
    RetrievalUnavailable,
)


class Response(io.BytesIO):
    def __init__(self, payload):
        super().__init__(json.dumps(payload).encode())
        self.headers = Message()


def config(tmp_path, **overrides):
    return DatabaseRetrievalConfig.model_validate(
        {
            "cache_dir": str(tmp_path / "cache"),
            "sources": {"pubmed": {}, "string": {}, "uniprot": {}, "opentargets": {}},
            **overrides,
        }
    )


def test_offline_and_live_retrieval_have_distinct_strict_contracts():
    from pydantic import ValidationError

    from alphaapollo.domains.bio.tools.retrieval import BioRetrieveInput

    assert BioRetrieveInput(candidate_ids=["TP53"], evidence_kinds=["gene"])
    assert DatabaseRetrieveInput(candidate_ids=["TP53"], sources=["uniprot"])
    with pytest.raises(ValidationError):
        BioRetrieveInput(candidate_ids=["TP53"], sources=["uniprot"])
    with pytest.raises(ValidationError):
        DatabaseRetrieveInput(candidate_ids=["TP53"], evidence_kinds=["gene"])
    assert {"bio_retrieve", "bio_database_retrieve"}.isdisjoint(scientific.CORE_BIO_TOOL_IDS)
    catalog = scientific.bio_tool_catalog()
    assert "evidence_kinds" in catalog.get("bio_retrieve").parameters["properties"]
    assert "sources" in catalog.get("bio_database_retrieve").parameters["properties"]


def valid(payload):
    if not isinstance(payload, dict) or "data" not in payload:
        raise RetrievalUnavailable("invalid_provider_response")


def test_cache_is_shared_between_clients_and_keeps_provenance(tmp_path):
    calls = []

    def opener(request, **kwargs):
        calls.append(request.full_url)
        return Response({"data": ["TP53"]})

    first = RetrievalHttpClient(tmp_path, opener=opener).request(
        "uniprot",
        "https://example.org",
        validate=valid,
    )
    second = RetrievalHttpClient(tmp_path, opener=opener).request(
        "uniprot",
        "https://example.org",
        validate=valid,
    )
    assert calls == ["https://example.org"]
    assert not first["cache_hit"] and second["cache_hit"]
    assert first["response_sha256"] == second["response_sha256"]
    assert first["retrieved_at"] == second["retrieved_at"]


def test_retrieval_closes_cache_connections_on_success_and_rollback(tmp_path, monkeypatch):
    connect = sqlite3.connect
    connections = []

    def tracked_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)
    client = RetrievalHttpClient(tmp_path, opener=lambda *a, **k: Response({"data": []}))
    replay = RetrievalHttpClient(tmp_path, mode="replay", opener=pytest.fail)
    cold = client.request("synthetic", "https://example.org", validate=valid)
    assert not cold["cache_hit"]
    assert client.request("synthetic", "https://example.org", validate=valid)["cache_hit"]
    assert replay.request("synthetic", "https://example.org", validate=valid)["cache_hit"]

    with pytest.raises(RuntimeError, match="abort cache transaction"), client._connect() as db:
        db.execute("INSERT INTO responses VALUES (?, ?)", ("aborted", "{}"))
        raise RuntimeError("abort cache transaction")

    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")
    with closing(connect(client.path)) as verification:
        assert verification.execute("SELECT key FROM responses ORDER BY key").fetchall() == [
            (cold["request_sha256"],)
        ]


def test_rate_limit_is_shared_between_clients(tmp_path, monkeypatch):
    delays = []
    monkeypatch.setattr("alphaapollo.domains.bio.tools.retrieval_http.time.sleep", delays.append)
    for query in ("first", "second"):
        RetrievalHttpClient(tmp_path, opener=lambda *a, **k: Response({"data": []})).request(
            "string",
            "https://example.org",
            params={"query": query},
            validate=valid,
        )
    assert len(delays) == 1
    assert 0.8 < delays[0] <= 1


def test_429_respects_retry_after_and_caches_only_success(tmp_path, monkeypatch):
    headers = Message()
    headers["Retry-After"] = "2"
    limited_body = io.BytesIO(b"rate limited")
    responses = [
        HTTPError("private", 429, "limited", headers, limited_body),
        Response({"data": []}),
    ]
    delays = []
    monkeypatch.setattr("alphaapollo.domains.bio.tools.retrieval_http.time.sleep", delays.append)

    def opener(*args, **kwargs):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    client = RetrievalHttpClient(tmp_path, opener=opener)
    result = client.request("pubmed", "https://example.org", validate=valid)
    assert limited_body.closed
    assert result["attempts"] == 2
    assert len(delays) == 1 and delays[0] > 1.8
    assert client.request("pubmed", "https://example.org", validate=valid)["cache_hit"]


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_http_errors_are_not_retried_or_cached(tmp_path, code):
    calls = []
    body = io.BytesIO(b"provider error")

    def opener(*args, **kwargs):
        calls.append(1)
        raise HTTPError("secret-url", code, "secret-token", Message(), body)

    client = RetrievalHttpClient(tmp_path, opener=opener)
    with pytest.raises(RetrievalUnavailable, match=f"^http_{code}$"):
        client.request("pubmed", "https://example.org", validate=valid)
    assert len(calls) == 1
    assert body.closed
    with client._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0


def test_malformed_provider_success_is_not_cached(tmp_path):
    client = RetrievalHttpClient(tmp_path, opener=lambda *a, **k: Response({"errors": ["bad"]}))
    with pytest.raises(RetrievalUnavailable):
        client.request("opentargets", "https://example.org", validate=valid)
    with client._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 0


def test_preflight_activates_only_queryable_sources_and_reports_missing_key(tmp_path, monkeypatch):
    cfg = config(
        tmp_path,
        sources={
            "pubmed": {"api_key_env": "MISSING_TEST_NCBI_KEY"},
            "opentargets": {},
            "string": {"enabled": False},
            "uniprot": {},
        },
    )
    monkeypatch.delenv("MISSING_TEST_NCBI_KEY", raising=False)
    queried = []

    def query(client, source, candidate, **kwargs):
        queried.append(source)
        assert kwargs["refresh"] is True
        if source == "opentargets":
            raise RetrievalUnavailable("http_503")
        return [{"id": "P04637"}], []

    monkeypatch.setattr(retrieval, "query_database", query)
    report = preflight_databases(cfg, tmp_path / "database-preflight.json")
    assert report["active_sources"] == ["uniprot"]
    assert queried == ["opentargets", "uniprot"]
    assert report["sources"]["pubmed"]["reason"] == "missing_credential"
    assert json.loads((tmp_path / "database-preflight.json").read_text()) == report


def test_partial_provider_failure_stays_visible_and_is_distinct_from_no_match(
    tmp_path, monkeypatch
):
    def query(client, source, candidate, **kwargs):
        if source == "pubmed":
            raise RetrievalUnavailable("http_503")
        return [], []

    monkeypatch.setattr(retrieval, "query_database", query)
    retriever = DatabaseRetriever(config(tmp_path), ["pubmed", "uniprot"])
    result = retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53"]))
    assert [row["status"] for row in result["results"]] == ["unavailable", "no_match"]
    with pytest.raises(ValueError, match="not active"):
        retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53"], sources=["string"]))
    with pytest.raises(ValueError, match="unique gene identifiers"):
        retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53 AND cancer"]))


def test_all_provider_failure_raises_and_catalog_declares_retrieval(tmp_path, monkeypatch):
    def query(*args, **kwargs):
        raise RetrievalUnavailable("network_error")

    monkeypatch.setattr(retrieval, "query_database", query)
    retriever = DatabaseRetriever(config(tmp_path), ["pubmed"])
    with pytest.raises(RetrievalUnavailable, match="all_requested") as failure:
        retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53"]))
    assert failure.value.details["results"][0]["source"] == "pubmed"
    assert failure.value.details["results"][0]["error"] == "network_error"
    scientific.bio_tool_catalog()


def test_rate_ceiling_and_unsupported_credentials_fail_before_network(tmp_path):
    with pytest.raises(ValueError, match="exceeds"):
        config(tmp_path, sources={"string": {"requests_per_second": 2.0}})
    with pytest.raises(ValueError, match="api_key_env"):
        config(tmp_path, sources={"uniprot": {"api_key_env": "TOKEN"}})


def test_model_retrieval_is_task_bound_and_artifact_backed(tmp_path, monkeypatch):
    from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest

    queried = []

    def query(client, source, candidate, **kwargs):
        queried.append(candidate)
        return [{"id": "P04637", "url": "https://www.uniprot.org/uniprotkb/P04637"}], []

    monkeypatch.setattr(retrieval, "query_database", query)
    executor = scientific.BioScientificToolExecutor(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        state_predictor=lambda **kwargs: None,
        benchmark_validator=lambda **kwargs: None,
        state_revision="unused",
        benchmark_revision="unused",
        frozen_candidate_ids=["TP53"],
        allowed_tool_ids=["bio_database_retrieve"],
        database_retriever=DatabaseRetriever(config(tmp_path), ["uniprot"]),
    )
    context = ExecutionContext(session_id="retrieval-test", branch_id="main")
    response = executor.execute(
        ToolRequest(
            call_id="public-query",
            tool_id="bio_database_retrieve",
            source="model",
            arguments={"candidate_ids": ["TP53"]},
        ),
        context,
    )
    assert response.exit_code == 0 and response.artifacts
    result = json.loads(response.stdout)["result"]
    assert result["results"][0]["records"][0]["id"] == "P04637"
    rejected = executor.execute(
        ToolRequest(
            call_id="foreign-query",
            tool_id="bio_database_retrieve",
            source="model",
            arguments={"candidate_ids": ["OTHER"]},
        ),
        context,
    )
    assert rejected.exit_code == 2
    assert queried == ["TP53"]


def test_integral_float_limit_reaches_database_query_through_bridge(tmp_path, monkeypatch):
    from alphaapollo.domains.bio.environment import build_bio_tool_bridge
    from alphaapollo.tool_execution import ArtifactStore, ExecutionContext

    limits = []

    def query(client, source, candidate, **kwargs):
        limits.append(kwargs["limit"])
        return [], []

    monkeypatch.setattr(retrieval, "query_database", query)
    executor = scientific.BioScientificToolExecutor(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        state_predictor=lambda **kwargs: None,
        benchmark_validator=lambda **kwargs: None,
        state_revision="unused",
        benchmark_revision="unused",
        frozen_candidate_ids=["TP53"],
        allowed_tool_ids=["bio_database_retrieve"],
        database_retriever=DatabaseRetriever(config(tmp_path), ["uniprot"]),
    )
    bridge = build_bio_tool_bridge(executor)
    try:
        result = bridge.dispatch(
            {
                "id": "float-limit",
                "function": {
                    "name": "bio_database_retrieve",
                    "arguments": {"candidate_ids": ["TP53"], "max_records_per_candidate": 5.0},
                },
            },
            ExecutionContext(session_id="integer-retrieval", branch_id="main"),
        )
        assert result.response is not None
        assert result.response.exit_code == 0, result.response.stderr
        assert limits == [5]
        assert type(limits[0]) is int
    finally:
        bridge.close()


def test_retry_after_longer_than_budget_defers_next_call_without_sleep(tmp_path):
    headers = Message()
    headers["Retry-After"] = "3600"
    calls = []

    def opener(*args, **kwargs):
        calls.append(1)
        raise HTTPError("hidden", 429, "limited", headers, None)

    client = RetrievalHttpClient(tmp_path, opener=opener)
    with pytest.raises(RetrievalUnavailable, match="http_429"):
        client.request("pubmed", "https://example.org", validate=valid)
    with pytest.raises(RetrievalUnavailable, match="provider_cooldown"):
        client.request("pubmed", "https://example.org", validate=valid)
    assert len(calls) == 1


def test_expired_cache_refetches_and_attempts_are_bounded(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("alphaapollo.domains.bio.tools.retrieval_http.time.time", lambda: clock[0])
    calls = []

    def opener(*args, **kwargs):
        calls.append(1)
        return Response({"data": calls.copy()})

    client = RetrievalHttpClient(tmp_path, opener=opener, cache_ttl_s=10)
    first = client.request("uniprot", "https://example.org", validate=valid)
    clock[0] += 20
    second = client.request("uniprot", "https://example.org", validate=valid)
    assert first["payload"] != second["payload"] and len(calls) == 2


def test_exhausted_503_retries_and_http_date_retry_after(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime

    header = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=10), usegmt=True)
    assert 8 < RetrievalHttpClient._retry_after(header) <= 10
    calls = []
    monkeypatch.setattr("alphaapollo.domains.bio.tools.retrieval_http.time.sleep", lambda _: None)

    def opener(*args, **kwargs):
        calls.append(1)
        raise HTTPError("hidden", 503, "unavailable", Message(), None)

    client = RetrievalHttpClient(tmp_path, opener=opener, max_attempts=3)
    with pytest.raises(RetrievalUnavailable, match="http_503"):
        client.request("pubmed", "https://example.org", validate=valid)
    assert len(calls) == 3


def test_model_receives_source_failure_details(tmp_path, monkeypatch):
    from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest

    def query(*args, **kwargs):
        raise RetrievalUnavailable(
            "network_error", details={"kind": "timeout", "stage": "read", "attempts": 3}
        )

    monkeypatch.setattr(retrieval, "query_database", query)
    executor = scientific.BioScientificToolExecutor(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        state_predictor=lambda **kwargs: None,
        benchmark_validator=lambda **kwargs: None,
        state_revision="unused",
        benchmark_revision="unused",
        frozen_candidate_ids=["TP53"],
        allowed_tool_ids=["bio_database_retrieve"],
        database_retriever=DatabaseRetriever(config(tmp_path), ["uniprot"]),
    )
    response = executor.execute(
        ToolRequest(
            call_id="failed", tool_id="bio_database_retrieve", arguments={"candidate_ids": ["TP53"]}
        ),
        ExecutionContext(session_id="retrieval-test", branch_id="main"),
    )
    assert response.exit_code == 1
    error = json.loads(response.stderr)["error"]
    assert error["code"] == "backend_failure"
    assert error["details"]["results"][0]["error_details"]["stage"] == "read"

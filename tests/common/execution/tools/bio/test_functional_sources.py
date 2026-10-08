"""Functional-source fixtures and live/cache/replay contracts, without network access."""

from __future__ import annotations

import io
import json
from email.message import Message
from typing import get_args
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from alphaapollo.common.execution.tools.bio import database_retrieval as retrieval
from alphaapollo.common.execution.tools.bio.database_retrieval import (
    DatabaseName,
    DatabaseRetrievalConfig,
    DatabaseRetrieveInput,
    DatabaseRetriever,
    preflight_databases,
)
from alphaapollo.common.execution.tools.bio.database_sources import ENDPOINTS, RATE_CEILINGS
from alphaapollo.common.execution.tools.bio.retrieval_http import (
    RetrievalHttpClient,
    RetrievalUnavailable,
)


class Response(io.BytesIO):
    def __init__(self, value):
        super().__init__((value if isinstance(value, str) else json.dumps(value)).encode())
        self.headers = Message()


# Constructed identity/Reactome/KEGG fixtures. GO/HPA fields follow captured TP53 responses.
PROTEIN = {
    "results": [
        {
            "primaryAccession": "P04637",
            "uniProtKBCrossReferences": [
                {
                    "database": "Ensembl",
                    "id": "ENST00000269305.9",
                    "properties": [{"key": "GeneId", "value": "ENSG00000141510.20"}],
                },
                {"database": "GeneID", "id": "7157"},
            ],
        }
    ],
}
GO = {
    "numberOfHits": 1,
    "results": [
        {
            "geneProductId": "UniProtKB:P04637",
            "taxonId": 9606,
            "goId": "GO:0008285",
            "qualifier": "NOT|involved_in",
            "goEvidence": "ISS",
            "evidenceCode": "ECO:0000250",
            "reference": "PMID:30514107",
            "date": "20210810",
        }
    ],
}
HPA = [
    {
        "Gene": "TP53",
        "Ensembl": "ENSG00000141510",
        "RNA tissue specificity": "Low tissue specificity",
        "RNA single cell type specificity": "Low cell type specificity",
        "RNA tissue specific nTPM": None,
        "Subcellular location": ["Nucleoplasm", "Vesicles", "Cytosol"],
    }
]
REACTOME = [
    {
        "stId": "R-HSA-69563",
        "displayName": "p53-Dependent G1 DNA Damage Response",
        "speciesName": "Homo sapiens",
        "isInferred": False,
    }
]


def test_source_catalog_configuration_and_rate_limits_have_identical_keys():
    assert set(get_args(DatabaseName)) == set(ENDPOINTS) == set(RATE_CEILINGS)


@pytest.mark.parametrize("source", ["reactome", "string"])
def test_not_found_is_cached_with_receipt_and_replayed(tmp_path, monkeypatch, source):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    calls = []

    def opener(request, **kwargs):
        calls.append(request.full_url)
        if "uniprotkb/search" in request.full_url:
            return Response(PROTEIN)
        raise HTTPError(request.full_url, 404, "Not found", Message(), io.BytesIO(b"No match"))

    cfg = config(tmp_path, source)
    retriever = DatabaseRetriever(cfg, [source])
    retriever.client.opener = opener
    request = DatabaseRetrieveInput(candidate_ids=["TP53"])
    first = retriever.retrieve(request)["results"][0]
    count = len(calls)
    assert first["status"] == "no_match"
    receipt = first["requests"][-1]
    assert receipt["http_status"] == 404 and not receipt["cache_hit"]
    second = retriever.retrieve(request)["results"][0]
    assert second["status"] == "no_match" and len(calls) == count
    assert second["requests"][-1]["cache_hit"]
    replay = DatabaseRetriever(cfg.model_copy(update={"mode": "replay"}), [source])
    replay.client.opener = lambda *args, **kwargs: pytest.fail("replay contacted the network")
    saved = replay.retrieve(request)["results"][0]
    assert saved["status"] == "no_match"
    assert saved["requests"][-1]["response_sha256"] == receipt["response_sha256"]
    with pytest.raises(RetrievalUnavailable, match="http_404"):
        replay.client.request(source, calls[-1], validate=lambda value: None)


def config(tmp_path, source, **kwargs):
    settings = {"usage": "academic", "license_accepted": True} if source == "kegg" else {}
    return DatabaseRetrievalConfig(
        cache_dir=str(tmp_path / "cache"),
        sources={source: settings},
        **kwargs,
    )


def opener_for(calls):
    def opener(request, **kwargs):
        calls.append(request.full_url)
        url = request.full_url
        if "uniprotkb/search" in url:
            return Response(PROTEIN)
        if "/data/query/" in url:
            return Response({"stId": REACTOME[0]["stId"], "summation": [], "hasEvent": []})
        if "/data/participants/" in url:
            return Response([])
        if "ContentService" in url:
            return Response(REACTOME)
        if "QuickGO" in url:
            return Response(GO)
        if "proteinatlas.org" in url:
            return Response(HPA)
        if "/conv/" in url:
            return Response("ncbi-geneid:7157\thsa:7157\n")
        if "/link/" in url:
            return Response("hsa:7157\tpath:hsa04115\n")
        if "/list/" in url:
            return Response("hsa04115\tp53 signaling pathway - Homo sapiens (human)\n")
        raise AssertionError(url)

    return opener


@pytest.mark.parametrize("source", ["reactome", "go", "hpa", "kegg"])
def test_each_source_caches_cited_evidence_and_replays_after_expiry(tmp_path, monkeypatch, source):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    clock = [100.0]
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.time", lambda: clock[0]
    )
    calls = []
    cfg = config(tmp_path, source)
    retriever = DatabaseRetriever(cfg, [source])
    retriever.client.opener = opener_for(calls)
    request = DatabaseRetrieveInput(candidate_ids=["TP53"], max_records_per_candidate=1)
    first = retriever.retrieve(request)
    row = first["results"][0]
    assert row["status"] == "matched" and row["records"][0]["url"].startswith("https://")
    assert all(len(receipt["request_sha256"]) == 64 for receipt in row["requests"])
    assert all("raw_response" not in receipt for receipt in row["requests"])
    call_count = len(calls)
    assert all(
        receipt["cache_hit"] for receipt in retriever.retrieve(request)["results"][0]["requests"]
    )
    assert len(calls) == call_count
    clock[0] += 100000
    replay = DatabaseRetriever(cfg.model_copy(update={"mode": "replay"}), [source])
    replay.client.opener = lambda *a, **k: pytest.fail("replay contacted the network")
    replayed = replay.retrieve(request)
    assert replayed["mode"] == "replay"
    assert replayed["results"][0]["records"] == row["records"]
    assert all(receipt["cache_hit"] for receipt in replayed["results"][0]["requests"])
    if source == "go":
        assert row["records"][0]["qualifier"] == "NOT|involved_in"
        assert row["records"][0]["reference"] == "PMID:30514107"
    if source == "hpa":
        assert row["records"][0]["id"] == "ENSG00000141510"
        assert row["records"][0]["expression_and_location"]["RNA tissue specific nTPM"] is None


def test_mapping_is_shared_between_functional_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    cfg = DatabaseRetrievalConfig(
        cache_dir=str(tmp_path), sources={name: {} for name in ("go", "hpa", "reactome")}
    )
    retriever = DatabaseRetriever(cfg, list(cfg.sources))
    calls = []
    retriever.client.opener = opener_for(calls)
    assert len(retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53"]))["results"]) == 3
    assert sum("uniprotkb/search" in url for url in calls) == 1
    assert "reviewed:true" in parse_qs(urlsplit(calls[0]).query)["query"][0]


def test_unreviewed_mapping_fallback_is_explicit_and_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    calls = []
    delegate = opener_for(calls)

    def opener(request, **kwargs):
        query = parse_qs(urlsplit(request.full_url).query).get("query", [""])[0]
        if "reviewed:true" in query:
            calls.append(request.full_url)
            return Response({"results": []})
        return delegate(request, **kwargs)

    retriever = DatabaseRetriever(config(tmp_path, "go"), ["go"])
    retriever.client.opener = opener
    request = DatabaseRetrieveInput(candidate_ids=["TP53"])
    assert retriever.retrieve(request)["results"][0]["status"] == "matched"
    assert sum("uniprotkb/search" in url for url in calls) == 2
    retriever.retrieve(request)
    assert len(calls) == 3


def test_kegg_human_names_are_shared_and_results_remain_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    calls = []
    delegate = opener_for(calls)

    def opener(request, **kwargs):
        url = request.full_url
        if "/link/" in url:
            calls.append(url)
            return Response("".join(f"hsa:7157\tpath:hsa{number:05d}\n" for number in range(25)))
        if "/list/" in url:
            calls.append(url)
            assert url.endswith("list/pathway/hsa")
            return Response("".join(f"hsa{number:05d}\tpathway name\n" for number in range(25)))
        return delegate(request, **kwargs)

    retriever = DatabaseRetriever(config(tmp_path, "kegg"), ["kegg"])
    retriever.client.opener = opener
    result = retriever.retrieve(
        DatabaseRetrieveInput(candidate_ids=["TP53"], max_records_per_candidate=20)
    )
    assert len(result["results"][0]["records"]) == 20
    result = retriever.retrieve(
        DatabaseRetrieveInput(candidate_ids=["TP53"], max_records_per_candidate=5)
    )
    assert len(result["results"][0]["records"]) == 5
    assert sum("/list/" in url for url in calls) == 1


@pytest.mark.parametrize("source", ["hpa", "kegg"])
def test_human_only_sources_reject_other_species_before_mapping(tmp_path, source):
    retriever = DatabaseRetriever(config(tmp_path, source, species=10090), [source])
    retriever.client.opener = lambda *a, **k: pytest.fail("unsupported species queried")
    with pytest.raises(RetrievalUnavailable, match="all_requested"):
        retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["Trp53"]))


def test_go_wrong_taxon_and_hpa_ambiguous_gene_do_not_publish_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    wrong_go = json.loads(json.dumps(GO))
    wrong_go["results"][0]["taxonId"] = 10090
    ambiguous = json.loads(json.dumps(PROTEIN))
    ambiguous["results"][0]["uniProtKBCrossReferences"].append(
        {"database": "Ensembl", "id": "ENSG00000000001"}
    )
    for source in ("go", "hpa"):
        retriever = DatabaseRetriever(config(tmp_path / source, source), [source])

        def opener(request, source=source, **kwargs):
            if "uniprotkb/search" in request.full_url:
                return Response(ambiguous if source == "hpa" else PROTEIN)
            assert source == "go"
            return Response(wrong_go)

        retriever.client.opener = opener
        with pytest.raises(RetrievalUnavailable, match="all_requested"):
            retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53"]))


def test_saved_payload_cannot_diverge_from_raw_response(tmp_path):
    client = RetrievalHttpClient(tmp_path, opener=lambda *a, **k: Response({"results": []}))
    client.request("go", "https://example.org", validate=lambda _: None)
    with client._connect() as db:
        key, value = db.execute("SELECT key, value FROM responses").fetchone()
        record = json.loads(value)
        record["payload"] = {"results": ["invented"]}
        db.execute("UPDATE responses SET value=? WHERE key=?", (json.dumps(record), key))
    client.mode = "replay"
    with pytest.raises(RetrievalUnavailable, match="cache_payload_mismatch"):
        client.request("go", "https://example.org", validate=lambda _: None)


@pytest.mark.parametrize(
    "settings", [{}, {"usage": "academic"}, {"usage": "licensed", "license_accepted": True}]
)
def test_kegg_license_gate_precedes_every_network_request(tmp_path, monkeypatch, settings):
    cfg = DatabaseRetrievalConfig(cache_dir=str(tmp_path), sources={"kegg": settings})
    monkeypatch.setattr(
        retrieval, "query_database", lambda *a, **k: pytest.fail("license gate bypassed")
    )
    report = preflight_databases(cfg, tmp_path / "report.json")
    assert report["active_sources"] == []
    assert report["sources"]["kegg"]["reason"] == "license_denied"
    with pytest.raises(ValueError, match="active databases"):
        DatabaseRetriever(cfg, ["kegg"])


def test_approved_kegg_license_and_rate_configuration(tmp_path, monkeypatch):
    cfg = DatabaseRetrievalConfig(
        cache_dir=str(tmp_path),
        sources={
            "kegg": {
                "usage": "licensed",
                "license_accepted": True,
                "license_reference": "approval-123",
                "requests_per_second": 3.0,
            }
        },
    )
    monkeypatch.setattr(
        retrieval, "query_database", lambda *a, **k: ([{"id": "path:hsa04115"}], [])
    )
    assert preflight_databases(cfg, tmp_path / "report.json")["active_sources"] == ["kegg"]
    with pytest.raises(ValueError, match="exceeds"):
        DatabaseRetrievalConfig(
            cache_dir=str(tmp_path), sources={"kegg": {"requests_per_second": 4.0}}
        )
    with pytest.raises(ValueError, match="only supported for kegg"):
        DatabaseRetrievalConfig(cache_dir=str(tmp_path), sources={"go": {"usage": "academic"}})


def test_replay_preflight_reads_cache_and_missing_entries_deactivate_sources(tmp_path, monkeypatch):
    calls = []
    cfg = config(tmp_path, "go")
    client = cfg.client()
    client.opener = opener_for(calls)
    monkeypatch.setattr(DatabaseRetrievalConfig, "client", lambda self: client)
    assert preflight_databases(cfg, tmp_path / "live.json")["active_sources"] == ["go"]
    client.mode = "replay"
    client.opener = lambda *a, **k: pytest.fail("offline preflight contacted network")
    replay_cfg = cfg.model_copy(update={"mode": "replay"})
    assert preflight_databases(replay_cfg, tmp_path / "replay.json")["active_sources"] == ["go"]
    missing = replay_cfg.model_copy(update={"probe_candidate": "OTHER"})
    report = preflight_databases(missing, tmp_path / "missing.json")
    assert report["sources"]["go"]["reason"] == "replay_cache_miss"


def test_text_retries_then_caches_and_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    headers = Message()
    headers["Retry-After"] = "2"
    responses = [
        HTTPError("hidden", 429, "limited", headers, None),
        Response("hsa:7157\tpath:hsa04115\n"),
    ]

    def opener(*args, **kwargs):
        value = responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    client = RetrievalHttpClient(tmp_path, opener=opener)
    args = dict(validate=lambda text: None, response_format="text")
    saved = client.request("kegg", "https://example.org", **args)
    assert saved["attempts"] == 2
    assert saved["payload"] == saved["raw_response"]
    with client._connect() as db:
        key, value = db.execute("SELECT key, value FROM responses").fetchone()
        record = json.loads(value)
        record["raw_response"] = "tampered"
        db.execute("UPDATE responses SET value=? WHERE key=?", (json.dumps(record), key))
    with pytest.raises(RetrievalUnavailable, match="cache_digest_mismatch"):
        client.request("kegg", "https://example.org", **args)


@pytest.mark.parametrize(
    "source,value",
    [
        ("go", {"results": [{"goId": "bad"}]}),
        ("hpa", [{"Gene": "TP53"}]),
        ("reactome", [{"stId": "bad"}]),
        ("kegg", "<html>error</html>"),
    ],
)
def test_invalid_provider_responses_fail_without_becoming_cached_success(
    tmp_path, monkeypatch, source, value
):
    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    retriever = DatabaseRetriever(config(tmp_path, source), [source])

    def opener(request, **kwargs):
        return Response(PROTEIN if "uniprotkb/search" in request.full_url else value)

    retriever.client.opener = opener
    with pytest.raises(RetrievalUnavailable, match="all_requested"):
        retriever.retrieve(DatabaseRetrieveInput(candidate_ids=["TP53"]))
    with retriever.client._connect() as db:
        assert db.execute("SELECT COUNT(*) FROM responses").fetchone()[0] == 1  # Only ID mapping.

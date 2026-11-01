"""Captured provider evidence, automatic context chains, and transport regressions."""

from __future__ import annotations

import copy
import gzip
import io
import json
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from alphaapollo.common.execution.tools.bio.database_sources import query_database
from alphaapollo.common.execution.tools.bio.retrieval_http import (
    RetrievalHttpClient,
    RetrievalUnavailable,
)

FIXTURES = Path(__file__).with_name("fixtures")


def test_kegg_names_use_supported_human_pathway_list(tmp_path):
    def opener(request, **kwargs):
        url = request.full_url
        if "uniprotkb" in url:
            return Response(json.loads((FIXTURES / "uniprot_tp53.json").read_text()))
        if "/conv/" in url:
            return Response("ncbi-geneid:7157\thsa:7157\n")
        if "/link/" in url:
            return Response("hsa:7157\tpath:hsa01522\nhsa:7157\tpath:hsa01524\n")
        if url.endswith("list/pathway/hsa"):
            return Response((FIXTURES / "kegg_human_pathways.txt").read_text())
        # The live API returns 404 for list/<organism-specific pathway IDs>.
        raise HTTPError(url, 404, "Not found", Message(), None)

    rows, _ = query(tmp_path, "kegg", opener, limit=2)
    assert rows[0]["name"].startswith("Endocrine resistance")
    assert rows[1]["name"].startswith("Platinum drug resistance")


class Response(io.BytesIO):
    def __init__(self, payload, *, encoding=None):
        raw = (
            payload
            if isinstance(payload, bytes)
            else (payload.encode() if isinstance(payload, str) else json.dumps(payload).encode())
        )
        super().__init__(raw)
        self.headers = Message()
        if encoding:
            self.headers["Content-Encoding"] = encoding


def query(tmp_path, source, opener, *, limit=1):
    client = RetrievalHttpClient(tmp_path, opener=opener, max_attempts=1)
    return query_database(client, source, "TP53", species=9606, limit=limit, rate=1)


def test_pubmed_returns_abstract_and_labels_with_metadata(tmp_path):
    def opener(request, **kwargs):
        if "esearch" in request.full_url:
            return Response({"esearchresult": {"idlist": ["36766853"]}})
        if "esummary" in request.full_url:
            return Response({"result": {"36766853": {"title": "TP53 paper", "pubdate": "2023"}}})
        root = (FIXTURES / "pubmed_abstracts.xml").read_text()
        # This test searches one PMID; the other captured articles are not requested.
        from xml.etree import ElementTree as ET

        xml = ET.fromstring(root)
        for article in list(xml)[1:]:
            xml.remove(article)
        return Response(ET.tostring(xml, encoding="unicode"))

    rows, receipts = query(tmp_path, "pubmed", opener)
    assert rows[0]["abstract"].startswith("The TP53 gene is a major player in cancer formation")
    assert rows[0]["abstract_status"] == "available"
    assert rows[0]["id"] == "36766853" and len(receipts) == 3


def test_abstract_absence_and_fetch_failure_are_different(tmp_path):
    def opener(request, **kwargs):
        if "esearch" in request.full_url:
            return Response({"esearchresult": {"idlist": ["1"]}})
        if "esummary" in request.full_url:
            return Response({"result": {"1": {"title": "Article"}}})
        if "failed" in str(tmp_path):
            raise TimeoutError()
        return Response(
            "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID>"
            "<Article/></MedlineCitation></PubmedArticle></PubmedArticleSet>"
        )

    absent, _ = query(tmp_path / "absent", "pubmed", opener)
    assert absent[0]["abstract"] is None
    assert absent[0]["abstract_status"] == "not_provided"
    tmp_path = tmp_path / "failed"
    failed, _ = query(tmp_path, "pubmed", opener)
    assert failed[0]["abstract_status"] == "unavailable"
    assert failed[0]["abstract_error"] == "network_error"


def test_uniprot_keeps_existing_fields_and_adds_cited_function(tmp_path):
    rows, _ = query(
        tmp_path,
        "uniprot",
        lambda *a, **k: Response(json.loads((FIXTURES / "uniprot_tp53.json").read_text())),
    )
    assert rows[0]["function"][0]["value"].startswith("Multifunctional transcription factor")
    assert rows[0]["function"][0]["evidences"][0]["source"] == "PubMed"
    assert rows[0]["cross_references"] and rows[0]["protein"]


def test_string_enriches_both_proteins_and_retains_scores(tmp_path):
    captured = json.loads((FIXTURES / "uniprot_tp53.json").read_text())
    calls = []

    def opener(request, **kwargs):
        calls.append(request.full_url)
        if "uniprotkb" in request.full_url:
            if "gene_exact:SIRT1" in parse_qs(urlsplit(request.full_url).query)["query"][0]:
                # Constructed partner record; TP53 fields above are captured.
                partner = copy.deepcopy(captured)
                partner["results"][0].update(
                    primaryAccession="Q96EB6", genes=[{"geneName": {"value": "SIRT1"}}]
                )
                return Response(partner)
            return Response(captured)
        if "get_string_ids" in request.full_url:
            return Response([{"stringId": "9606.ENSP00000269305"}])
        return Response(
            [
                {
                    "stringId_A": "9606.ENSP00000269305",
                    "stringId_B": "9606.other",
                    "preferredName_A": "TP53",
                    "preferredName_B": "SIRT1",
                    "score": 0.999,
                }
            ]
        )

    rows, receipts = query(tmp_path, "string", opener)
    assert rows[0]["protein_a"]["function"] and rows[0]["protein_b"]["function"]
    assert rows[0]["score"] == 0.999
    assert rows[0]["protein_b"]["id"] == "Q96EB6"
    assert any(
        "gene_exact:SIRT1" in parse_qs(urlsplit(url).query).get("query", [""])[0] for url in calls
    )
    assert len(receipts) == 4


def test_reactome_returns_mechanism_steps_and_participants(tmp_path):
    def opener(request, **kwargs):
        if "uniprotkb" in request.full_url:
            return Response(json.loads((FIXTURES / "uniprot_tp53.json").read_text()))
        if "/data/query/" in request.full_url:
            return Response(json.loads((FIXTURES / "reactome_detail.json").read_text()))
        if "/data/participants/" in request.full_url:
            return Response(json.loads((FIXTURES / "reactome_participants.json").read_text()))
        return Response([{"stId": "R-HSA-111448", "displayName": "NOXA activation"}])

    rows, _ = query(tmp_path, "reactome", opener)
    assert "p53-dependent" in rows[0]["summary"][0]
    assert any("PMAIP1" in event["name"] for event in rows[0]["events"])
    assert any("TP53" in member["name"] for member in rows[0]["participants"])
    assert rows[0]["literature_references"][0]["pmid"] == "15126337"


def test_hpa_explains_specificity_and_locations_without_turning_null_into_zero(tmp_path):
    def opener(request, **kwargs):
        if "uniprotkb" in request.full_url:
            return Response(json.loads((FIXTURES / "uniprot_tp53.json").read_text()))
        return Response(
            [
                {
                    "Gene": "TP53",
                    "Ensembl": "ENSG00000141510",
                    "RNA tissue specificity": "Low tissue specificity",
                    "RNA tissue specific nTPM": None,
                    "Subcellular location": ["Nucleoplasm", "Vesicles", "Cytosol", "Unknown"],
                }
            ]
        )

    rows, _ = query(tmp_path, "hpa", opener)
    context = rows[0]["interpretation"]
    assert "enriched" in context["specificity"][0]["meaning"]
    assert context["locations"][0]["meaning"]
    assert context["locations"][-1]["meaning"] is None
    assert rows[0]["expression_and_location"]["RNA tissue specific nTPM"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("RNA tissue specificity", ["Low tissue specificity"]),
        ("Subcellular location", "Nucleoplasm"),
    ],
)
def test_malformed_hpa_context_is_rejected_before_caching(tmp_path, field, value):
    def opener(request, **kwargs):
        if "uniprotkb" in request.full_url:
            return Response(json.loads((FIXTURES / "uniprot_tp53.json").read_text()))
        return Response([{"Gene": "TP53", "Ensembl": "ENSG00000141510", field: value}])

    with pytest.raises(RetrievalUnavailable, match="invalid_provider_response"):
        query(tmp_path, "hpa", opener)


@pytest.mark.parametrize("layers", [1, 2])
def test_gzip_payload_is_decoded_cached_and_replayed(tmp_path, layers):
    raw = b'{"results": []}'
    compressed = raw
    for _ in range(layers):
        compressed = gzip.compress(compressed)
    client = RetrievalHttpClient(
        tmp_path, opener=lambda *a, **k: Response(compressed, encoding="gzip")
    )
    saved = client.request("uniprot", "https://example.org", validate=lambda _: None)
    assert saved["raw_response"] == raw.decode()
    client.mode = "replay"
    client.opener = lambda *a, **k: pytest.fail("replay accessed network")
    assert client.request("uniprot", "https://example.org", validate=lambda _: None)["cache_hit"]


def test_gzip_decoded_size_limit_is_enforced(tmp_path):
    raw = gzip.compress(b"x" * (4 * 1024 * 1024 + 1))
    client = RetrievalHttpClient(tmp_path, opener=lambda *a, **k: Response(raw, encoding="gzip"))
    with pytest.raises(RetrievalUnavailable, match="response_too_large"):
        client.request("uniprot", "https://example.org", validate=lambda _: None)


def test_network_failure_reports_stage_and_kind_without_exception_text(tmp_path):
    def opener(*args, **kwargs):
        raise URLError(TimeoutError("private-token-and-url"))

    client = RetrievalHttpClient(tmp_path, opener=opener, max_attempts=1)
    with pytest.raises(RetrievalUnavailable, match="network_error") as failure:
        client.request("uniprot", "https://example.org", validate=lambda _: None)
    assert failure.value.details == {"kind": "timeout", "stage": "connect", "attempts": 1}
    assert "private" not in repr(failure.value.details)


def test_read_timeout_is_retried_and_identified(tmp_path, monkeypatch):
    class InterruptedResponse(Response):
        def read(self, *args):
            raise TimeoutError("private-server-message")

    monkeypatch.setattr(
        "alphaapollo.common.execution.tools.bio.retrieval_http.time.sleep", lambda _: None
    )
    client = RetrievalHttpClient(
        tmp_path, opener=lambda *a, **k: InterruptedResponse({}), max_attempts=2
    )
    with pytest.raises(RetrievalUnavailable) as failure:
        client.request("uniprot", "https://example.org", validate=lambda _: None)
    assert failure.value.details == {"kind": "timeout", "stage": "read", "attempts": 2}


def test_structured_abstract_preserves_section_labels_and_inline_text(tmp_path):
    def opener(request, **kwargs):
        if "esearch" in request.full_url:
            return Response({"esearchresult": {"idlist": ["1"]}})
        if "esummary" in request.full_url:
            return Response({"result": {"1": {"title": "Article"}}})
        return Response(
            "<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1</PMID><Article>"
            '<Abstract><AbstractText Label="RESULTS">TP53 <i>expression</i> changed.</AbstractText>'
            "</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
        )

    rows, _ = query(tmp_path, "pubmed", opener)
    assert rows[0]["abstract"] == "RESULTS: TP53 expression changed."


def test_string_context_failure_preserves_association_and_species(tmp_path):
    def opener(request, **kwargs):
        if "uniprotkb" in request.full_url:
            assert "organism_id:9606" in parse_qs(urlsplit(request.full_url).query)["query"][0]
            raise TimeoutError()
        if "get_string_ids" in request.full_url:
            return Response([{"stringId": "9606.ENSP00000269305"}])
        return Response(
            [
                {
                    "stringId_A": "9606.ENSP00000269305",
                    "stringId_B": "9606.other",
                    "preferredName_A": "TP53",
                    "preferredName_B": "SIRT1",
                    "score": 0.999,
                }
            ]
        )

    rows, _ = query(tmp_path, "string", opener)
    assert rows[0]["score"] == 0.999
    assert rows[0]["protein_b"]["status"] == "unavailable"
    assert rows[0]["protein_b"]["error_details"]["kind"] == "timeout"


def test_reactome_context_failure_is_visible_and_preserves_pathway(tmp_path):
    def opener(request, **kwargs):
        if "uniprotkb" in request.full_url:
            return Response(json.loads((FIXTURES / "uniprot_tp53.json").read_text()))
        if "/data/query/" in request.full_url or "/data/participants/" in request.full_url:
            raise TimeoutError()
        return Response([{"stId": "R-HSA-111448", "displayName": "NOXA activation"}])

    rows, _ = query(tmp_path, "reactome", opener)
    assert rows[0]["id"] == "R-HSA-111448"
    assert rows[0]["context_status"] == "partial"
    assert {error["step"] for error in rows[0]["context_errors"]} == {
        "pathway_detail",
        "pathway_participants",
    }

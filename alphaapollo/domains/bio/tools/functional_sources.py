"""Gene-bound pathway, GO evidence, and expression queries using resolved UniProt IDs."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

from alphaapollo.domains.bio.tools.hpa_context import interpret_hpa
from alphaapollo.domains.bio.tools.retrieval_http import RetrievalHttpClient, RetrievalUnavailable

FUNCTIONAL_ENDPOINTS = {
    "reactome": "https://reactome.org/ContentService/",
    "go": "https://www.ebi.ac.uk/QuickGO/services/annotation/search",
    "hpa": "https://www.proteinatlas.org/api/search_download.php",
    "kegg": "https://rest.kegg.jp/",
}
# Conservative local ceilings; KEGG publishes a maximum of three calls/second.
FUNCTIONAL_RATE_CEILINGS = {"reactome": 2.0, "go": 2.0, "hpa": 1.0, "kegg": 3.0}


def _require(condition: bool) -> None:
    if not condition:
        raise RetrievalUnavailable("invalid_provider_response")


def _cross_reference(protein: dict, database: str, pattern: str) -> str:
    identifiers = set()
    for row in protein.get("cross_references", []):
        if row.get("database") != database:
            continue
        # UniProt Ensembl cross-reference IDs are transcripts; GeneId is a property.
        values = [row.get("id")]
        if database == "Ensembl":
            values.extend(
                item.get("value")
                for item in row.get("properties", [])
                if item.get("key") == "GeneId"
            )
        for value in values:
            if isinstance(value, str) and re.fullmatch(pattern, value.split(".")[0]):
                identifiers.add(value.split(".")[0])
    if len(identifiers) != 1:
        raise RetrievalUnavailable(f"missing_or_ambiguous_{database.lower()}_identifier")
    return identifiers.pop()


def _make_fetcher(
    client: RetrievalHttpClient,
    source: str,
    *,
    rate: float,
    refresh: bool,
    receipts: list[dict[str, Any]],
) -> Callable[..., Any]:
    def fetch(url, *, params=None, validate, response_format="json", not_found_is_empty=False):
        response = client.request(
            source,
            url,
            params=params,
            requests_per_second=rate,
            refresh=refresh,
            validate=validate,
            response_format=response_format,
            not_found_is_empty=not_found_is_empty,
        )
        receipts.append({k: v for k, v in response.items() if k not in {"payload", "raw_response"}})
        return response["payload"]

    return fetch


def _validate_reactome_pathways(value: Any) -> None:
    _require(isinstance(value, list))
    for row in value:
        _require(
            isinstance(row, dict)
            and isinstance(row.get("stId"), str)
            and re.fullmatch(r"R-[A-Z]{3}-\d+", row["stId"]) is not None
            and isinstance(row.get("displayName"), str)
        )


def _validate_reactome_detail(value: Any, identifier: str) -> None:
    _require(isinstance(value, dict) and value.get("stId") == identifier)
    for field in ("summation", "hasEvent", "literatureReference"):
        items = value.get(field, [])
        _require(isinstance(items, list) and all(isinstance(item, dict) for item in items))
    _require(all(isinstance(item.get("text"), str) for item in value.get("summation", [])))


def _validate_reactome_participants(value: Any) -> None:
    _require(isinstance(value, list))
    for item in value:
        _require(isinstance(item, dict) and isinstance(item.get("displayName"), str))
        refs = item.get("refEntities", [])
        _require(isinstance(refs, list) and all(isinstance(ref, dict) for ref in refs))


def _enrich_reactome_pathway(fetch: Callable[..., Any], row: dict[str, Any]) -> None:
    endpoint = FUNCTIONAL_ENDPOINTS["reactome"]
    errors: list[dict[str, Any]] = []
    try:
        detail = fetch(
            endpoint + f"data/query/{row['id']}",
            validate=lambda value: _validate_reactome_detail(value, row["id"]),
        )
        row.update(
            summary=[item["text"] for item in detail.get("summation", [])],
            events=[
                {
                    "id": item.get("stId"),
                    "name": item.get("displayName"),
                    "category": item.get("category"),
                }
                for item in detail.get("hasEvent", [])[:20]
            ],
            event_count=len(detail.get("hasEvent", [])),
            literature_references=[
                {
                    "pmid": str(item["pubMedIdentifier"]),
                    "title": item.get("title"),
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{item['pubMedIdentifier']}/",
                }
                for item in detail.get("literatureReference", [])[:20]
                if item.get("pubMedIdentifier") is not None
            ],
        )
    except RetrievalUnavailable as error:
        errors.append(
            {"step": "pathway_detail", "error": str(error), "error_details": error.details}
        )

    try:
        participants = fetch(
            endpoint + f"data/participants/{row['id']}",
            validate=_validate_reactome_participants,
        )
        row.update(
            participants=[
                {
                    "name": item["displayName"],
                    "type": item.get("schemaClass"),
                    "references": item.get("refEntities", []),
                }
                for item in participants[:20]
            ],
            participant_count=len(participants),
        )
    except RetrievalUnavailable as error:
        errors.append(
            {
                "step": "pathway_participants",
                "error": str(error),
                "error_details": error.details,
            }
        )
    row["context_status"] = "partial" if errors else "complete"
    if errors:
        row["context_errors"] = errors


def _query_reactome(
    fetch: Callable[..., Any],
    receipts: list[dict[str, Any]],
    accession: str,
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pathways = fetch(
        FUNCTIONAL_ENDPOINTS["reactome"] + f"data/mapping/UniProt/{accession}/pathways",
        validate=_validate_reactome_pathways,
        not_found_is_empty=True,
    )
    rows = [
        {
            "id": row["stId"],
            "name": row["displayName"],
            "url": f"https://reactome.org/content/detail/{row['stId']}",
            "species": row.get("speciesName"),
            "is_inferred": row.get("isInferred"),
            "protein_id": accession,
        }
        for row in sorted(pathways, key=lambda row: row["stId"])[:limit]
    ]
    for row in rows:
        _enrich_reactome_pathway(fetch, row)
    return rows, receipts


def _query_go(
    fetch: Callable[..., Any],
    receipts: list[dict[str, Any]],
    accession: str,
    *,
    species: int,
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def validate(value: Any) -> None:
        _require(isinstance(value, dict) and isinstance(value.get("results"), list))
        for row in value["results"]:
            _require(
                isinstance(row, dict)
                and row.get("geneProductId") == f"UniProtKB:{accession}"
                and row.get("taxonId") == species
                and isinstance(row.get("goId"), str)
                and re.fullmatch(r"GO:\d{7}", row["goId"]) is not None
                and isinstance(row.get("qualifier"), str)
                and isinstance(row.get("goEvidence"), str)
            )

    data = fetch(
        FUNCTIONAL_ENDPOINTS["go"],
        params={
            "geneProductId": f"UniProtKB:{accession}",
            "taxonId": species,
            "limit": limit,
            "page": 1,
            "includeFields": "goName",
        },
        validate=validate,
    )
    return [
        {**row, "url": f"https://www.ebi.ac.uk/QuickGO/term/{row['goId']}"}
        for row in data["results"][:limit]
    ], receipts


def _validate_hpa_rows(value: Any) -> None:
    _require(isinstance(value, list))
    for row in value:
        _require(
            isinstance(row, dict)
            and isinstance(row.get("Gene"), str)
            and isinstance(row.get("Ensembl"), str)
        )
        for field in (
            "RNA tissue specificity",
            "RNA single cell type specificity",
            "RNA cell line specificity",
        ):
            _require(row.get(field) is None or isinstance(row[field], str))
        locations = row.get("Subcellular location")
        _require(
            locations is None
            or (
                isinstance(locations, list)
                and all(isinstance(location, str) for location in locations)
            )
        )


def _query_hpa(
    fetch: Callable[..., Any],
    receipts: list[dict[str, Any]],
    protein: dict,
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gene = _cross_reference(protein, "Ensembl", r"ENSG\d+")
    rows = fetch(
        FUNCTIONAL_ENDPOINTS["hpa"],
        params={
            "search": gene,
            "format": "json",
            "compress": "no",
            "columns": "g,eg,rnats,rnatsm,rnascs,rnascsm,rnacls,rnaclsm,scl",
        },
        validate=_validate_hpa_rows,
    )
    return [
        {
            "id": gene,
            "symbol": row["Gene"],
            "url": f"https://www.proteinatlas.org/{gene}",
            "expression_and_location": row,
            "interpretation": interpret_hpa(row),
        }
        for row in rows
        if row["Ensembl"] == gene
    ][:limit], receipts


def _kegg_pairs(text: Any, left: str, right: str) -> list[list[str]]:
    _require(isinstance(text, str))
    result = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        _require(
            len(fields) == 2
            and re.fullmatch(left, fields[0]) is not None
            and re.fullmatch(right, fields[1]) is not None
        )
        result.append(fields)
    return result


def _query_kegg(
    fetch: Callable[..., Any],
    receipts: list[dict[str, Any]],
    protein: dict,
    *,
    candidate: str,
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    endpoint = FUNCTIONAL_ENDPOINTS["kegg"]
    gene = _cross_reference(protein, "GeneID", r"\d+")
    mapped = fetch(
        endpoint + f"conv/hsa/ncbi-geneid:{gene}",
        response_format="text",
        validate=lambda text: _kegg_pairs(text, f"ncbi-geneid:{gene}", r"hsa:\d+"),
    )
    identifiers = {row[1] for row in _kegg_pairs(mapped, f"ncbi-geneid:{gene}", r"hsa:\d+")}
    if not identifiers:
        return [], receipts
    if len(identifiers) != 1:
        raise RetrievalUnavailable("ambiguous_kegg_gene_identifier")
    identifier = identifiers.pop()
    linked = fetch(
        endpoint + f"link/pathway/{quote(identifier, safe=':')}",
        response_format="text",
        validate=lambda text: _kegg_pairs(text, identifier, r"path:hsa\d{5}"),
    )
    ids = sorted({row[1] for row in _kegg_pairs(linked, identifier, r"path:hsa\d{5}")})[:limit]
    if not ids:
        return [], receipts

    def validate_names(text: Any) -> None:
        rows = _kegg_pairs(text, r"(?:path:)?hsa\d{5}", r".+")
        _require(
            {item.removeprefix("path:") for item in ids}.issubset(
                {row[0].removeprefix("path:") for row in rows}
            )
        )

    # Individual human pathway LIST queries return 404; the shared human list is ~22 KB.
    listed = fetch(
        endpoint + "list/pathway/hsa",
        response_format="text",
        validate=validate_names,
    )
    names = {
        row[0].removeprefix("path:"): row[1]
        for row in _kegg_pairs(listed, r"(?:path:)?hsa\d{5}", r".+")
    }
    return [
        {
            "id": pathway,
            "name": names[pathway.removeprefix("path:")],
            "gene_id": identifier,
            "symbol": candidate,
            "url": f"https://www.kegg.jp/entry/{pathway}",
        }
        for pathway in ids
    ], receipts


def query_functional_database(
    client: RetrievalHttpClient,
    source: str,
    protein: dict,
    *,
    candidate: str,
    species: int,
    limit: int,
    rate: float,
    refresh: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep evidence qualifiers, source identity, and full HTTP responses in the shared cache."""
    receipts: list[dict[str, Any]] = []
    fetch = _make_fetcher(client, source, rate=rate, refresh=refresh, receipts=receipts)

    accession = protein["id"]
    if not re.fullmatch(r"[A-Za-z0-9]+", accession):
        raise RetrievalUnavailable("invalid_uniprot_identifier")

    if source == "reactome":
        return _query_reactome(fetch, receipts, accession, limit=limit)
    if source == "go":
        return _query_go(fetch, receipts, accession, species=species, limit=limit)
    if source == "hpa":
        return _query_hpa(fetch, receipts, protein, limit=limit)
    if source == "kegg":
        return _query_kegg(fetch, receipts, protein, candidate=candidate, limit=limit)
    raise ValueError(f"unsupported functional database: {source}")

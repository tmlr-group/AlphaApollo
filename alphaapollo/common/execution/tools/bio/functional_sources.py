"""Gene-bound pathway, GO evidence, and expression queries using resolved UniProt IDs."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

from .retrieval_http import RetrievalHttpClient, RetrievalUnavailable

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
    receipts = []

    def fetch(url, *, params=None, validate, response_format="json"):
        response = client.request(
            source,
            url,
            params=params,
            requests_per_second=rate,
            refresh=refresh,
            validate=validate,
            response_format=response_format,
        )
        receipts.append({k: v for k, v in response.items() if k not in {"payload", "raw_response"}})
        return response["payload"]

    accession = protein["id"]
    if not re.fullmatch(r"[A-Za-z0-9]+", accession):
        raise RetrievalUnavailable("invalid_uniprot_identifier")

    if source == "reactome":

        def validate(value):
            _require(isinstance(value, list))
            for row in value:
                _require(
                    isinstance(row, dict)
                    and isinstance(row.get("stId"), str)
                    and re.fullmatch(r"R-[A-Z]{3}-\d+", row["stId"]) is not None
                    and isinstance(row.get("displayName"), str)
                )

        try:
            pathways = fetch(
                FUNCTIONAL_ENDPOINTS[source] + f"data/mapping/UniProt/{accession}/pathways",
                validate=validate,
            )
        except RetrievalUnavailable as error:
            if str(error) == "http_404":
                return [], receipts
            raise
        return [
            {
                "id": row["stId"],
                "name": row["displayName"],
                "url": f"https://reactome.org/content/detail/{row['stId']}",
                "species": row.get("speciesName"),
                "is_inferred": row.get("isInferred"),
                "protein_id": accession,
            }
            for row in sorted(pathways, key=lambda row: row["stId"])[:limit]
        ], receipts

    if source == "go":

        def validate(value):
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
            FUNCTIONAL_ENDPOINTS[source],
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

    if source == "hpa":
        gene = _cross_reference(protein, "Ensembl", r"ENSG\d+")

        def validate(value):
            _require(isinstance(value, list))
            for row in value:
                _require(
                    isinstance(row, dict)
                    and isinstance(row.get("Gene"), str)
                    and isinstance(row.get("Ensembl"), str)
                )

        rows = fetch(
            FUNCTIONAL_ENDPOINTS[source],
            params={
                "search": gene,
                "format": "json",
                "compress": "no",
                "columns": "g,eg,rnats,rnatsm,rnascs,rnascsm,rnacls,rnaclsm,scl",
            },
            validate=validate,
        )
        return [
            {
                "id": gene,
                "symbol": row["Gene"],
                "url": f"https://www.proteinatlas.org/{gene}",
                "expression_and_location": row,
            }
            for row in rows
            if row["Ensembl"] == gene
        ][:limit], receipts

    if source == "kegg":
        gene = _cross_reference(protein, "GeneID", r"\d+")

        def pairs(text, left, right):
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

        mapped = fetch(
            FUNCTIONAL_ENDPOINTS[source] + f"conv/hsa/ncbi-geneid:{gene}",
            response_format="text",
            validate=lambda text: pairs(text, f"ncbi-geneid:{gene}", r"hsa:\d+"),
        )
        identifiers = {row[1] for row in pairs(mapped, f"ncbi-geneid:{gene}", r"hsa:\d+")}
        if not identifiers:
            return [], receipts
        if len(identifiers) != 1:
            raise RetrievalUnavailable("ambiguous_kegg_gene_identifier")
        identifier = identifiers.pop()
        linked = fetch(
            FUNCTIONAL_ENDPOINTS[source] + f"link/pathway/{quote(identifier, safe=':')}",
            response_format="text",
            validate=lambda text: pairs(text, identifier, r"path:hsa\d{5}"),
        )
        ids = sorted({row[1] for row in pairs(linked, identifier, r"path:hsa\d{5}")})[:limit]
        names = {}
        # KEGG list accepts at most ten identifiers per request.
        for start in range(0, len(ids), 10):
            batch = ids[start : start + 10]

            def validate_names(text, batch=batch):
                rows = pairs(text, r"(?:path:)?hsa\d{5}", r".+")
                _require(
                    {row[0].removeprefix("path:") for row in rows}
                    == {item.removeprefix("path:") for item in batch}
                )

            listed = fetch(
                FUNCTIONAL_ENDPOINTS[source] + "list/" + "+".join(batch),
                response_format="text",
                validate=validate_names,
            )
            names.update(
                {
                    row[0].removeprefix("path:"): row[1]
                    for row in pairs(listed, r"(?:path:)?hsa\d{5}", r".+")
                }
            )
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
    raise ValueError(f"unsupported functional database: {source}")

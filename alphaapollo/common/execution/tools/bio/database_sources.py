"""Fixed gene queries and biological result normalization for public databases."""

from __future__ import annotations

import os
from typing import Any

from .functional_sources import (
    FUNCTIONAL_ENDPOINTS,
    FUNCTIONAL_RATE_CEILINGS,
    query_functional_database,
)
from .retrieval_http import RetrievalHttpClient, RetrievalUnavailable

ENDPOINTS = {
    "pubmed": "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/",
    "opentargets": "https://api.platform.opentargets.org/api/v4/graphql",
    "string": "https://version-12-5.string-db.org/api/json/",
    "uniprot": "https://rest.uniprot.org/uniprotkb/search",
    **FUNCTIONAL_ENDPOINTS,
}
RATE_CEILINGS = {
    "pubmed": 3.0,
    "opentargets": 2.0,
    "string": 1.0,
    "uniprot": 2.0,
    **FUNCTIONAL_RATE_CEILINGS,
}


def _require(condition: bool) -> None:
    if not condition:
        raise RetrievalUnavailable("invalid_provider_response")


def query_database(
    client: RetrievalHttpClient,
    source: str,
    candidate: str,
    *,
    species: int,
    limit: int,
    rate: float,
    api_key_env: str | None = None,
    refresh: bool = False,
    reviewed_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return cited rows plus request provenance; identifiers never become arbitrary queries."""
    receipts: list[dict[str, Any]] = []

    def fetch(url, *, params=None, body=None, validate):
        response = client.request(
            source,
            url,
            params=params,
            body=body,
            requests_per_second=rate,
            refresh=refresh,
            validate=validate,
        )
        receipts.append(
            {
                key: value
                for key, value in response.items()
                if key not in {"payload", "raw_response"}
            }
        )
        return response["payload"]

    if source in FUNCTIONAL_ENDPOINTS:
        if source in {"hpa", "kegg"} and species != 9606:
            raise RetrievalUnavailable(f"{source}_requires_human_species")
        proteins, mapping_receipts = query_database(
            client,
            "uniprot",
            candidate,
            species=species,
            limit=1,
            rate=min(rate, RATE_CEILINGS["uniprot"]),
            refresh=refresh,
            reviewed_only=True,
        )
        if not proteins:
            proteins, fallback_receipts = query_database(
                client,
                "uniprot",
                candidate,
                species=species,
                limit=1,
                rate=min(rate, RATE_CEILINGS["uniprot"]),
                refresh=refresh,
            )
            mapping_receipts.extend(fallback_receipts)
        if not proteins:
            return [], mapping_receipts
        rows, receipts = query_functional_database(
            client,
            source,
            proteins[0],
            candidate=candidate,
            species=species,
            limit=limit,
            rate=rate,
            refresh=refresh,
        )
        return rows, mapping_receipts + receipts

    if source == "pubmed":
        if api_key_env and not os.environ.get(api_key_env):
            raise RetrievalUnavailable("missing_credential")
        credentials = {"api_key": os.environ[api_key_env]} if api_key_env else {}

        def validate_search(value):
            _require(isinstance(value, dict) and not value.get("error"))
            result = value.get("esearchresult")
            _require(isinstance(result, dict) and not result.get("ERROR"))
            ids = result.get("idlist")
            _require(isinstance(ids, list) and all(isinstance(x, str) and x.isdigit() for x in ids))

        result = fetch(
            ENDPOINTS[source] + "esearch.fcgi",
            params={
                "db": "pubmed",
                "term": f'"{candidate}"[Title/Abstract]',
                "retmode": "json",
                "retmax": limit,
                "sort": "relevance",
                "tool": "AlphaApollo-Bio",
                **credentials,
            },
            validate=validate_search,
        )
        ids = result["esearchresult"]["idlist"]
        if not ids:
            return [], receipts

        def validate_summary(value):
            _require(isinstance(value, dict) and not value.get("error"))
            data = value.get("result")
            _require(isinstance(data, dict))
            for identifier in ids:
                row = data.get(identifier)
                _require(
                    isinstance(row, dict)
                    and isinstance(row.get("title"), str)
                    and bool(row["title"])
                )

        summaries = fetch(
            ENDPOINTS[source] + "esummary.fcgi",
            params={"db": "pubmed", "id": ",".join(ids), "retmode": "json", **credentials},
            validate=validate_summary,
        )["result"]
        return [
            {
                "id": identifier,
                "title": summaries[identifier]["title"],
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/",
                "publication_date": summaries[identifier].get("pubdate"),
            }
            for identifier in ids
        ], receipts

    if source == "uniprot":

        def validate(value):
            _require(isinstance(value, dict) and isinstance(value.get("results"), list))
            for row in value["results"]:
                _require(isinstance(row, dict) and isinstance(row.get("primaryAccession"), str))
                references = row.get("uniProtKBCrossReferences", [])
                _require(isinstance(references, list))
                for reference in references:
                    _require(isinstance(reference, dict))
                    properties = reference.get("properties", [])
                    _require(
                        isinstance(properties, list)
                        and all(isinstance(item, dict) for item in properties)
                    )

        data = fetch(
            ENDPOINTS[source],
            params={
                "query": f"gene_exact:{candidate} AND organism_id:{species}"
                + (" AND reviewed:true" if reviewed_only else ""),
                "format": "json",
                "size": limit,
            },
            validate=validate,
        )
        return [
            {
                "id": row["primaryAccession"],
                "url": f"https://www.uniprot.org/uniprotkb/{row['primaryAccession']}",
                "protein": row.get("proteinDescription", {}),
                "genes": row.get("genes", []),
                "organism": row.get("organism", {}),
                "cross_references": row.get("uniProtKBCrossReferences", []),
            }
            for row in data["results"]
        ], receipts

    if source == "string":

        def validate_ids(value):
            _require(isinstance(value, list))
            for row in value:
                _require(isinstance(row, dict) and isinstance(row.get("stringId"), str))

        try:
            mapped = fetch(
                ENDPOINTS[source] + "get_string_ids",
                params={
                    "identifiers": candidate,
                    "species": species,
                    "limit": 1,
                    "caller_identity": "AlphaApollo-Bio",
                },
                validate=validate_ids,
            )
        except RetrievalUnavailable as error:
            # STRING documents 404 here as an unresolved identifier, not a provider outage.
            if str(error) == "http_404":
                return [], receipts
            raise
        if not mapped:
            return [], receipts

        def validate_network(value):
            _require(isinstance(value, list))
            for row in value:
                _require(
                    isinstance(row, dict)
                    and isinstance(row.get("stringId_A"), str)
                    and isinstance(row.get("stringId_B"), str)
                    and isinstance(row.get("score"), (int, float))
                )

        network = fetch(
            ENDPOINTS[source] + "interaction_partners",
            params={
                "identifiers": mapped[0]["stringId"],
                "species": species,
                "limit": limit,
                "caller_identity": "AlphaApollo-Bio",
            },
            validate=validate_network,
        )
        return [
            {**row, "url": f"https://string-db.org/network/{mapped[0]['stringId']}"}
            for row in network[:limit]
        ], receipts

    if source == "opentargets":
        if species != 9606:
            raise RetrievalUnavailable("opentargets_requires_human_species")

        def validate_search(value):
            _require(isinstance(value, dict) and not value.get("errors"))
            data = value.get("data", {}).get("search")
            _require(isinstance(data, dict) and isinstance(data.get("hits"), list))
            for hit in data["hits"]:
                _require(
                    isinstance(hit, dict)
                    and isinstance(hit.get("id"), str)
                    and isinstance(hit.get("name"), str)
                )

        search = fetch(
            ENDPOINTS[source],
            body={
                "query": 'query($q:String!){search(queryString:$q,entityNames:["target"],'
                "page:{index:0,size:10}){hits{id name}}}",
                "variables": {"q": candidate},
            },
            validate=validate_search,
        )
        hits = [
            hit
            for hit in search["data"]["search"]["hits"]
            if hit["name"] == candidate or hit["id"] == candidate
        ]
        if not hits:
            return [], receipts
        if len(hits) != 1:
            raise RetrievalUnavailable("ambiguous_target_identifier")

        def validate_target(value):
            _require(isinstance(value, dict) and not value.get("errors"))
            target = value.get("data", {}).get("target")
            _require(isinstance(target, dict) and target.get("id") == hits[0]["id"])
            _require(isinstance(target.get("associatedDiseases", {}).get("rows"), list))
            _require(
                isinstance(target.get("approvedSymbol"), str)
                and isinstance(target.get("approvedName"), str)
            )

        target = fetch(
            ENDPOINTS[source],
            body={
                "query": "query($id:String!,$n:Int!){target(ensemblId:$id){id approvedSymbol "
                "approvedName associatedDiseases(page:{index:0,size:$n})"
                "{rows{score disease{id name}}}}}",
                "variables": {"id": hits[0]["id"], "n": limit},
            },
            validate=validate_target,
        )["data"]["target"]
        return [
            {
                "id": target["id"],
                "symbol": target["approvedSymbol"],
                "name": target["approvedName"],
                "url": f"https://platform.opentargets.org/target/{target['id']}",
                "disease_associations": target["associatedDiseases"]["rows"],
            }
        ], receipts
    raise ValueError(f"unsupported database: {source}")

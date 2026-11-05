"""Fixed gene queries and biological result normalization for public databases."""

from __future__ import annotations

import os
import re
from typing import Any
from xml.etree import ElementTree

from alphaapollo.domains.bio.tools.functional_sources import (
    FUNCTIONAL_ENDPOINTS,
    FUNCTIONAL_RATE_CEILINGS,
    query_functional_database,
)
from alphaapollo.domains.bio.tools.retrieval_http import RetrievalHttpClient, RetrievalUnavailable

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


def _pubmed_abstracts(text: str, identifiers: list[str]) -> dict[str, str | None]:
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        raise RetrievalUnavailable("invalid_provider_response") from error
    _require(root.tag == "PubmedArticleSet")
    abstracts = {}
    for tag, path in (("PubmedArticle", "MedlineCitation"), ("PubmedBookArticle", "BookDocument")):
        for article in root.findall(tag):
            identifier = article.findtext(f"{path}/PMID")
            _require(identifier in identifiers and identifier not in abstracts)
            prefix = f"{path}/Article" if tag == "PubmedArticle" else path
            sections = []
            for section in article.findall(f"{prefix}/Abstract/AbstractText"):
                value = "".join(section.itertext()).strip()
                label = section.get("Label")
                if value:
                    sections.append(f"{label}: {value}" if label else value)
            abstracts[identifier] = "\n".join(sections) or None
    _require(set(abstracts) == set(identifiers))
    return abstracts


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

    def fetch(
        url, *, params=None, body=None, validate, not_found_is_empty=False, response_format="json"
    ):
        response = client.request(
            source,
            url,
            params=params,
            body=body,
            requests_per_second=rate,
            refresh=refresh,
            validate=validate,
            not_found_is_empty=not_found_is_empty,
            response_format=response_format,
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
        rows = [
            {
                "id": identifier,
                "title": summaries[identifier]["title"],
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/",
                "publication_date": summaries[identifier].get("pubdate"),
            }
            for identifier in ids
        ]
        try:
            text = fetch(
                ENDPOINTS[source] + "efetch.fcgi",
                params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml", **credentials},
                response_format="text",
                validate=lambda text: _pubmed_abstracts(text, ids),
            )
            abstracts = _pubmed_abstracts(text, ids)
            for row in rows:
                row.update(
                    abstract=abstracts[row["id"]],
                    abstract_status="available" if abstracts[row["id"]] else "not_provided",
                )
        except RetrievalUnavailable as error:
            for row in rows:
                row.update(abstract=None, abstract_status="unavailable", abstract_error=str(error))
                if error.details:
                    row["abstract_error_details"] = error.details
        return rows, receipts

    if source == "uniprot":

        def validate(value):
            _require(isinstance(value, dict) and isinstance(value.get("results"), list))
            for row in value["results"]:
                _require(isinstance(row, dict) and isinstance(row.get("primaryAccession"), str))
                comments = row.get("comments", [])
                _require(isinstance(comments, list))
                for comment in comments:
                    _require(isinstance(comment, dict))
                    if comment.get("commentType") == "FUNCTION":
                        _require(isinstance(comment.get("texts", []), list))
                        for text in comment.get("texts", []):
                            _require(isinstance(text, dict) and isinstance(text.get("value"), str))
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
                "function": [
                    text
                    for comment in row.get("comments", [])
                    if comment.get("commentType") == "FUNCTION"
                    for text in comment.get("texts", [])
                ],
                "subcellular_location": [
                    comment
                    for comment in row.get("comments", [])
                    if comment.get("commentType") == "SUBCELLULAR LOCATION"
                ],
            }
            for row in data["results"]
        ], receipts

    if source == "string":

        def validate_ids(value):
            _require(isinstance(value, list))
            for row in value:
                _require(isinstance(row, dict) and isinstance(row.get("stringId"), str))

        mapped = fetch(
            ENDPOINTS[source] + "get_string_ids",
            params={
                "identifiers": candidate,
                "species": species,
                "limit": 1,
                "caller_identity": "AlphaApollo-Bio",
            },
            validate=validate_ids,
            not_found_is_empty=True,
        )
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
                for field in ("preferredName_A", "preferredName_B"):
                    _require(row.get(field) is None or isinstance(row[field], str))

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
        proteins = {}

        def protein_context(symbol):
            if symbol in proteins:
                return proteins[symbol]
            context = {"symbol": symbol}
            try:
                if not isinstance(symbol, str) or not re.fullmatch(
                    r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", symbol
                ):
                    raise RetrievalUnavailable("missing_or_invalid_partner_gene_symbol")
                profiles, profile_receipts = query_database(
                    client,
                    "uniprot",
                    symbol,
                    species=species,
                    limit=1,
                    rate=min(rate, RATE_CEILINGS["uniprot"]),
                    refresh=refresh,
                    reviewed_only=True,
                )
                receipts.extend(profile_receipts)
                if not profiles:
                    profiles, profile_receipts = query_database(
                        client,
                        "uniprot",
                        symbol,
                        species=species,
                        limit=1,
                        rate=min(rate, RATE_CEILINGS["uniprot"]),
                        refresh=refresh,
                    )
                    receipts.extend(profile_receipts)
                if profiles:
                    context.update(
                        status="matched",
                        **{
                            key: profiles[0][key]
                            for key in (
                                "id",
                                "url",
                                "protein",
                                "genes",
                                "function",
                                "subcellular_location",
                            )
                        },
                    )
                else:
                    context["status"] = "no_match"
            except RetrievalUnavailable as error:
                context.update(status="unavailable", error=str(error))
                if error.details:
                    context["error_details"] = error.details
            proteins[symbol] = context
            return context

        return [
            {
                **row,
                "url": f"https://string-db.org/network/{mapped[0]['stringId']}",
                "protein_a": protein_context(row.get("preferredName_A")),
                "protein_b": protein_context(row.get("preferredName_B")),
            }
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

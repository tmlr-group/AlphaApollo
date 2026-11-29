"""Fixed gene queries and biological result normalization for public databases."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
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


@dataclass(slots=True)
class _QuerySession:
    client: RetrievalHttpClient
    source: str
    species: int
    limit: int
    rate: float
    refresh: bool
    receipts: list[dict[str, Any]] = field(default_factory=list)

    def fetch(
        self,
        url: str,
        *,
        params=None,
        body=None,
        validate,
        not_found_is_empty: bool = False,
        response_format: str = "json",
    ) -> Any:
        response = self.client.request(
            self.source,
            url,
            params=params,
            body=body,
            requests_per_second=self.rate,
            refresh=self.refresh,
            validate=validate,
            not_found_is_empty=not_found_is_empty,
            response_format=response_format,
        )
        self.receipts.append(
            {
                key: value
                for key, value in response.items()
                if key not in {"payload", "raw_response"}
            }
        )
        return response["payload"]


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


def _resolve_uniprot_profile(
    session: _QuerySession, symbol: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    uniprot_rate = min(session.rate, RATE_CEILINGS["uniprot"])
    proteins, mapping_receipts = query_database(
        session.client,
        "uniprot",
        symbol,
        species=session.species,
        limit=1,
        rate=uniprot_rate,
        refresh=session.refresh,
        reviewed_only=True,
    )
    if not proteins:
        proteins, fallback_receipts = query_database(
            session.client,
            "uniprot",
            symbol,
            species=session.species,
            limit=1,
            rate=uniprot_rate,
            refresh=session.refresh,
        )
        mapping_receipts.extend(fallback_receipts)
    return proteins, mapping_receipts


def _query_functional_source(
    session: _QuerySession, candidate: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if session.source in {"hpa", "kegg"} and session.species != 9606:
        raise RetrievalUnavailable(f"{session.source}_requires_human_species")
    proteins, mapping_receipts = _resolve_uniprot_profile(session, candidate)
    if not proteins:
        return [], mapping_receipts
    rows, functional_receipts = query_functional_database(
        session.client,
        session.source,
        proteins[0],
        candidate=candidate,
        species=session.species,
        limit=session.limit,
        rate=session.rate,
        refresh=session.refresh,
    )
    return rows, mapping_receipts + functional_receipts


def _query_pubmed(
    session: _QuerySession, candidate: str, *, api_key_env: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if api_key_env and not os.environ.get(api_key_env):
        raise RetrievalUnavailable("missing_credential")
    credentials = {"api_key": os.environ[api_key_env]} if api_key_env else {}
    endpoint = ENDPOINTS["pubmed"]

    def validate_search(value: Any) -> None:
        _require(isinstance(value, dict) and not value.get("error"))
        result = value.get("esearchresult")
        _require(isinstance(result, dict) and not result.get("ERROR"))
        ids = result.get("idlist")
        _require(isinstance(ids, list) and all(isinstance(x, str) and x.isdigit() for x in ids))

    result = session.fetch(
        endpoint + "esearch.fcgi",
        params={
            "db": "pubmed",
            "term": f'"{candidate}"[Title/Abstract]',
            "retmode": "json",
            "retmax": session.limit,
            "sort": "relevance",
            "tool": "AlphaApollo-Bio",
            **credentials,
        },
        validate=validate_search,
    )
    ids = result["esearchresult"]["idlist"]
    if not ids:
        return [], session.receipts

    def validate_summary(value: Any) -> None:
        _require(isinstance(value, dict) and not value.get("error"))
        data = value.get("result")
        _require(isinstance(data, dict))
        for identifier in ids:
            row = data.get(identifier)
            _require(
                isinstance(row, dict) and isinstance(row.get("title"), str) and bool(row["title"])
            )

    summaries = session.fetch(
        endpoint + "esummary.fcgi",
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
        text = session.fetch(
            endpoint + "efetch.fcgi",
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
    return rows, session.receipts


def _query_uniprot(
    session: _QuerySession, candidate: str, *, reviewed_only: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def validate(value: Any) -> None:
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

    data = session.fetch(
        ENDPOINTS["uniprot"],
        params={
            "query": f"gene_exact:{candidate} AND organism_id:{session.species}"
            + (" AND reviewed:true" if reviewed_only else ""),
            "format": "json",
            "size": session.limit,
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
    ], session.receipts


def _string_protein_context(
    session: _QuerySession, symbol: Any, *, cache: dict[Any, dict[str, Any]]
) -> dict[str, Any]:
    if symbol in cache:
        return cache[symbol]
    context: dict[str, Any] = {"symbol": symbol}
    try:
        if not isinstance(symbol, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", symbol
        ):
            raise RetrievalUnavailable("missing_or_invalid_partner_gene_symbol")
        profiles, profile_receipts = _resolve_uniprot_profile(session, symbol)
        session.receipts.extend(profile_receipts)
        if profiles:
            context.update(
                status="matched",
                **{
                    key: profiles[0][key]
                    for key in ("id", "url", "protein", "genes", "function", "subcellular_location")
                },
            )
        else:
            context["status"] = "no_match"
    except RetrievalUnavailable as error:
        context.update(status="unavailable", error=str(error))
        if error.details:
            context["error_details"] = error.details
    cache[symbol] = context
    return context


def _query_string(
    session: _QuerySession, candidate: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    endpoint = ENDPOINTS["string"]

    def validate_ids(value: Any) -> None:
        _require(isinstance(value, list))
        for row in value:
            _require(isinstance(row, dict) and isinstance(row.get("stringId"), str))

    mapped = session.fetch(
        endpoint + "get_string_ids",
        params={
            "identifiers": candidate,
            "species": session.species,
            "limit": 1,
            "caller_identity": "AlphaApollo-Bio",
        },
        validate=validate_ids,
        not_found_is_empty=True,
    )
    if not mapped:
        return [], session.receipts

    def validate_network(value: Any) -> None:
        _require(isinstance(value, list))
        for row in value:
            _require(
                isinstance(row, dict)
                and isinstance(row.get("stringId_A"), str)
                and isinstance(row.get("stringId_B"), str)
                and isinstance(row.get("score"), (int, float))
            )
            for field_name in ("preferredName_A", "preferredName_B"):
                _require(row.get(field_name) is None or isinstance(row[field_name], str))

    network = session.fetch(
        endpoint + "interaction_partners",
        params={
            "identifiers": mapped[0]["stringId"],
            "species": session.species,
            "limit": session.limit,
            "caller_identity": "AlphaApollo-Bio",
        },
        validate=validate_network,
    )
    proteins: dict[Any, dict[str, Any]] = {}
    return [
        {
            **row,
            "url": f"https://string-db.org/network/{mapped[0]['stringId']}",
            "protein_a": _string_protein_context(
                session, row.get("preferredName_A"), cache=proteins
            ),
            "protein_b": _string_protein_context(
                session, row.get("preferredName_B"), cache=proteins
            ),
        }
        for row in network[: session.limit]
    ], session.receipts


def _query_opentargets(
    session: _QuerySession, candidate: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if session.species != 9606:
        raise RetrievalUnavailable("opentargets_requires_human_species")
    endpoint = ENDPOINTS["opentargets"]

    def validate_search(value: Any) -> None:
        _require(isinstance(value, dict) and not value.get("errors"))
        data = value.get("data", {}).get("search")
        _require(isinstance(data, dict) and isinstance(data.get("hits"), list))
        for hit in data["hits"]:
            _require(
                isinstance(hit, dict)
                and isinstance(hit.get("id"), str)
                and isinstance(hit.get("name"), str)
            )

    search = session.fetch(
        endpoint,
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
        return [], session.receipts
    if len(hits) != 1:
        raise RetrievalUnavailable("ambiguous_target_identifier")

    def validate_target(value: Any) -> None:
        _require(isinstance(value, dict) and not value.get("errors"))
        target = value.get("data", {}).get("target")
        _require(isinstance(target, dict) and target.get("id") == hits[0]["id"])
        _require(isinstance(target.get("associatedDiseases", {}).get("rows"), list))
        _require(
            isinstance(target.get("approvedSymbol"), str)
            and isinstance(target.get("approvedName"), str)
        )

    target = session.fetch(
        endpoint,
        body={
            "query": "query($id:String!,$n:Int!){target(ensemblId:$id){id approvedSymbol "
            "approvedName associatedDiseases(page:{index:0,size:$n})"
            "{rows{score disease{id name}}}}}",
            "variables": {"id": hits[0]["id"], "n": session.limit},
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
    ], session.receipts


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
    session = _QuerySession(
        client=client, source=source, species=species, limit=limit, rate=rate, refresh=refresh
    )
    if source in FUNCTIONAL_ENDPOINTS:
        return _query_functional_source(session, candidate)
    if source == "pubmed":
        return _query_pubmed(session, candidate, api_key_env=api_key_env)
    if source == "uniprot":
        return _query_uniprot(session, candidate, reviewed_only=reviewed_only)
    if source == "string":
        return _query_string(session, candidate)
    if source == "opentargets":
        return _query_opentargets(session, candidate)
    raise ValueError(f"unsupported database: {source}")

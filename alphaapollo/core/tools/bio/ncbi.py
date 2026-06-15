"""Fixture-first NCBI-style normalizers for PubMed, PMC, and GEO evidence."""
from __future__ import annotations

from typing import Any, Mapping

from .models import BiologyEvidenceResult, ExpressionDatasetRecord, LiteratureEvidenceRecord

__all__ = [
    "normalize_geo_fixture",
    "normalize_pmc_idconv_fixture",
    "normalize_pubmed_fixture",
]


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (tuple, list)):
        return tuple(str(item) for item in value if item is not None)
    return (str(value),)


def _as_str_mapping(value: Any) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): str(item) for key, item in value.items() if item is not None}


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _record_raw_ref(item: Mapping[str, Any], fixture_ref: str, index: int = 0) -> str:
    raw_ref = item.get("raw_ref")
    if raw_ref:
        return str(raw_ref)
    return f"{fixture_ref}#records[{index}]"


def _literature_record(
    item: Mapping[str, Any],
    *,
    source: str,
    fixture_ref: str,
    index: int = 0,
) -> LiteratureEvidenceRecord:
    """Normalize one PubMed/PMC-like item into a literature evidence record."""

    provenance = (f"fixture:{fixture_ref}",) + _as_tuple(item.get("provenance"))
    return LiteratureEvidenceRecord(
        source=str(item.get("source") or source),
        pmid=str(item.get("pmid") or ""),
        pmcid=str(item.get("pmcid") or ""),
        doi=str(item.get("doi") or ""),
        title=str(item.get("title") or ""),
        journal=str(item.get("journal") or ""),
        year=_as_optional_int(item.get("year")),
        authors=_as_tuple(item.get("authors")),
        abstract=str(item.get("abstract") or ""),
        mesh_terms=_as_tuple(item.get("mesh_terms")),
        links=_as_str_mapping(item.get("links")),
        provenance=tuple(dict.fromkeys(provenance)),
        warnings=_as_tuple(item.get("warnings")),
        raw_ref=_record_raw_ref(item, fixture_ref, index),
    )


def _literature_result(
    payload: Mapping[str, Any],
    *,
    query: str,
    fixture_ref: str,
    limit: int,
    source: str,
    normalizer_name: str,
) -> BiologyEvidenceResult:
    records_payload = payload.get("records") or ()
    records = tuple(
        _literature_record(item, source=source, fixture_ref=fixture_ref, index=index)
        for index, item in enumerate(records_payload)
        if isinstance(item, Mapping)
    )[:limit]
    provenance = (f"fixture:{fixture_ref}", f"{normalizer_name}:v1")
    if not records:
        return BiologyEvidenceResult(
            query=query,
            provider="fixture",
            status="empty",
            provenance=provenance,
            warnings=("empty_result",),
            errors=(),
        )
    return BiologyEvidenceResult(
        query=query,
        records=records,
        provider="fixture",
        status="ok",
        provenance=provenance,
        warnings=(),
        errors=(),
    )


def normalize_pubmed_fixture(
    payload: Mapping[str, Any],
    *,
    query: str,
    fixture_ref: str,
    limit: int = 5,
) -> BiologyEvidenceResult:
    """Normalize a PubMed-style fixture payload into typed evidence records."""

    return _literature_result(
        payload,
        query=query,
        fixture_ref=fixture_ref,
        limit=limit,
        source="pubmed",
        normalizer_name="normalize_pubmed_fixture",
    )


def normalize_pmc_idconv_fixture(
    payload: Mapping[str, Any],
    *,
    query: str,
    fixture_ref: str,
    limit: int = 5,
) -> BiologyEvidenceResult:
    """Normalize a PMC ID Converter-style fixture payload into typed evidence records."""

    return _literature_result(
        payload,
        query=query,
        fixture_ref=fixture_ref,
        limit=limit,
        source="pmc",
        normalizer_name="normalize_pmc_idconv_fixture",
    )


def _expression_dataset_record(
    item: Mapping[str, Any],
    *,
    fixture_ref: str,
) -> ExpressionDatasetRecord:
    provenance = (f"fixture:{fixture_ref}",) + _as_tuple(item.get("provenance"))
    warnings = ("metadata_only_not_expression_analysis",) + _as_tuple(item.get("warnings"))
    return ExpressionDatasetRecord(
        accession=str(item.get("accession") or ""),
        record_type=str(item.get("record_type") or "series"),
        title=str(item.get("title") or ""),
        organism=str(item.get("organism") or ""),
        platforms=_as_tuple(item.get("platforms")),
        samples=_as_tuple(item.get("samples")),
        series=_as_tuple(item.get("series")),
        pubmed_ids=_as_tuple(item.get("pubmed_ids")),
        download_refs=_as_str_mapping(item.get("download_refs")),
        summary=str(item.get("summary") or ""),
        provenance=tuple(dict.fromkeys(provenance)),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def normalize_geo_fixture(
    payload: Mapping[str, Any],
    *,
    query: str,
    fixture_ref: str,
    limit: int = 5,
) -> BiologyEvidenceResult:
    """Normalize a GEO-style fixture payload into typed expression metadata."""

    records_payload = payload.get("records") or ()
    records = tuple(
        _expression_dataset_record(item, fixture_ref=fixture_ref)
        for item in records_payload
        if isinstance(item, Mapping)
    )[:limit]
    provenance = (f"fixture:{fixture_ref}", "normalize_geo_fixture:v1")
    if not records:
        return BiologyEvidenceResult(
            query=query,
            provider="fixture",
            status="empty",
            provenance=provenance,
            warnings=("empty_result",),
            errors=(),
        )
    return BiologyEvidenceResult(
        query=query,
        records=records,
        provider="fixture",
        status="ok",
        provenance=provenance,
        warnings=(),
        errors=(),
    )

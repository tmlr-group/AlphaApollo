"""Fixture-first UniProt-style protein evidence normalization."""
from __future__ import annotations

from typing import Any, Mapping

from .models import BiologyEvidenceResult, ProteinEvidenceRecord

__all__ = ["normalize_uniprot_fixture"]


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (tuple, list)):
        return tuple(str(item) for item in value if item is not None)
    return (str(value),)


def _as_xrefs(value: Any) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): _as_tuple(item) for key, item in value.items()}


def _protein_record(item: Mapping[str, Any], *, fixture_ref: str) -> ProteinEvidenceRecord:
    provenance = (
        f"fixture:{fixture_ref}",
        "normalize_uniprot_fixture:v1",
    ) + _as_tuple(item.get("provenance"))
    return ProteinEvidenceRecord(
        source=str(item.get("source") or "uniprot"),
        accession=str(item.get("accession") or ""),
        reviewed=item.get("reviewed") if isinstance(item.get("reviewed"), bool) else None,
        protein_name=str(item.get("protein_name") or ""),
        gene_names=_as_tuple(item.get("gene_names")),
        organism=str(item.get("organism") or ""),
        function=str(item.get("function") or ""),
        xrefs=_as_xrefs(item.get("xrefs")),
        citations=_as_tuple(item.get("citations")),
        provenance=tuple(dict.fromkeys(provenance)),
        warnings=_as_tuple(item.get("warnings")),
    )


def normalize_uniprot_fixture(
    payload: Mapping[str, Any],
    *,
    query: str,
    fixture_ref: str,
) -> BiologyEvidenceResult:
    """Normalize a UniProt-style fixture payload into protein evidence records."""

    records_payload = payload.get("records") or ()
    records = tuple(
        _protein_record(item, fixture_ref=fixture_ref)
        for item in records_payload
        if isinstance(item, Mapping)
    )
    provenance = (f"fixture:{fixture_ref}", "normalize_uniprot_fixture:v1")
    warnings = ("ambiguous_identifier",) if len(records) > 1 else ()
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
        warnings=warnings,
        errors=(),
    )

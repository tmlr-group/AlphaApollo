"""Fixture-first ChEMBL-style drug evidence normalization."""
from __future__ import annotations

from typing import Any, Mapping

from .models import BiologyEvidenceResult, DrugEvidenceRecord

__all__ = ["normalize_chembl_fixture"]


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (tuple, list)):
        return tuple(str(item) for item in value if item is not None)
    return (str(value),)


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_activity_tuple(value: Any) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, (tuple, list)):
        return ()
    return tuple(dict(item) for item in value if isinstance(item, Mapping))


def _drug_record(item: Mapping[str, Any], *, fixture_ref: str) -> DrugEvidenceRecord:
    activities = _as_activity_tuple(item.get("activities"))
    warnings = _as_tuple(item.get("warnings"))
    if activities and "activity_not_efficacy" not in warnings:
        warnings = ("activity_not_efficacy",) + warnings
    provenance = (
        f"fixture:{fixture_ref}",
        "normalize_chembl_fixture:v1",
    ) + _as_tuple(item.get("provenance"))
    return DrugEvidenceRecord(
        source=str(item.get("source") or "chembl"),
        chembl_id=str(item.get("chembl_id") or ""),
        pref_name=str(item.get("pref_name") or ""),
        synonyms=_as_tuple(item.get("synonyms")),
        max_phase=_as_optional_int(item.get("max_phase")),
        targets=_as_tuple(item.get("targets")),
        mechanisms=_as_tuple(item.get("mechanisms")),
        activities=activities,
        indications=_as_tuple(item.get("indications")),
        provenance=tuple(dict.fromkeys(provenance)),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def normalize_chembl_fixture(
    payload: Mapping[str, Any],
    *,
    query: str,
    target: str | None,
    fixture_ref: str,
) -> BiologyEvidenceResult:
    """Normalize a ChEMBL-style fixture into drug evidence records."""

    records_payload = payload.get("records") or ()
    records = tuple(
        _drug_record(item, fixture_ref=fixture_ref)
        for item in records_payload
        if isinstance(item, Mapping)
    )
    provenance = (f"fixture:{fixture_ref}", "normalize_chembl_fixture:v1")
    result_query = query if target is None else f"{query}|{target}"
    if not records:
        return BiologyEvidenceResult(
            query=result_query,
            provider="fixture",
            status="empty",
            provenance=provenance,
            warnings=("empty_result",),
            errors=(),
        )
    return BiologyEvidenceResult(
        query=result_query,
        records=records,
        provider="fixture",
        status="ok",
        provenance=provenance,
        warnings=(),
        errors=(),
    )

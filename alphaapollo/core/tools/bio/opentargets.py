"""Fixture-first Open Targets-style target/disease evidence normalization."""
from __future__ import annotations

from typing import Any, Mapping

from .models import BiologyEvidenceResult, TargetDiseaseEvidenceRecord

__all__ = ["normalize_opentargets_fixture"]


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (tuple, list)):
        return tuple(str(item) for item in value if item is not None)
    return (str(value),)


def _as_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_float_mapping(value: Any) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        return {}
    scores: dict[str, float] = {}
    for key, item in value.items():
        score = _as_optional_float(item)
        if score is not None:
            scores[str(key)] = score
    return scores


def _association_record(
    item: Mapping[str, Any],
    *,
    fixture_ref: str,
) -> TargetDiseaseEvidenceRecord:
    provenance = (
        f"fixture:{fixture_ref}",
        "normalize_opentargets_fixture:v1",
    ) + _as_tuple(item.get("provenance"))
    return TargetDiseaseEvidenceRecord(
        source=str(item.get("source") or "open_targets"),
        target_id=str(item.get("target_id") or ""),
        target_symbol=str(item.get("target_symbol") or ""),
        disease_id=str(item.get("disease_id") or ""),
        disease_name=str(item.get("disease_name") or ""),
        association_score=_as_optional_float(item.get("association_score")),
        data_type_scores=_as_float_mapping(item.get("data_type_scores")),
        data_sources=_as_tuple(item.get("data_sources")),
        evidence_refs=_as_tuple(item.get("evidence_refs")),
        provenance=tuple(dict.fromkeys(provenance)),
        warnings=_as_tuple(item.get("warnings")),
    )


def normalize_opentargets_fixture(
    payload: Mapping[str, Any],
    *,
    target: str,
    disease: str | None,
    fixture_ref: str,
) -> BiologyEvidenceResult:
    """Normalize an Open Targets-style fixture into target/disease records."""

    records_payload = payload.get("records") or ()
    records = tuple(
        _association_record(item, fixture_ref=fixture_ref)
        for item in records_payload
        if isinstance(item, Mapping)
    )
    provenance = (f"fixture:{fixture_ref}", "normalize_opentargets_fixture:v1")
    warnings = ("disease_id_required",) if disease is None else ()
    query = target if disease is None else f"{target}|{disease}"
    if not records:
        return BiologyEvidenceResult(
            query=query,
            provider="fixture",
            status="empty",
            provenance=provenance,
            warnings=tuple(dict.fromkeys(warnings + ("empty_result",))),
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

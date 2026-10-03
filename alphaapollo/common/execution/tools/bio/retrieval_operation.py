"""Fixed in-container operation for the Apollo-Bio retrieval tool."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from retrieval import EvidenceRetriever, EvidenceSnapshot

_WORKSPACE = Path("/workspace")
_ARGUMENTS = {
    "candidate_ids",
    "evidence_kinds",
    "max_records_per_candidate",
    "provider",
    "snapshot_revision",
    "snapshot_digest",
    "query_digest",
}


def _input_path(request: Mapping[str, Any], logical_name: str) -> Path:
    for item in request["inputs"]:
        if item["logical_name"] == logical_name:
            return _WORKSPACE / item["relative_path"]
    raise ValueError(f"request has no {logical_name!r} input")


def _names(arguments: Mapping[str, Any], field: str) -> tuple[str, ...]:
    values = arguments[field]
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or not values
        or any(not isinstance(value, str) or not value.strip() for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{field} must be unique non-empty strings")
    return tuple(values)


def bio_retrieve(request: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = request["arguments"]
    if not isinstance(arguments, Mapping) or set(arguments) != _ARGUMENTS:
        raise ValueError("retrieval arguments do not match the fixed operation contract")
    for field in ("provider", "snapshot_revision", "snapshot_digest", "query_digest"):
        if not isinstance(arguments[field], str) or not arguments[field].strip():
            raise ValueError(f"{field} must be a non-empty string")

    snapshot = EvidenceSnapshot.from_jsonl(
        _input_path(request, "evidence_snapshot").read_bytes(),
        provider=arguments["provider"],
        revision=arguments["snapshot_revision"],
        digest=arguments["snapshot_digest"],
        query_digest=arguments["query_digest"],
    )
    return {
        "data": EvidenceRetriever(snapshot).retrieve(
            candidate_ids=_names(arguments, "candidate_ids"),
            evidence_kinds=_names(arguments, "evidence_kinds"),
            max_records_per_candidate=arguments["max_records_per_candidate"],
        ),
        "outputs": [],
    }


OPERATIONS = {"bio_retrieve": bio_retrieve}

"""Fixed in-container operations for RDKit chemical evidence."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from chemistry import ChemistryCatalog

_WORKSPACE = Path("/workspace")


def _catalog(request: Mapping[str, Any]) -> ChemistryCatalog:
    for item in request["inputs"]:
        if item["logical_name"] == "chemical_catalog":
            path = _WORKSPACE / item["relative_path"]
            return ChemistryCatalog.from_payload(json.loads(path.read_text(encoding="utf-8")))
    raise ValueError("request has no chemical_catalog input")


def compound_profile(request: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = request["arguments"]
    if not isinstance(arguments, Mapping) or set(arguments) != {"candidate_ids"}:
        raise ValueError("compound_profile arguments do not match the fixed contract")
    return {"data": _catalog(request).profile(arguments["candidate_ids"]), "outputs": []}


def compound_similarity(request: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = request["arguments"]
    if not isinstance(arguments, Mapping) or set(arguments) != {
        "query_candidate_id",
        "reference_candidate_ids",
    }:
        raise ValueError("compound_similarity arguments do not match the fixed contract")
    return {
        "data": _catalog(request).similarity(
            arguments["query_candidate_id"], arguments["reference_candidate_ids"]
        ),
        "outputs": [],
    }


OPERATIONS = {
    "compound_profile": compound_profile,
    "compound_similarity": compound_similarity,
}

# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bounded inline JSON projections for oversized bio_database_retrieve payloads.

Full retrieval payloads are always stored unmodified in the content-addressed
artifact store. Live multi-candidate queries across all public biological
databases (especially Reactome pathway participants and UniProt cross-references)
can exceed several megabytes and overflow model context limits if returned raw
inline. This module compacts only inline stdout when it exceeds
``MAX_DATABASE_RETRIEVE_STDOUT_BYTES`` while preserving valid JSON and decision-
relevant biological evidence.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

MAX_DATABASE_RETRIEVE_STDOUT_BYTES = 64 * 1024

_INLINE_COMPACTED_NOTE = (
    "Full database retrieval payload is stored in the returned artifact; this "
    "inline view is compacted to fit model context. Query fewer candidates or "
    "specific sources for uncompacted per-record detail."
)

_COMPACTION_STAGES: tuple[tuple[int, int], ...] = ((5, 240), (3, 200), (2, 160), (1, 140))

_REACTOME_SCALARS = (
    "id",
    "name",
    "species",
    "is_inferred",
    "protein_id",
    "url",
    "participant_count",
    "event_count",
    "context_status",
)
_STRING_SCALARS = ("stringId_A", "stringId_B", "preferredName_A", "preferredName_B", "score", "url")
_PUBMED_SCALARS = ("id", "title", "publication_date", "url", "abstract_status")


def _validate_max_bytes(max_bytes: int) -> int:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    return max_bytes


def _dump(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _fits(encoded: str, max_bytes: int) -> bool:
    return len(encoded.encode("utf-8")) <= max_bytes


def _truncate_text(value: str, limit: int) -> str:
    return value[:limit] + "..." if len(value) > limit else value


def _compact_scalar(value: Any, limit: int) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _truncate_text(value, limit)
    if isinstance(value, list):
        return f"<{len(value)} items>"
    if isinstance(value, Mapping):
        return f"<{len(value)} fields>"
    return _truncate_text(str(value), limit)


def _pick_scalars(mapping: Mapping[str, Any], keys: tuple[str, ...], limit: int) -> dict[str, Any]:
    return {key: _compact_scalar(mapping[key], limit) for key in keys if key in mapping}


def _compact_generic_value(value: Any, *, text_limit: int, depth: int = 0) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _truncate_text(value, text_limit)
    if depth >= 2:
        return _compact_scalar(value, text_limit)
    if isinstance(value, list):
        return [
            _compact_generic_value(item, text_limit=text_limit, depth=depth + 1)
            for item in value[:5]
        ]
    if isinstance(value, Mapping):
        return {
            _truncate_text(str(key), 64): _compact_generic_value(
                val, text_limit=text_limit, depth=depth + 1
            )
            for key, val in list(value.items())[:12]
        }
    return _truncate_text(str(value), text_limit)


def _extract_uniprot_genes(raw: Any, limit: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    names: list[str] = []
    for item in raw[:5]:
        if isinstance(item, str) and item:
            names.append(_truncate_text(item, limit))
        elif isinstance(item, Mapping):
            gene_name = item.get("geneName")
            val = gene_name.get("value") if isinstance(gene_name, Mapping) else gene_name
            if isinstance(val, str) and val:
                names.append(_truncate_text(val, limit))
    return names


def _extract_uniprot_protein_name(raw: Any, limit: int) -> Any:
    if isinstance(raw, str):
        return _truncate_text(raw, limit)
    if not isinstance(raw, Mapping):
        return _compact_scalar(raw, limit)
    for key in ("recommendedName", "submissionNames", "alternativeNames"):
        node = raw.get(key)
        if isinstance(node, list) and node:
            node = node[0]
        if isinstance(node, Mapping):
            full_name = node.get("fullName")
            val = full_name.get("value") if isinstance(full_name, Mapping) else full_name
            if isinstance(val, str) and val:
                return _truncate_text(val, limit)
    return _compact_generic_value(raw, text_limit=limit)


def _extract_uniprot_locations(raw: Any, limit: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    locations: list[str] = []
    seen: set[str] = set()
    for item in raw:
        candidates: list[Any] = []
        if isinstance(item, str):
            candidates.append(item)
        elif isinstance(item, Mapping):
            sub_locs = item.get("subcellularLocations")
            if isinstance(sub_locs, list):
                for entry in sub_locs:
                    if isinstance(entry, Mapping):
                        loc = entry.get("location")
                        candidates.append(loc.get("value") if isinstance(loc, Mapping) else loc)
            elif "value" in item:
                candidates.append(item.get("value"))
        for val in candidates:
            if isinstance(val, str) and val and val not in seen:
                seen.add(val)
                locations.append(_truncate_text(val, limit))
                if len(locations) >= 5:
                    return locations
    return locations


def _extract_uniprot_functions(raw: Any, *, text_limit: int, max_items: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw[:max_items]:
        val = item.get("value") if isinstance(item, Mapping) else item
        text = _compact_scalar(val, text_limit)
        if isinstance(text, str) and text:
            out.append(text)
    return out


def _compact_reactome(record: Mapping[str, Any], text_limit: int) -> dict[str, Any]:
    out = _pick_scalars(record, _REACTOME_SCALARS, text_limit)
    if isinstance(record.get("summary"), list):
        out["summary"] = [_compact_scalar(s, text_limit) for s in record["summary"][:2]]
    for src_key, dst_key, field, cap, lim in (
        ("events", "events", "name", 5, 120),
        ("participants", "participants", "name", 5, 120),
        ("literature_references", "literature_pmids", "pmid", 3, 32),
    ):
        items = record.get(src_key)
        if isinstance(items, list):
            out[dst_key] = [
                _compact_scalar(x.get(field), lim)
                for x in items[:cap]
                if isinstance(x, Mapping) and x.get(field) is not None
            ]
    return out


def _compact_uniprot(record: Mapping[str, Any], text_limit: int) -> dict[str, Any]:
    out = _pick_scalars(record, ("id", "url"), text_limit)
    if "genes" in record:
        out["genes"] = _extract_uniprot_genes(record["genes"], 64)
    if "protein" in record:
        out["protein"] = _extract_uniprot_protein_name(record["protein"], text_limit)
    if "organism" in record:
        org = record["organism"]
        sci = org.get("scientificName") if isinstance(org, Mapping) else None
        out["organism"] = (
            _truncate_text(sci, 80) if isinstance(sci, str) and sci else _compact_scalar(org, 80)
        )
    if isinstance(record.get("cross_references"), list):
        out["cross_reference_count"] = len(record["cross_references"])
    if functions := _extract_uniprot_functions(
        record.get("function"), text_limit=text_limit, max_items=2
    ):
        out["function"] = functions
    if locations := _extract_uniprot_locations(record.get("subcellular_location"), 80):
        out["subcellular_location"] = locations
    return out


def _compact_string_protein(protein: Mapping[str, Any], text_limit: int) -> dict[str, Any]:
    summary = _pick_scalars(protein, ("symbol", "status", "error", "id"), 120)
    if "genes" in protein and (genes := _extract_uniprot_genes(protein["genes"], 64)):
        summary["genes"] = genes
    if "protein" in protein:
        summary["protein"] = _extract_uniprot_protein_name(protein["protein"], 120)
    if functions := _extract_uniprot_functions(
        protein.get("function"), text_limit=min(text_limit, 160), max_items=1
    ):
        summary["function"] = functions[0]
    if locations := _extract_uniprot_locations(protein.get("subcellular_location"), 64):
        summary["subcellular_location"] = locations[:3]
    return summary


def _compact_string(record: Mapping[str, Any], text_limit: int) -> dict[str, Any]:
    out = _pick_scalars(record, _STRING_SCALARS, text_limit)
    for side in ("protein_a", "protein_b"):
        if isinstance(protein := record.get(side), Mapping):
            out[side] = _compact_string_protein(protein, text_limit)
    return out


def _compact_opentargets(record: Mapping[str, Any], text_limit: int) -> dict[str, Any]:
    out = _pick_scalars(record, ("id", "symbol", "name", "url"), text_limit)
    if isinstance(assocs := record.get("disease_associations"), list):
        compact_assocs: list[dict[str, Any]] = []
        for row in assocs[:5]:
            if not isinstance(row, Mapping):
                continue
            item: dict[str, Any] = {}
            if "score" in row:
                item["score"] = _compact_scalar(row["score"], 32)
            if isinstance(disease := row.get("disease"), Mapping):
                if disease.get("id") is not None:
                    item["disease_id"] = _compact_scalar(disease["id"], 64)
                if disease.get("name") is not None:
                    item["disease_name"] = _compact_scalar(disease["name"], 120)
            if item:
                compact_assocs.append(item)
        out["disease_associations"] = compact_assocs
    return out


def _compact_record(source: Any, record: Any, *, text_limit: int) -> Any:
    if not isinstance(record, Mapping):
        return _compact_generic_value(record, text_limit=text_limit)
    if source == "reactome":
        return _compact_reactome(record, text_limit)
    if source == "uniprot":
        return _compact_uniprot(record, text_limit)
    if source == "string":
        return _compact_string(record, text_limit)
    if source == "opentargets":
        return _compact_opentargets(record, text_limit)
    if source == "pubmed":
        out = _pick_scalars(record, _PUBMED_SCALARS, text_limit)
        if isinstance(record.get("abstract"), str):
            out["abstract"] = _truncate_text(record["abstract"], text_limit)
        return out
    if source == "hpa":
        return {
            _truncate_text(str(key), 64): _compact_generic_value(val, text_limit=text_limit)
            for key, val in list(record.items())[:12]
            if key != "interpretation"
        }
    return _compact_generic_value(record, text_limit=text_limit)


def _compact_entry(entry: Any, *, record_cap: int, text_limit: int) -> Any:
    if not isinstance(entry, Mapping):
        return _compact_generic_value(entry, text_limit=text_limit)
    out = _pick_scalars(entry, ("candidate_id", "source", "status", "error", "reason"), text_limit)
    if isinstance(records := entry.get("records"), list):
        source = entry.get("source")
        kept = [_compact_record(source, rec, text_limit=text_limit) for rec in records[:record_cap]]
        out["records"] = kept
        if len(records) > len(kept):
            out["records_omitted"] = len(records) - len(kept)
    return out


def _summarize_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    item: dict[str, Any] = {}
    for id_key in ("id", "goId", "stringId_B"):
        if rec.get(id_key) is not None:
            item["id"] = _compact_scalar(rec[id_key], 48)
            break
    for label_key in ("name", "title", "goName", "preferredName_B", "symbol"):
        if isinstance(rec.get(label_key), str) and rec[label_key]:
            item["label"] = _truncate_text(rec[label_key], 80)
            break
    if "label" not in item and "protein" in rec:
        protein_name = _extract_uniprot_protein_name(rec["protein"], 80)
        if isinstance(protein_name, str) and protein_name:
            item["label"] = protein_name
    return item


def _summarize_entry(entry: Any) -> Any:
    if not isinstance(entry, Mapping):
        return _compact_scalar(entry, 80)
    out = _pick_scalars(entry, ("candidate_id", "source", "status"), 80)
    if isinstance(records := entry.get("records"), list):
        out["record_count"] = len(records)
        top = [s for r in records[:2] if isinstance(r, Mapping) and (s := _summarize_record(r))]
        if top:
            out["top_records"] = top
    return out


def _bounded_meta(result: Mapping[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if isinstance(active := result.get("active_sources"), list):
        meta["active_sources"] = [_compact_scalar(src, 40) for src in active[:16]]
    if "mode" in result:
        meta["mode"] = _compact_scalar(result["mode"], 32)
    meta["inline_compacted"] = True
    meta["inline_compacted_note"] = _INLINE_COMPACTED_NOTE
    return meta


def _compact_database_result(
    result: Mapping[str, Any],
    *,
    wrap: Callable[[dict[str, Any]], Mapping[str, Any]],
    max_bytes: int,
    minimal_wrap: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
) -> str:
    base_meta = _bounded_meta(result)
    raw_results = result.get("results")
    entries = raw_results if isinstance(raw_results, list) else []

    for record_cap, text_limit in _COMPACTION_STAGES:
        candidate = {
            **base_meta,
            "results": [
                _compact_entry(entry, record_cap=record_cap, text_limit=text_limit)
                for entry in entries
            ],
        }
        encoded = _dump(wrap(candidate))
        if _fits(encoded, max_bytes):
            return encoded

    summarized = [_summarize_entry(entry) for entry in entries]
    encoded = _dump(wrap({**base_meta, "results": summarized}))
    if _fits(encoded, max_bytes):
        return encoded

    if summarized:
        lo, hi = 0, len(summarized) - 1
        best: str | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            trimmed = {
                **base_meta,
                "results": summarized[:mid],
                "results_omitted": len(summarized) - mid,
            }
            encoded = _dump(wrap(trimmed))
            if _fits(encoded, max_bytes):
                best = encoded
                lo = mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best

    minimal_body = {"inline_compacted": True, "results": [], "results_omitted": len(entries)}
    for wrapper in (wrap, minimal_wrap) if minimal_wrap is not None else (wrap,):
        encoded = _dump(wrapper(minimal_body))
        if _fits(encoded, max_bytes):
            return encoded
    raise ValueError("max_bytes is too small to encode the bounded database retrieval envelope")


def project_database_retrieve_stdout(
    artifact_payload: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    max_bytes: int = MAX_DATABASE_RETRIEVE_STDOUT_BYTES,
) -> str:
    """Return bounded JSON stdout for ``bio_database_retrieve``."""

    _validate_max_bytes(max_bytes)
    raw = _dump({"artifact": artifact_payload, "result": dict(result)})
    if _fits(raw, max_bytes):
        return raw
    return _compact_database_result(
        result,
        wrap=lambda compacted: {"artifact": artifact_payload, "result": compacted},
        max_bytes=max_bytes,
    )


def project_artifact_get_stdout(
    artifact_payload: Mapping[str, Any],
    content: Any,
    *,
    max_bytes: int = MAX_DATABASE_RETRIEVE_STDOUT_BYTES,
) -> str:
    """Return bounded JSON stdout for ``artifact_get`` on oversized DB artifacts."""

    _validate_max_bytes(max_bytes)
    raw = _dump({"artifact": artifact_payload, "content": content})
    if _fits(raw, max_bytes):
        return raw
    if not (
        isinstance(content, Mapping)
        and content.get("kind") == "database_retrieval"
        and isinstance(content.get("data"), Mapping)
    ):
        return raw
    envelope = {key: val for key, val in content.items() if key != "data"}
    slim_envelope = _pick_scalars(content, ("schema_version", "kind", "revision"), 64)
    return _compact_database_result(
        content["data"],
        wrap=lambda compacted: {
            "artifact": artifact_payload,
            "content": {**envelope, "data": compacted},
        },
        minimal_wrap=lambda compacted: {
            "artifact": artifact_payload,
            "content": {**slim_envelope, "data": compacted},
        },
        max_bytes=max_bytes,
    )

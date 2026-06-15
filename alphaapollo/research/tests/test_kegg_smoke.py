"""Live smoke coverage for the Phase 1 KEGG benchmark baseline."""
from __future__ import annotations

import os

import pytest

from alphaapollo.core.tools.kegg import (
    KEGG_PHASE1_CASES,
    KeggClient,
    KeggDrugTargetRecord,
    KeggError,
    KeggSymbolResolver,
    parse_gene_section,
    parse_kegg_record,
    parse_link_table,
    split_kegg_sections,
)

LIVE_FLAG = os.environ.get("KEGG_LIVE", "").strip().lower() in {"1", "true", "yes"}
LIVE_BASE_URL = os.environ.get("KEGG_BASE_URL", "").strip()


def _build_client() -> KeggClient:
    return KeggClient(base_url=LIVE_BASE_URL)


def _skip_on_live_failure(exc: Exception) -> None:
    pytest.skip(f"KEGG live access unavailable: {exc}")


def _fetch_or_skip(client: KeggClient, operation: str, *args: str) -> str:
    try:
        return getattr(client, operation)(*args)
    except KeggError as exc:
        _skip_on_live_failure(exc)


@pytest.mark.parametrize("case", KEGG_PHASE1_CASES, ids=lambda case: case.case_id)
@pytest.mark.skipif(
    not LIVE_FLAG or not LIVE_BASE_URL,
    reason="KEGG live smoke tests require KEGG_LIVE=1 and KEGG_BASE_URL to be set",
)
def test_phase1_kegg_baseline_cases_against_live_service(case):
    """Exercise the seeded Phase 1 benchmark matrix against live KEGG when enabled."""
    client = _build_client()

    if case.case_id == "T01":
        payload = _fetch_or_skip(client, case.operation, *case.args)
        record = parse_kegg_record(payload)
        assert "Cell cycle" in payload
        assert record.entry_id == "hsa04110"
        assert record.name == "Cell cycle"
        assert record.record_type == "pathway"
        return

    if case.case_id == "T02":
        payload = _fetch_or_skip(client, case.operation, *case.args)
        rows = parse_link_table(payload)
        assert rows
        assert len(rows) >= 1
        assert any("hsa" in right.lower() or "human" in right.lower() for _, right in rows)
        return

    if case.case_id == "T03":
        payload = _fetch_or_skip(client, case.operation, *case.args)
        record = parse_kegg_record(payload)
        assert record.entry_id == "hsa:7157"
        assert record.record_type == "gene"
        assert record.name.startswith("TP53")
        assert record.gene_symbol == "TP53"
        return

    if case.case_id == "T04":
        payload = _fetch_or_skip(client, case.operation, *case.args)
        pairs = parse_link_table(payload)
        assert pairs
        assert any(left == "hsa:7157" and right.startswith("path:") for left, right in pairs)
        return

    if case.case_id == "T05":
        payload = _fetch_or_skip(client, case.operation, *case.args)
        sections = split_kegg_sections(payload)
        genes = parse_gene_section(sections.get("GENE", ""))
        assert genes
        assert genes[0]["gene_id"] == "7157"
        assert genes[0]["symbol"] == "TP53"
        return

    if case.case_id == "T06":
        resolution = KeggSymbolResolver(client=client, organism="hsa").resolve_gene_symbol("EGFR")
        assert resolution.candidates
        assert resolution.selected is not None
        assert resolution.selected.rank == 1
        assert resolution.selected.symbol.upper().startswith("EGFR")
        assert any(candidate.symbol.upper().startswith("EGFR") for candidate in resolution.candidates)
        return

    if case.case_id == "T07":
        payload = _fetch_or_skip(client, case.operation, *case.args)
        record = parse_kegg_record(payload)
        assert record.entry_id == "hsa:7157"
        assert record.record_type == "gene"
        assert isinstance(record.ko_id, str)
        assert isinstance(record.orthology_ids, tuple)
        assert record.ko_id == "" or record.ko_id.startswith("K")
        return

    if case.case_id == "T08":
        payload = _fetch_or_skip(client, case.operation, *case.args)
        record = parse_kegg_record(payload)
        sections = split_kegg_sections(payload)
        assert isinstance(record, KeggDrugTargetRecord)
        assert record.entry_id == "D01915" or record.entry_id.startswith("D") or record.entry_id == "hsa:1956"
        assert "DRUG_TARGET" in sections or record.drug_id.startswith("D")
        assert record.target_id
        assert record.target_name
        assert record.interaction_type or record.evidence
        return

    pytest.fail(f"Unhandled benchmark case: {case.case_id}")

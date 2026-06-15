"""Phase 1 KEGG benchmark case definitions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["KeggBenchmarkCase", "KEGG_PHASE1_CASES"]


@dataclass(frozen=True, slots=True)
class KeggBenchmarkCase:
    """Structured metadata for a Phase 1 KEGG benchmark case.

    The catalog keeps each case small and deterministic so it can be used for
    parametrized live smoke tests, offline fixtures, and future benchmark
    expansion without baking network behavior into the definition itself.
    """

    case_id: str
    title: str
    operation: str
    args: tuple[str, ...]
    option: str | None = None
    validator: str = "contains"
    expected_terms: tuple[str, ...] = ()
    expected_count: int | None = None
    notes: str = ""
    metadata: dict[str, Any] | None = None

    def request_parts(self) -> tuple[str, ...]:
        """Return the normalized KEGG request argument tuple."""
        return self.args


KEGG_PHASE1_CASES: tuple[KeggBenchmarkCase, ...] = (
    KeggBenchmarkCase(
        case_id="T01",
        title="Pathway name by ID",
        operation="get",
        args=("hsa04110",),
        expected_terms=("Cell cycle", "ENTRY       hsa04110", "Pathway"),
        notes="Resolve the canonical pathway name for hsa04110.",
    ),
    KeggBenchmarkCase(
        case_id="T02",
        title="Count human pathways",
        operation="list",
        args=("pathway", "hsa"),
        validator="count_and_contains",
        expected_terms=("path:", "hsa"),
        expected_count=1,
        notes="Confirm the human pathway list is populated and structured as a table.",
    ),
    KeggBenchmarkCase(
        case_id="T03",
        title="Gene entry retrieval",
        operation="get",
        args=("hsa:7157",),
        expected_terms=("TP53", "7157", "GENE"),
        notes="Retrieve the TP53 gene entry and its identifier fields.",
    ),
    KeggBenchmarkCase(
        case_id="T04",
        title="Pathway-to-gene linking",
        operation="link",
        args=("pathway", "hsa:7157"),
        validator="contains_pair",
        expected_terms=("hsa:7157", "path:hsa04110"),
        notes="Verify that a human gene links back to at least one pathway entry.",
    ),
    KeggBenchmarkCase(
        case_id="T05",
        title="Pathway GENE-section parsing",
        operation="get",
        args=("hsa04110",),
        validator="parse_gene_section",
        expected_terms=("GENE", "7157", "TP53"),
        notes="Exercise the pathway GENE section parsing path for later smoke extraction.",
    ),
    KeggBenchmarkCase(
        case_id="T06",
        title="Symbol disambiguation",
        operation="find",
        args=("genes", "EGFR", "hsa"),
        validator="resolve_symbol",
        expected_terms=("EGFR", "EGFRL3"),
        expected_count=2,
        notes="Ensure a common symbol returns ranked candidates rather than a silent first hit.",
    ),
    KeggBenchmarkCase(
        case_id="T07",
        title="KO assignment handling",
        operation="get",
        args=("hsa:7157",),
        validator="parse_ko_assignments",
        expected_terms=("K", "ORTHOLOGY", "PATHWAY"),
        notes="Exercise KO assignment handling and missing-KO resilience in the baseline matrix.",
    ),
    KeggBenchmarkCase(
        case_id="T08",
        title="Approved-drug targeting",
        operation="get",
        args=("hsa:1956",),
        validator="drug_target",
        expected_terms=("EGFR", "DRUG_TARGET", "drug", "target"),
        notes="Capture approved-drug targeting output for downstream parsing and smoke checks.",
    ),
)

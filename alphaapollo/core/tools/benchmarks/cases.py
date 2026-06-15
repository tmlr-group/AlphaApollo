"""Canonical AlphaApollo benchmark case catalog."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from alphaapollo.core.tools.kegg.benchmarks import KEGG_PHASE1_CASES

__all__ = [
    "ALPHAAPOLLO_BENCHMARK_CASES",
    "BenchmarkCase",
    "benchmark_case_ids",
    "get_benchmark_case",
]

BENCHMARK_FIXTURE_ROOT = "alphaapollo/research/tests/fixtures/benchmarks"
BENCHMARK_REQUIREMENTS = ("BENCH-01", "BENCH-02")


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Stable metadata contract for one executable AlphaApollo benchmark case."""

    case_id: str
    title: str
    level: str
    domain: str
    operation: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    fixtures: tuple[str, ...] = ()
    expected: Mapping[str, Any] = field(default_factory=dict)
    grading: str = "pass_fail"
    support_level: str = "supported"
    requirements: tuple[str, ...] = ()
    provenance: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe primitive representation of the case definition."""

        return {
            "case_id": self.case_id,
            "title": self.title,
            "level": self.level,
            "domain": self.domain,
            "operation": self.operation,
            "inputs": _json_safe_mapping(self.inputs),
            "fixtures": list(self.fixtures),
            "expected": _json_safe_mapping(self.expected),
            "grading": self.grading,
            "support_level": self.support_level,
            "requirements": list(self.requirements),
            "provenance": list(self.provenance),
            "notes": self.notes,
        }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return _json_safe_mapping(value)
    if isinstance(value, tuple | list):
        return [_json_safe(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted(_json_safe(item) for item in value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    return str(value)


def _json_safe_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _json_safe(value) for key, value in mapping.items()}


def _fixture(name: str) -> str:
    return f"{BENCHMARK_FIXTURE_ROOT}/{name}"


_KEGG_PHASE1_BY_ID = {case.case_id: case for case in KEGG_PHASE1_CASES}


def _kegg_case(case_id: str, operation: str, fixture_name: str, expected: Mapping[str, Any]) -> BenchmarkCase:
    source = _KEGG_PHASE1_BY_ID[case_id]
    return BenchmarkCase(
        case_id=case_id,
        title=source.title,
        level="easy" if case_id in {"T01", "T02", "T03", "T04"} else "medium",
        domain="kegg",
        operation=operation,
        inputs={
            "kegg_operation": source.operation,
            "kegg_args": list(source.args),
            "validator": source.validator,
            "option": source.option,
        },
        fixtures=(_fixture(fixture_name),),
        expected=expected,
        grading="pass_fail",
        support_level="supported",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=(f"kegg_phase1:{source.operation}", "phase1:KEGG_PHASE1_CASES"),
        notes=source.notes,
    )


ALPHAAPOLLO_BENCHMARK_CASES: tuple[BenchmarkCase, ...] = (
    _kegg_case(
        "T01",
        "kegg_parse_pathway_fixture",
        "kegg_pathway_hsa04110.txt",
        {"entry_id": "hsa04110", "name_contains": "Cell cycle"},
    ),
    _kegg_case(
        "T02",
        "kegg_parse_pathway_list_fixture",
        "kegg_pathway_list_hsa.tsv",
        {"min_rows": 1, "contains": ["path:", "hsa"]},
    ),
    _kegg_case(
        "T03",
        "kegg_parse_gene_fixture",
        "kegg_gene_tp53.txt",
        {"entry_id": "hsa:7157", "symbol": "TP53"},
    ),
    _kegg_case(
        "T04",
        "kegg_parse_gene_pathway_links_fixture",
        "kegg_gene_pathway_links.tsv",
        {"pair": ["hsa:7157", "path:hsa04110"]},
    ),
    _kegg_case(
        "T05",
        "kegg_parse_gene_section_fixture",
        "kegg_pathway_hsa04110.txt",
        {"gene_id": "7157", "symbol": "TP53"},
    ),
    _kegg_case(
        "T06",
        "kegg_resolve_symbol_fixture",
        "kegg_find_egfr.tsv",
        {"query": "EGFR", "selected_symbol": "EGFR", "min_candidates": 2},
    ),
    _kegg_case(
        "T07",
        "kegg_parse_ko_assignments_fixture",
        "kegg_gene_ko_assignments.txt",
        {"ko_prefix": "K", "missing_ko_allowed": True},
    ),
    _kegg_case(
        "T08",
        "kegg_drug_target_fixture",
        "kegg_drug_target_egfr.txt",
        {"target": "EGFR", "boundary_warning": "activity_not_efficacy"},
    ),
    BenchmarkCase(
        case_id="T09",
        title="Omics enrichment fixture",
        level="medium",
        domain="omics",
        operation="omics_enrichment_fixture",
        inputs={"workflow": "differential_expression_to_gene_set_enrichment"},
        fixtures=(_fixture("omics_enrichment_fixture.json"),),
        expected={"top_term": "cell_cycle", "min_overlap": 1},
        grading="graded",
        support_level="supported",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase3:omics", "fixture:omics_enrichment_fixture.json"),
        notes="Fixture-backed DEG and enrichment quality signal.",
    ),
    BenchmarkCase(
        case_id="T10",
        title="BRITE transcription-factor support boundary",
        level="medium_hard",
        domain="kegg_brite",
        operation="brite_tf_support_boundary",
        inputs={"boundary": "brite_tf_hierarchy_fixture"},
        fixtures=(_fixture("brite_tf_fixture.txt"),),
        expected={"quality_signal": "tf_hierarchy_fixture_reduced"},
        grading="smoke",
        support_level="support_boundary",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase6:benchmark_boundary",),
        notes="Fixture-reduced quality signal only; not broad biological truth for TF hierarchy coverage.",
    ),
    BenchmarkCase(
        case_id="T11",
        title="Pathway gene intersection fixture",
        level="medium",
        domain="kegg",
        operation="pathway_gene_intersection_fixture",
        inputs={"pathway_count": 3},
        fixtures=(_fixture("pathway_gene_intersection_fixture.json"),),
        expected={"shared_gene": "TP53"},
        grading="pass_fail",
        support_level="supported",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase1:kegg_parser", "phase2:kgml_graph"),
        notes="Fixture-backed pathway gene-set intersection smoke case.",
    ),
    BenchmarkCase(
        case_id="T12",
        title="Cross-species KO fixture",
        level="medium_hard",
        domain="cross_species",
        operation="cross_species_ko_fixture",
        inputs={"organisms": ["hsa", "mmu"]},
        fixtures=(_fixture("cross_species_ko_fixture.json"),),
        expected={"quality_signal": "ko_overlap_fixture_reduced"},
        grading="graded",
        support_level="fixture_proxy",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase6:benchmark_boundary",),
        notes="Fixture-reduced KO overlap quality signal only; not broad biological truth for orthology.",
    ),
    BenchmarkCase(
        case_id="T13",
        title="KGML relation extraction fixture",
        level="medium",
        domain="kgml",
        operation="kgml_relation_extraction_fixture",
        inputs={"relation_subtypes": ["activation", "inhibition"]},
        fixtures=(_fixture("kgml_relation_extraction.kgml"),),
        expected={"subtypes": ["activation:activate", "inhibition:inhibit"]},
        grading="pass_fail",
        support_level="supported",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase2:kgml_parser",),
        notes="Fixture-backed KGML relation extraction case.",
    ),
    BenchmarkCase(
        case_id="T14",
        title="KGML group centrality fixture",
        level="hard",
        domain="kgml",
        operation="kgml_group_centrality_fixture",
        inputs={"expand_groups": True},
        fixtures=(_fixture("kgml_group_centrality.kgml"),),
        expected={"top_hub": "CDK2", "group_membership_edges": True},
        grading="graded",
        support_level="supported",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase2:kgml_graph", "phase2:kgml_centrality"),
        notes="Fixture-backed KGML group expansion and centrality quality signal.",
    ),
    BenchmarkCase(
        case_id="T15",
        title="Module completeness support boundary",
        level="hard",
        domain="kegg_module",
        operation="module_completeness_support_boundary",
        inputs={"boundary": "module_definition_fixture"},
        fixtures=(_fixture("module_and_or_fixture.txt"),),
        expected={"quality_signal": "module_completeness_fixture_reduced"},
        grading="smoke",
        support_level="support_boundary",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase6:benchmark_boundary",),
        notes="Fixture-reduced module completeness quality signal only; not broad biological truth for KEGG MODULE grammar.",
    ),
    BenchmarkCase(
        case_id="T16",
        title="KGML merge hub fixture",
        level="hard",
        domain="kgml",
        operation="kgml_merge_hub_fixture",
        inputs={"merge_fixture_count": 3},
        fixtures=(_fixture("kgml_merge_a.kgml"), _fixture("kgml_merge_b.kgml"), _fixture("kgml_merge_c.kgml")),
        expected={"deduplicate_edges": True, "preserve_pathway_provenance": True},
        grading="graded",
        support_level="supported",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase2:kgml_graph", "phase2:kgml_centrality"),
        notes="Fixture-backed graph merge and hub-ranking quality signal.",
    ),
    BenchmarkCase(
        case_id="T17",
        title="Cross-species biology proxy fixture",
        level="expert",
        domain="bio",
        operation="cross_species_bio_proxy_fixture",
        inputs={"evidence": ["ko_distribution", "protein", "target_disease"]},
        fixtures=(_fixture("cross_species_bio_proxy.json"),),
        expected={"quality_signal": "cross_species_fixture_reduced"},
        grading="graded",
        support_level="fixture_proxy",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase5:bio_evidence", "phase6:benchmark_boundary"),
        notes="Fixture-reduced cross-species evidence quality signal only; not broad biological truth.",
    ),
    BenchmarkCase(
        case_id="T18",
        title="TF hub proxy fixture",
        level="expert",
        domain="kgml_bio",
        operation="tf_hub_proxy_fixture",
        inputs={"evidence": ["kgml_hub", "tf_fixture"]},
        fixtures=(_fixture("tf_hub_proxy_fixture.json"),),
        expected={"quality_signal": "tf_hub_fixture_reduced"},
        grading="graded",
        support_level="fixture_proxy",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase2:kgml_centrality", "phase6:benchmark_boundary"),
        notes="Fixture-reduced TF hub quality signal only; not broad biological truth for TF regulation.",
    ),
    BenchmarkCase(
        case_id="T19",
        title="Drug selectivity proxy fixture",
        level="expert",
        domain="drug",
        operation="drug_selectivity_proxy_fixture",
        inputs={"evidence": ["chembl", "open_targets", "ko_organism"]},
        fixtures=(_fixture("drug_selectivity_proxy_fixture.json"),),
        expected={"warnings": ["activity_not_efficacy"], "target": "EGFR"},
        grading="graded",
        support_level="supported",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase5:drug_evidence", "phase5:target_disease_evidence"),
        notes="Fixture-backed drug selectivity quality signal with explicit activity-not-efficacy boundary.",
    ),
    BenchmarkCase(
        case_id="T20",
        title="Module druggability proxy fixture",
        level="expert",
        domain="module_drug",
        operation="module_druggability_proxy_fixture",
        inputs={"evidence": ["module_completeness", "ko_removal", "drug_evidence"]},
        fixtures=(_fixture("module_druggability_proxy_fixture.json"),),
        expected={"quality_signal": "module_druggability_fixture_reduced"},
        grading="graded",
        support_level="fixture_proxy",
        requirements=BENCHMARK_REQUIREMENTS,
        provenance=("phase5:drug_evidence", "phase6:benchmark_boundary"),
        notes="Fixture-reduced module druggability quality signal only; not broad biological truth.",
    ),
)

_CASES_BY_ID = {case.case_id: case for case in ALPHAAPOLLO_BENCHMARK_CASES}


def get_benchmark_case(case_id: str) -> BenchmarkCase:
    """Return one benchmark case by ID."""

    try:
        return _CASES_BY_ID[case_id]
    except KeyError as exc:
        raise KeyError(f"Unknown benchmark case: {case_id}") from exc


def benchmark_case_ids() -> tuple[str, ...]:
    """Return benchmark case IDs in canonical execution order."""

    return tuple(case.case_id for case in ALPHAAPOLLO_BENCHMARK_CASES)

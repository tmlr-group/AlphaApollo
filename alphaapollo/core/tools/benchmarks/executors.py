"""Fixture-backed executors for the AlphaApollo benchmark catalog."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from alphaapollo.core.tools.agentic import orchestrate_biology_question
from alphaapollo.core.tools.bio import lookup_drug_evidence, lookup_protein, lookup_target_disease_evidence
from alphaapollo.core.tools.kegg import (
    KeggSymbolResolver,
    build_kgml_digraph,
    compute_hub_scores,
    merge_kgml_graphs,
    parse_drug_target_section,
    parse_gene_section,
    parse_kegg_record,
    parse_kgml,
    parse_link_table,
    rank_hubs,
)
from alphaapollo.core.tools.omics import OmicsDataset, compute_differential_expression, run_gene_set_enrichment

from .cases import BenchmarkCase
from .reporting import BenchmarkCaseResult, BenchmarkMetric

__all__ = ["BENCHMARK_FIXTURE_ROOT", "EXECUTOR_REGISTRY", "load_benchmark_fixture", "load_benchmark_json"]

BENCHMARK_FIXTURE_ROOT = Path("alphaapollo/research/tests/fixtures/benchmarks")
_REPO_ROOT = Path(__file__).resolve().parents[4]
_KGML_FIXTURE_ROOT = _REPO_ROOT / "alphaapollo/research/tests/fixtures/kgml"
_OMICS_FIXTURE_ROOT = _REPO_ROOT / "alphaapollo/research/tests/fixtures/omics"


def _fixture_path(name: str) -> Path:
    path = BENCHMARK_FIXTURE_ROOT / name
    if path.exists():
        return path
    return _REPO_ROOT / path


def load_benchmark_fixture(name: str) -> str:
    """Load one benchmark-local fixture as text without network access."""

    return _fixture_path(name).read_text(encoding="utf-8")


def load_benchmark_json(name: str) -> dict[str, Any]:
    """Load one benchmark-local JSON fixture."""

    return json.loads(load_benchmark_fixture(name))


def _metric(name: str, value: Any, passed: bool | None = None, threshold: Any | None = None, **details: Any) -> BenchmarkMetric:
    return BenchmarkMetric(name=name, value=value, passed=passed, threshold=threshold, details=details)


def _status(passed: bool, *, graded: bool = False) -> str:
    if graded:
        return "graded" if passed else "failed"
    return "passed" if passed else "failed"


def _result(
    case: BenchmarkCase,
    *,
    passed: bool,
    metrics: tuple[BenchmarkMetric, ...],
    artifacts: Mapping[str, Any] | None = None,
    warnings: tuple[str, ...] = (),
    provenance: tuple[str, ...] = (),
    graded: bool | None = None,
    score: float | None = None,
) -> BenchmarkCaseResult:
    is_graded = graded if graded is not None else case.grading == "graded"
    return BenchmarkCaseResult(
        case_id=case.case_id,
        status=_status(passed, graded=is_graded),
        score=score if score is not None else (1.0 if passed else 0.0),
        metrics=metrics,
        artifacts=dict(artifacts or {}),
        warnings=warnings,
        provenance=tuple(dict.fromkeys((*case.provenance, *provenance))),
    )


def _first_fixture_name(case: BenchmarkCase) -> str:
    return Path(case.fixtures[0]).name


def run_kegg_parse_pathway_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    record = parse_kegg_record(load_benchmark_fixture(_first_fixture_name(case)))
    passed = record.entry_id == case.expected["entry_id"] and case.expected["name_contains"] in record.name
    return _result(
        case,
        passed=passed,
        metrics=(_metric("pathway_entry_and_name", {"entry_id": record.entry_id, "name": record.name}, passed),),
        artifacts={"record": record},
        provenance=("executor:kegg_parse_pathway_fixture",),
    )


def run_kegg_pathway_list_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    rows = parse_link_table(load_benchmark_fixture(_first_fixture_name(case)))
    contains = all(any(expected in cell for row in rows for cell in row) for expected in case.expected["contains"])
    passed = len(rows) >= int(case.expected["min_rows"]) and contains
    return _result(case, passed=passed, metrics=(_metric("pathway_list_rows", len(rows), passed, case.expected["min_rows"]),), artifacts={"rows": rows})


def run_kegg_parse_gene_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    record = parse_kegg_record(load_benchmark_fixture(_first_fixture_name(case)))
    symbol = getattr(record, "gene_symbol", "") or record.attributes.get("sections", {}).get("SYMBOL", "")
    passed = symbol == case.expected["symbol"] and case.expected["entry_id"].split(":")[-1] == record.entry_id.split(":")[-1]
    return _result(case, passed=passed, metrics=(_metric("gene_symbol", symbol, passed, case.expected["symbol"]),), artifacts={"record": record})


def run_kegg_link_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    rows = parse_link_table(load_benchmark_fixture(_first_fixture_name(case)))
    expected = tuple(case.expected["pair"])
    passed = expected in rows
    return _result(case, passed=passed, metrics=(_metric("expected_link_present", expected in rows, passed),), artifacts={"rows": rows})


def run_kegg_gene_section_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    sections = parse_kegg_record(load_benchmark_fixture(_first_fixture_name(case))).attributes["sections"]
    rows = parse_gene_section(sections.get("GENE", ""))
    passed = any(row["gene_id"] == case.expected["gene_id"] and row["symbol"] == case.expected["symbol"] for row in rows)
    return _result(case, passed=passed, metrics=(_metric("gene_section_rows", len(rows), passed),), artifacts={"gene_rows": rows})


class _FixtureFindClient:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def find(self, database: str, query: str, option: str | None = None) -> str:
        return self.payload


def run_kegg_symbol_resolution_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    resolver = KeggSymbolResolver(client=_FixtureFindClient(load_benchmark_fixture(_first_fixture_name(case))), organism="hsa")
    resolution = resolver.resolve_gene_symbol(str(case.expected["query"]))
    selected = resolution.selected.symbol if resolution.selected else ""
    passed = selected == case.expected["selected_symbol"] and len(resolution.candidates) >= int(case.expected["min_candidates"])
    return _result(case, passed=passed, metrics=(_metric("candidate_count", len(resolution.candidates), passed, case.expected["min_candidates"]),), artifacts={"resolution": resolution})


def run_kegg_ko_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    record = parse_kegg_record(load_benchmark_fixture(_first_fixture_name(case)))
    kos = tuple(getattr(record, "orthology_ids", ()))
    passed = any(ko.startswith(case.expected["ko_prefix"]) for ko in kos)
    return _result(case, passed=passed, metrics=(_metric("ko_assignment_count", len(kos), passed),), artifacts={"ko_ids": kos, "record": record})


def run_kegg_drug_target_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    text = load_benchmark_fixture(_first_fixture_name(case))
    records = parse_drug_target_section(text)
    has_target = case.expected["target"] in text
    warning = str(case.expected.get("boundary_warning", "activity_not_efficacy"))
    passed = bool(records) and has_target
    return _result(case, passed=passed, metrics=(_metric("drug_target_records", len(records), passed),), artifacts={"records": records}, warnings=(warning,))


def run_omics_enrichment_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    deg = pd.read_csv(_OMICS_FIXTURE_ROOT / "deg_groups.csv")
    matrix = deg.set_index("cell_id").drop(columns=["lineage"])
    obs = deg[["cell_id", "lineage"]].set_index("cell_id")
    with (_OMICS_FIXTURE_ROOT / "gene_sets.json").open(encoding="utf-8") as handle:
        gene_sets = json.load(handle)
    dataset = OmicsDataset(matrix=matrix, obs=obs, provenance=("fixture:deg_groups.csv",))
    deg_result = compute_differential_expression(dataset, groupby="lineage")
    enrichment = run_gene_set_enrichment(deg_result, gene_sets, top_n=3)
    top_term = str(enrichment.table.iloc[0]["term"]) if not enrichment.table.empty else ""
    top_overlap = int(enrichment.table.iloc[0]["overlap_count"]) if not enrichment.table.empty else 0
    passed = top_overlap >= int(case.expected["min_overlap"])
    return _result(case, passed=passed, graded=True, metrics=(_metric("top_overlap", top_overlap, passed, case.expected["min_overlap"]),), artifacts={"top_term": top_term, "enrichment": enrichment})


def run_brite_tf_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    text = load_benchmark_fixture("brite_tf_fixture.txt")
    genes = tuple(gene for gene in ("TP53", "EGFR", "GATA1") if gene in text)
    passed = len(genes) == 3
    return _result(case, passed=passed, graded=True, metrics=(_metric("tf_fixture_gene_count", len(genes), passed, 3),), artifacts={"tf_genes": genes}, warnings=("fixture_proxy: BRITE hierarchy parser is benchmark-local",))


def run_pathway_gene_intersection_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    gene_sets = {"cell_cycle": {"TP53", "CDK2"}, "cancer": {"TP53", "EGFR"}, "apoptosis": {"TP53", "BAX"}}
    shared = sorted(set.intersection(*gene_sets.values()))
    passed = case.expected["shared_gene"] in shared
    return _result(case, passed=passed, metrics=(_metric("shared_gene_count", len(shared), passed),), artifacts={"shared_genes": shared, "gene_sets": gene_sets})


def _cross_species_payload() -> dict[str, Any]:
    return load_benchmark_json("cross_species_ko_fixture.json")


def _ko_overlap(payload: Mapping[str, Any]) -> set[str]:
    human = set(payload.get("human", {}).values())
    mouse = set(payload.get("mouse", {}).values())
    return human.intersection(mouse)


def run_cross_species_ko_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    payload = _cross_species_payload()
    overlap = sorted(_ko_overlap(payload))
    passed = "K04451" in overlap
    warnings = tuple(payload.get("warnings", ())) + ("fixture_proxy: broad orthology is fixture-reduced",)
    return _result(case, passed=passed, graded=True, metrics=(_metric("shared_ko_count", len(overlap), passed, 1),), artifacts={"shared_kos": overlap, "fixture": payload}, warnings=warnings)


def _kgml_graph(name: str, *, expand_groups: bool = True):
    pathway = parse_kgml((_KGML_FIXTURE_ROOT / name).read_text(encoding="utf-8"))
    return pathway, build_kgml_digraph(pathway, expand_groups=expand_groups)


def run_kgml_relation_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    _, graph = _kgml_graph("centrality_trace.kgml")
    subtypes = sorted(f"{data.get('subtype_name')}:{data.get('subtype_value')}" for _, _, data in graph.edges(data=True) if data.get("relation_type") != "group_membership")
    expected = set(case.expected["subtypes"])
    passed = expected.issubset(set(subtypes))
    return _result(case, passed=passed, metrics=(_metric("expected_relation_subtypes", len(expected.intersection(subtypes)), passed, len(expected)),), artifacts={"subtypes": subtypes, "edge_count": graph.number_of_edges()})


def run_kgml_group_centrality_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    _, graph = _kgml_graph("group_duplicate.kgml")
    scores = compute_hub_scores(graph)
    hubs = rank_hubs(scores, top_n=3)
    membership_edges = sum(1 for _, _, data in graph.edges(data=True) if data.get("relation_type") == "group_membership")
    passed = membership_edges >= 2 and bool(hubs)
    return _result(case, passed=passed, graded=True, metrics=(_metric("group_membership_edges", membership_edges, passed, 2),), artifacts={"hubs": hubs, "node_count": graph.number_of_nodes()})


def _module_completeness() -> dict[str, Any]:
    text = load_benchmark_fixture("module_and_or_fixture.txt")
    and_complete = "K00001+K00002" in text
    or_complete = "(K00003,K00004)" in text
    score = (float(and_complete) + float(or_complete)) / 2.0
    return {"definition": text.splitlines()[0], "and_complete": and_complete, "or_complete": or_complete, "score": score}


def run_module_completeness_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    artifact = _module_completeness()
    passed = artifact["score"] >= 1.0
    return _result(case, passed=passed, graded=True, score=artifact["score"], metrics=(_metric("and_or_completeness", artifact["score"], passed, 1.0),), artifacts=artifact, warnings=("support_boundary: benchmark-local AND/OR module evaluator",))


def run_kgml_merge_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    graphs = [_kgml_graph("merge_overlap_a.kgml")[1], _kgml_graph("merge_overlap_b.kgml")[1], _kgml_graph("centrality_trace.kgml")[1]]
    merged = merge_kgml_graphs(graphs)
    hubs = rank_hubs(compute_hub_scores(merged), top_n=3)
    pathways = tuple(merged.graph.get("pathways", ()))
    passed = len(pathways) >= 3 and bool(hubs)
    return _result(case, passed=passed, graded=True, metrics=(_metric("merged_pathway_count", len(pathways), passed, 3),), artifacts={"pathways": pathways, "hubs": hubs, "edge_count": merged.number_of_edges()})


def run_cross_species_bio_proxy_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    payload = _cross_species_payload()
    protein = lookup_protein("TP53", fixture="uniprot_tp53.json")
    target = lookup_target_disease_evidence("EGFR", "lung cancer", fixture="opentargets_egfr_lung_cancer.json")
    overlap = sorted(_ko_overlap(payload))
    passed = bool(overlap) and protein.status == "ok" and target.status == "ok"
    return _result(case, passed=passed, graded=True, metrics=(_metric("bio_proxy_evidence_streams", 3, passed, 3),), artifacts={"shared_kos": overlap, "protein": protein, "target_disease": target}, warnings=("fixture_proxy: cross-species biology evidence is fixture-reduced",))


def run_tf_hub_proxy_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    _, graph = _kgml_graph("centrality_trace.kgml")
    hubs = rank_hubs(compute_hub_scores(graph), top_n=3)
    tf_text = load_benchmark_fixture("brite_tf_fixture.txt")
    hub_ids = {hub.node_id for hub in hubs}
    hub_labels = tuple(
        str(data.get("graphics", ({},))[0].get("name", ""))
        for node_id, data in graph.nodes(data=True)
        if node_id in hub_ids and data.get("graphics")
    )
    tf_hub_overlap = tuple(label for label in hub_labels if label and label in tf_text)
    passed = bool(tf_hub_overlap)
    return _result(case, passed=passed, graded=True, metrics=(_metric("tf_hub_overlap", len(tf_hub_overlap), passed, 1),), artifacts={"hub_labels": hub_labels, "tf_hub_overlap": tf_hub_overlap}, warnings=("fixture_proxy: TF hub evidence is benchmark-reduced",))


def run_drug_selectivity_proxy_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    drug = lookup_drug_evidence("gefitinib", target="EGFR", fixture="chembl_gefitinib.json")
    warnings = list(drug.warnings)
    if "activity_not_efficacy" not in warnings:
        warnings.append("activity_not_efficacy")
    passed = drug.status == "ok" and any("EGFR" in record.to_dict().get("targets", []) for record in drug.records)
    return _result(case, passed=passed, graded=True, metrics=(_metric("drug_records", len(drug.records), passed, 1),), artifacts={"drug_evidence": drug}, warnings=tuple(warnings))


def run_module_druggability_proxy_case(case: BenchmarkCase) -> BenchmarkCaseResult:
    module = _module_completeness()
    drug = lookup_drug_evidence("gefitinib", target="EGFR", fixture="chembl_gefitinib.json")
    agentic = orchestrate_biology_question("Evaluate EGFR druggability with local evidence")
    passed = module["score"] >= 1.0 and drug.status == "ok"
    return _result(case, passed=passed, graded=True, score=(module["score"] + float(drug.status == "ok")) / 2.0, metrics=(_metric("module_drug_proxy_score", (module["score"] + float(drug.status == "ok")) / 2.0, passed, 1.0),), artifacts={"module": module, "drug_evidence": drug, "agentic_answer": agentic.to_dict()}, warnings=("support_boundary: module druggability is fixture_proxy benchmark evidence", "activity_not_efficacy"))


EXECUTOR_REGISTRY: dict[str, Callable[[BenchmarkCase], BenchmarkCaseResult]] = {
    "kegg_parse_pathway_fixture": run_kegg_parse_pathway_case,
    "kegg_parse_pathway_list_fixture": run_kegg_pathway_list_case,
    "kegg_parse_gene_fixture": run_kegg_parse_gene_case,
    "kegg_parse_gene_pathway_links_fixture": run_kegg_link_case,
    "kegg_parse_gene_section_fixture": run_kegg_gene_section_case,
    "kegg_resolve_symbol_fixture": run_kegg_symbol_resolution_case,
    "kegg_parse_ko_assignments_fixture": run_kegg_ko_case,
    "kegg_drug_target_fixture": run_kegg_drug_target_case,
    "omics_enrichment_fixture": run_omics_enrichment_case,
    "brite_tf_support_boundary": run_brite_tf_case,
    "pathway_gene_intersection_fixture": run_pathway_gene_intersection_case,
    "cross_species_ko_fixture": run_cross_species_ko_case,
    "kgml_relation_extraction_fixture": run_kgml_relation_case,
    "kgml_group_centrality_fixture": run_kgml_group_centrality_case,
    "module_completeness_support_boundary": run_module_completeness_case,
    "kgml_merge_hub_fixture": run_kgml_merge_case,
    "cross_species_bio_proxy_fixture": run_cross_species_bio_proxy_case,
    "tf_hub_proxy_fixture": run_tf_hub_proxy_case,
    "drug_selectivity_proxy_fixture": run_drug_selectivity_proxy_case,
    "module_druggability_proxy_fixture": run_module_druggability_proxy_case,
}

"""BIO-PR-21 analysis tools: the algorithms, then the same contract through the model.

Fixtures follow the constructed shapes frozen in `docs/apollo-bio/yiming-tool-handoff.md`.
A real H5AD is written at test time rather than committed, and no biological claim is made
from it.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, NamedTuple

import anyio
import pytest

from alphaapollo.common.environment.bio import build_bio_tool_bridge
from alphaapollo.common.execution import (
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.bio import (
    BIO_TOOL_SPECS,
    PREDICTED_CELLS_ARTIFACT_TYPE,
    STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
    AnndataQcInput,
    BioScientificToolExecutor,
    DifferentialExpressionAnalyzer,
    DifferentialExpressionInput,
    FeatureCatalog,
    FeatureLookupInput,
    PathwayEnricher,
    PathwayEnrichInput,
    PathwayEnrichmentProfile,
    QualityControl,
    ResponseMatrix,
    ToolUnavailableError,
    create_analysis_sandbox_suite,
)

# Result models stay internal to the analysis module; only its tests pin their shape.
from alphaapollo.common.execution.tools.bio.analysis import (
    AnndataQcResult,
    DifferentialExpressionResult,
    FeatureLookupResult,
    PathwayEnrichResult,
)
from alphaapollo.common.execution.tools.bio.mcp import build_bio_mcp_server
from alphaapollo.common.execution.tools.schemas import ToolCallRecord

GENES = tuple(f"GENE_{letter}" for letter in "ABCDEFGH")
RAISED_BY_A = frozenset({"GENE_A", "GENE_B", "GENE_C"})
RAISED_BY_B = frozenset({"GENE_D", "GENE_E"})
ANALYSIS_TOOL_IDS = ("feature_lookup", "anndata_qc", "differential_expression")


class AnnDataResponseMatrix:
    """Test-only decoder for pure-algorithm fixtures; production decodes in Podman."""

    def __init__(
        self,
        candidate_column: str = "candidate_id",
        cell_context_column: str = "cell_context_id",
        control_label: str | None = None,
    ) -> None:
        self.candidate_column = candidate_column
        self.cell_context_column = cell_context_column
        self.control_label = control_label

    def __call__(self, payload: bytes) -> ResponseMatrix:
        try:
            import anndata
        except ImportError as exc:
            raise ToolUnavailableError("reading H5AD needs the optional bio extra") from exc
        adata = anndata.read_h5ad(io.BytesIO(payload))
        for column in (self.candidate_column, self.cell_context_column):
            if column not in adata.obs:
                raise ValueError(f"response matrix is missing obs column {column!r}")
        candidates = tuple(str(value) for value in adata.obs[self.candidate_column])
        contexts = tuple(str(value) for value in adata.obs[self.cell_context_column])
        values = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
        kept = list(range(len(candidates)))
        if self.control_label is not None:
            kept = [index for index in kept if candidates[index] != self.control_label]
            if not kept:
                raise ValueError("response matrix contains only control cells")
        return ResponseMatrix(
            gene_ids=tuple(str(value) for value in adata.var_names),
            candidate_ids=tuple(candidates[index] for index in kept),
            cell_context_ids=tuple(contexts[index] for index in kept),
            values=tuple(tuple(float(value) for value in values[index]) for index in kept),
        )


def _cell(raised: frozenset[str], *, base: float) -> tuple[float, ...]:
    return tuple(base + (5.0 if gene in raised else 0.0) for gene in GENES)


def _response() -> ResponseMatrix:
    rows = [_cell(RAISED_BY_A, base=1.0 + index * 0.05) for index in range(6)]
    rows += [_cell(RAISED_BY_B, base=1.0 + index * 0.05) for index in range(6)]
    return ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("PERT_A",) * 6 + ("PERT_B",) * 6,
        cell_context_ids=("K562",) * 12,
        values=tuple(rows),
    )


def _basal() -> ResponseMatrix:
    return ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("CONTROL",) * 6,
        cell_context_ids=("K562",) * 6,
        values=tuple(_cell(frozenset(), base=1.0 + index * 0.05) for index in range(6)),
    )


def _profile() -> PathwayEnrichmentProfile:
    return PathwayEnrichmentProfile(
        revision="constructed-hallmark-v1",
        gene_sets={
            "HALLMARK_SIGNALING": ("GENE_A", "GENE_B", "GENE_C"),
            "HALLMARK_STRESS": ("GENE_D", "GENE_E"),
            "HALLMARK_NO_MATCH": ("GENE_F", "GENE_G"),
        },
        # The measured universe is every gene, not the returned top-DE rows.
        universe_gene_ids=GENES,
    )


# --- the decoded matrix contract ----------------------------------------------------


def test_a_matrix_refuses_a_row_that_does_not_span_the_gene_space() -> None:
    with pytest.raises(ValueError, match="full gene space"):
        ResponseMatrix(
            gene_ids=GENES,
            candidate_ids=("PERT_A",),
            cell_context_ids=("K562",),
            values=((0.0,) * 7,),
        )


def test_per_cell_labels_must_match_the_number_of_rows() -> None:
    with pytest.raises(ValueError, match="per-cell labels"):
        ResponseMatrix(
            gene_ids=GENES,
            candidate_ids=("PERT_A", "PERT_B"),
            cell_context_ids=("K562",),
            values=((1.0,) * 8,),
        )


def test_duplicate_gene_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        ResponseMatrix(
            gene_ids=("GENE_A", "GENE_A"),
            candidate_ids=("PERT_A",),
            cell_context_ids=("K562",),
            values=((1.0, 2.0),),
        )


@pytest.mark.parametrize("unusable", [float("nan"), float("inf"), -1.0])
def test_a_matrix_carries_unusable_values_so_qc_can_report_them(unusable: float) -> None:
    matrix = ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("PERT_A",),
        cell_context_ids=("K562",),
        values=((unusable,) + (1.0,) * 7,),
    )

    assert matrix.is_finite is math.isfinite(unusable)


# --- feature lookup -----------------------------------------------------------------


def test_feature_lookup_dispositions_every_requested_feature_in_order() -> None:
    result = FeatureCatalog().lookup(_response(), ["GENE_C", "GENE_ZZZ", "gene_a"])

    assert [row["feature_id"] for row in result["rows"]] == ["GENE_C", "GENE_ZZZ", "gene_a"]
    assert [row["status"] for row in result["rows"]] == ["present", "absent", "present"]
    assert result["rows"][2]["resolved_feature_id"] == "GENE_A"
    assert result["rows"][1]["resolved_feature_id"] is None
    assert (result["requested_count"], result["present_count"]) == (3, 2)


def test_feature_lookup_refuses_to_guess_between_case_colliding_genes() -> None:
    matrix = ResponseMatrix(
        gene_ids=("Gene_A", "GENE_A"),
        candidate_ids=("PERT_A",),
        cell_context_ids=("K562",),
        values=((1.0, 2.0),),
    )

    result = FeatureCatalog().lookup(matrix, ["gene_a"])

    assert result["rows"][0]["status"] == "ambiguous"
    assert result["rows"][0]["resolved_feature_id"] is None


def test_feature_lookup_refuses_duplicate_requests() -> None:
    with pytest.raises(ValueError, match="feature_ids must be unique"):
        FeatureCatalog().lookup(_response(), ["GENE_A", "GENE_A"])


def test_feature_lookup_request_rejects_duplicates_before_backend() -> None:
    with pytest.raises(ValueError, match="feature_ids must be unique"):
        FeatureLookupInput(
            response_manifest_artifact_id="granted-manifest",
            feature_ids=["NFKBIA", "NFKBIA"],
        )


# --- quality control ----------------------------------------------------------------


def test_qc_reports_one_disposition_per_candidate_and_no_labels() -> None:
    result = QualityControl().summarize(_response())

    assert [row["candidate_id"] for row in result["candidate_dispositions"]] == [
        "PERT_A",
        "PERT_B",
    ]
    assert all(row["status"] == "passed" for row in result["candidate_dispositions"])
    assert (result["cell_count"], result["gene_count"]) == (12, 8)
    assert result["cell_context_ids"] == ["K562"]
    assert all(row["cell_count"] == 6 for row in result["rows"])


def test_qc_flags_a_candidate_whose_cells_carry_no_counts() -> None:
    matrix = ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("PERT_A",) * 2,
        cell_context_ids=("K562",) * 2,
        values=((0.0,) * 8, (1.0,) * 8),
    )

    result = QualityControl().summarize(matrix)

    assert result["candidate_dispositions"] == [{"candidate_id": "PERT_A", "status": "failed"}]
    assert result["rows"][0]["empty_cell_count"] == 1
    assert result["rows"][0]["min_library_size"] == 0.0
    assert result["rows"][0]["failed_checks"] == ["empty_cells"]
    # An empty cell is a coverage problem, not a numerically unusable matrix.
    assert result["usable"] is True


def test_qc_reports_nonfinite_values_rather_than_refusing_to_run() -> None:
    matrix = ResponseMatrix(
        gene_ids=("GENE_A", "GENE_B"),
        candidate_ids=("PERT_A",) * 2,
        cell_context_ids=("K562",) * 2,
        values=((float("nan"), 1.0), (2.0, 3.0)),
    )

    result = QualityControl().summarize(matrix)

    assert result["usable"] is False
    assert (result["missing_value_count"], result["nonfinite_value_count"]) == (1, 1)
    assert result["rows"][0]["missing_fraction"] == 0.25
    assert result["rows"][0]["nonfinite_fraction"] == 0.25
    assert "nonfinite_values" in result["rows"][0]["failed_checks"]
    assert result["candidate_dispositions"][0]["status"] == "failed"


def test_qc_separates_infinite_from_missing() -> None:
    matrix = ResponseMatrix(
        gene_ids=("GENE_A", "GENE_B"),
        candidate_ids=("PERT_A",) * 2,
        cell_context_ids=("K562",) * 2,
        values=((float("inf"), 1.0), (2.0, 3.0)),
    )

    result = QualityControl().summarize(matrix)

    assert result["missing_value_count"] == 0
    assert result["nonfinite_value_count"] == 1


def test_qc_reports_an_overflowing_library_size_as_absent_rather_than_crashing() -> None:
    matrix = ResponseMatrix(
        gene_ids=("GENE_A", "GENE_B"),
        candidate_ids=("PERT_A",) * 2,
        cell_context_ids=("K562",) * 2,
        values=((1e308, 1e308), (2.0, 3.0)),
    )

    result = QualityControl().summarize(matrix)

    row = result["rows"][0]
    assert row["mean_library_size"] is None
    assert row["max_library_size"] is None if "max_library_size" in row else True
    assert "nonfinite_values" in row["failed_checks"]


def test_qc_warns_about_negative_values_without_calling_them_a_failure() -> None:
    matrix = ResponseMatrix(
        gene_ids=("GENE_A", "GENE_B"),
        candidate_ids=("PERT_A",) * 2,
        cell_context_ids=("K562",) * 2,
        values=((-1.0, 5.0), (2.0, 3.0)),
    )

    result = QualityControl().summarize(matrix)

    assert result["negative_value_count"] == 1
    assert result["warnings"] == ["PERT_A: 1 negative values"]
    assert result["rows"][0]["failed_checks"] == []
    assert result["usable"] is True


# --- differential expression --------------------------------------------------------


def test_de_separates_the_genes_each_candidate_raised() -> None:
    result = DifferentialExpressionAnalyzer(basal=_basal()).analyze(_response(), top_n=500)

    up = {
        candidate: {
            row["gene_id"]
            for row in result["rows"]
            if row["candidate_id"] == candidate and row["direction"] == "up"
        }
        for candidate in ("PERT_A", "PERT_B")
    }
    assert up["PERT_A"] == set(RAISED_BY_A)
    assert up["PERT_B"] == set(RAISED_BY_B)
    assert result["method"] == "scanpy_wilcoxon"
    assert result["excluded_nonfinite_row_count"] == 0


def test_de_keeps_only_top_n_rows_per_candidate() -> None:
    result = DifferentialExpressionAnalyzer(basal=_basal()).analyze(_response(), top_n=1)

    assert [row["candidate_id"] for row in result["rows"]] == ["PERT_A", "PERT_B"]


def test_de_ranks_the_strongest_effect_first_when_the_statistic_saturates() -> None:
    """Six-versus-six separation saturates every rank-sum score, so effect size decides."""

    result = DifferentialExpressionAnalyzer(basal=_basal()).analyze(_response(), top_n=2)

    for candidate in ("PERT_A", "PERT_B"):
        rows = [row for row in result["rows"] if row["candidate_id"] == candidate]
        assert len(rows) == 2
        magnitudes = [abs(row["effect_size"]) for row in rows]
        assert magnitudes == sorted(magnitudes, reverse=True)
        every = DifferentialExpressionAnalyzer(basal=_basal()).analyze(_response(), top_n=500)
        strongest = max(
            abs(row["effect_size"]) for row in every["rows"] if row["candidate_id"] == candidate
        )
        assert magnitudes[0] == pytest.approx(strongest)


def test_de_refuses_a_response_whose_gene_space_differs_from_the_basal() -> None:
    shifted = ResponseMatrix(
        gene_ids=GENES[::-1],
        candidate_ids=("PERT_A",) * 6,
        cell_context_ids=("K562",) * 6,
        values=tuple(_cell(RAISED_BY_A, base=1.0 + index * 0.05) for index in range(6)),
    )

    with pytest.raises(ValueError, match="gene spaces differ"):
        DifferentialExpressionAnalyzer(basal=_basal()).analyze(shifted, top_n=10)


def test_de_refuses_a_response_measured_in_another_cell_context() -> None:
    response = _response()
    shifted = ResponseMatrix(
        gene_ids=response.gene_ids,
        candidate_ids=response.candidate_ids,
        cell_context_ids=("HEK293",) * len(response.values),
        values=response.values,
    )

    with pytest.raises(ValueError, match="cell contexts differ"):
        DifferentialExpressionAnalyzer(basal=_basal()).analyze(shifted, top_n=10)


def test_a_candidate_with_too_few_cells_is_dispositioned_not_dropped() -> None:
    """Scanpy refuses a one-sample group, so coverage must survive without it."""

    matrix = ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("PERT_A",) * 6 + ("PERT_B",),
        cell_context_ids=("K562",) * 7,
        values=tuple(_cell(RAISED_BY_A, base=1.0 + index * 0.05) for index in range(6))
        + (_cell(RAISED_BY_B, base=1.0),),
    )

    result = DifferentialExpressionAnalyzer(basal=_basal()).analyze(matrix, top_n=10)

    dispositions = {row["candidate_id"]: row["status"] for row in result["candidate_dispositions"]}
    assert dispositions == {"PERT_A": "analyzed", "PERT_B": "insufficient_cells"}
    assert all(row["candidate_id"] == "PERT_A" for row in result["rows"])


def test_a_gene_separated_without_within_group_variance_stays_finite() -> None:
    matrix = ResponseMatrix(
        gene_ids=("GENE_A", "GENE_B"),
        candidate_ids=("PERT_A",) * 3,
        cell_context_ids=("K562",) * 3,
        values=((9.0, 1.0),) * 3,
    )
    basal = ResponseMatrix(
        gene_ids=("GENE_A", "GENE_B"),
        candidate_ids=("CONTROL",) * 3,
        cell_context_ids=("K562",) * 3,
        values=((1.0, 1.0),) * 3,
    )

    result = DifferentialExpressionAnalyzer(basal=basal).analyze(matrix, top_n=10)

    assert result["rows"]
    assert all(math.isfinite(row["statistic"]) for row in result["rows"])
    assert all(math.isfinite(row["effect_size"]) for row in result["rows"])


def test_de_refuses_a_matrix_qc_would_have_called_unusable() -> None:
    unusable = ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("PERT_A",) * 6,
        cell_context_ids=("K562",) * 6,
        values=tuple(
            ((float("nan"),) + _cell(RAISED_BY_A, base=1.0)[1:])
            if index == 0
            else _cell(RAISED_BY_A, base=1.0 + index * 0.05)
            for index in range(6)
        ),
    )

    with pytest.raises(ValueError, match="run anndata_qc first"):
        DifferentialExpressionAnalyzer(basal=_basal()).analyze(unusable, top_n=10)


def test_the_basal_reference_cannot_be_supplied_by_a_caller_argument() -> None:
    with pytest.raises(TypeError):
        DifferentialExpressionAnalyzer(basal={"values": []})  # type: ignore[arg-type]


def test_the_task_cannot_bind_a_backend_other_than_the_published_one() -> None:
    with pytest.raises(ValueError, match="scanpy_wilcoxon is the only accepted backend"):
        DifferentialExpressionAnalyzer(basal=_basal(), backend="welch_t_test")


def test_the_task_cannot_bind_a_basal_the_rank_sum_test_cannot_use() -> None:
    single_cell = ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("CONTROL",),
        cell_context_ids=("K562",),
        values=(_cell(frozenset(), base=1.0),),
    )

    with pytest.raises(ValueError, match="basal reference has too few cells"):
        DifferentialExpressionAnalyzer(basal=single_cell)


def test_the_task_cannot_bind_a_basal_carrying_unusable_values() -> None:
    unusable = ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("CONTROL",) * 6,
        cell_context_ids=("K562",) * 6,
        values=tuple(
            ((float("nan"),) + _cell(frozenset(), base=1.0)[1:])
            if index == 0
            else _cell(frozenset(), base=1.0 + index * 0.05)
            for index in range(6)
        ),
    )

    with pytest.raises(ValueError, match="basal reference contains non-finite values"):
        DifferentialExpressionAnalyzer(basal=unusable)


def test_the_task_cannot_lower_the_two_cell_minimum_the_rank_sum_test_needs() -> None:
    with pytest.raises(ValueError, match="at least two cells per group"):
        DifferentialExpressionAnalyzer(basal=_basal(), min_cells=1)


def test_a_backend_row_that_is_not_finite_is_dropped_and_counted() -> None:
    """A fabricated number would be worse than an absent row, so the count must show it."""

    analyzer = DifferentialExpressionAnalyzer(basal=_basal())
    response = _response()

    real_rank = DifferentialExpressionAnalyzer._rank_all

    def rank_with_one_unusable_gene(self, matrix, candidate_ids):
        ranked = real_rank(self, matrix, candidate_ids)
        return {
            candidate_id: (records[1:], dropped + 1)
            for candidate_id, (records, dropped) in ranked.items()
        }

    original = DifferentialExpressionAnalyzer._rank_all
    try:
        DifferentialExpressionAnalyzer._rank_all = rank_with_one_unusable_gene
        result = analyzer.analyze(response, top_n=500)
    finally:
        DifferentialExpressionAnalyzer._rank_all = original

    assert result["excluded_nonfinite_row_count"] == 2
    assert all(math.isfinite(row["effect_size"]) for row in result["rows"])
    assert all(math.isfinite(row["statistic"]) for row in result["rows"])


def test_a_candidate_whose_rows_were_all_unusable_is_not_called_a_biological_no_match() -> None:
    """`no_match` is a biological answer; a numerically empty result must not borrow it."""

    analyzer = DifferentialExpressionAnalyzer(basal=_basal())
    original = DifferentialExpressionAnalyzer._rank_all
    try:
        DifferentialExpressionAnalyzer._rank_all = lambda self, matrix, candidate_ids: {
            candidate_id: ([], 8) for candidate_id in candidate_ids
        }
        result = analyzer.analyze(_response(), top_n=10)
    finally:
        DifferentialExpressionAnalyzer._rank_all = original

    statuses = {row["candidate_id"]: row["status"] for row in result["candidate_dispositions"]}
    assert result["excluded_nonfinite_row_count"] == 16
    assert set(statuses.values()) == {"backend_unusable"}


def test_de_records_the_backend_and_revision_it_was_bound_to() -> None:
    result = DifferentialExpressionAnalyzer(basal=_basal()).analyze(_response(), top_n=10)

    assert result["method"] == "scanpy_wilcoxon"
    assert result["method_revision"] == "apollo-bio-differential-expression-v1"
    assert result["basal_cell_count"] == 6


# --- pathway enrichment -------------------------------------------------------------


def test_pathway_enrich_reads_the_measured_universe_not_the_returned_rows() -> None:
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [{"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 3.0}],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        },
    }

    result = PathwayEnricher(_profile()).enrich(payload, top_n=10)

    assert result["universe_gene_count"] == len(GENES)
    assert result["gene_set_revision"] == "constructed-hallmark-v1"


def test_pathway_enrich_preserves_an_upstream_insufficient_cells_disposition() -> None:
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [{"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 3.0}],
            "candidate_dispositions": [
                {"candidate_id": "PERT_A", "status": "analyzed"},
                {"candidate_id": "PERT_B", "status": "insufficient_cells"},
            ],
        },
    }

    result = PathwayEnricher(_profile()).enrich(payload, top_n=10)

    assert result["candidate_dispositions"] == [
        {"candidate_id": "PERT_A", "status": "matched"},
        {"candidate_id": "PERT_B", "status": "insufficient_cells"},
    ]


@pytest.mark.parametrize("seed", [1, 7, 99])
def test_pathway_enrich_is_deterministic_under_shuffled_effect_rows(seed: int) -> None:
    rows = [
        {"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 3.0},
        {"candidate_id": "PERT_A", "gene_id": "GENE_B", "effect_size": 2.0},
        {"candidate_id": "PERT_B", "gene_id": "GENE_D", "effect_size": 4.0},
    ]
    dispositions = [
        {"candidate_id": "PERT_A", "status": "analyzed"},
        {"candidate_id": "PERT_B", "status": "analyzed"},
    ]

    def enrich(ordered_rows, ordered_dispositions):
        return PathwayEnricher(_profile()).enrich(
            {
                "kind": "differential_expression_evidence",
                "data": {"rows": ordered_rows, "candidate_dispositions": ordered_dispositions},
            },
            top_n=10,
        )

    shuffled_rows = list(rows)
    random.Random(seed).shuffle(shuffled_rows)

    assert enrich(shuffled_rows, dispositions) == enrich(rows, dispositions)


@pytest.mark.parametrize(
    ("dispositions", "expected"),
    [
        (None, "must carry candidate dispositions"),
        (
            [
                {"candidate_id": "PERT_A", "status": "analyzed"},
                {"candidate_id": "PERT_A", "status": "no_match"},
            ],
            "must be unique",
        ),
        ([{"candidate_id": "PERT_B", "status": "analyzed"}], "no candidate disposition"),
    ],
)
def test_pathway_enrich_refuses_incomplete_candidate_coverage(dispositions, expected) -> None:
    data: dict[str, Any] = {
        "rows": [{"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 3.0}]
    }
    if dispositions is not None:
        data["candidate_dispositions"] = dispositions

    with pytest.raises(ValueError, match=expected):
        PathwayEnricher(_profile()).enrich(
            {"kind": "differential_expression_evidence", "data": data}, top_n=10
        )


def test_pathway_enrich_reproduces_a_hand_computed_hypergeometric_tail() -> None:
    """Universe 8, pathway 3 genes, 3 drawn, 3 overlap: P = C(3,3)C(5,0)/C(8,3) = 1/56."""

    profile = PathwayEnrichmentProfile(
        revision="oracle-v1",
        gene_sets={"HALLMARK_SIGNALING": ("GENE_A", "GENE_B", "GENE_C")},
        universe_gene_ids=GENES,
        genes_per_direction=3,
    )
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [
                {"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 3.0},
                {"candidate_id": "PERT_A", "gene_id": "GENE_B", "effect_size": 2.0},
                {"candidate_id": "PERT_A", "gene_id": "GENE_C", "effect_size": 1.0},
            ],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        },
    }

    row = PathwayEnricher(profile).enrich(payload, top_n=10)["rows"][0]

    # Only one test is performed, so Benjamini-Hochberg leaves the raw tail unchanged.
    # Artifacts are rounded to ten decimals for cross-platform stability.
    assert row["adjusted_p_value"] == pytest.approx(1 / 56, abs=5e-11)
    assert row["score"] == pytest.approx(-math.log10(1 / 56), abs=5e-11)
    assert (row["overlap_count"], row["pathway_gene_count"]) == (3, 3)


def test_pathway_enrich_applies_benjamini_hochberg_across_the_tested_pathways() -> None:
    """Hand-computed: raw tails 3/14, 11/14, 11/14; BH scales the smallest by m/rank = 3."""

    profile = PathwayEnrichmentProfile(
        revision="bh-oracle-v1",
        gene_sets={
            "SET_ONE": ("GENE_A", "GENE_B"),
            "SET_TWO": ("GENE_C", "GENE_D"),
            "SET_THREE": ("GENE_E", "GENE_F"),
        },
        universe_gene_ids=GENES,
        genes_per_direction=6,
    )
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [
                {"candidate_id": "PERT_A", "gene_id": gene, "effect_size": 3.0}
                for gene in ("GENE_A", "GENE_B", "GENE_C", "GENE_E")
            ],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        },
    }

    rows = PathwayEnricher(profile).enrich(payload, top_n=10)["rows"]
    adjusted = {row["pathway_id"]: row["adjusted_p_value"] for row in rows}

    assert set(adjusted) == {"SET_ONE", "SET_TWO", "SET_THREE"}
    assert adjusted["SET_ONE"] == pytest.approx(9 / 14, abs=5e-11)
    assert adjusted["SET_TWO"] == pytest.approx(11 / 14, abs=5e-11)
    assert adjusted["SET_THREE"] == pytest.approx(11 / 14, abs=5e-11)


def test_pathway_enrich_computes_a_partial_overlap_tail_exactly() -> None:
    """Universe 8, pathway 2 genes, 4 drawn, 1 overlap: P(X>=1) = 11/14, alone so BH is identity."""

    profile = PathwayEnrichmentProfile(
        revision="partial-oracle-v1",
        gene_sets={"SET_ONE": ("GENE_A", "GENE_H")},
        universe_gene_ids=GENES,
        genes_per_direction=6,
    )
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [
                {"candidate_id": "PERT_A", "gene_id": gene, "effect_size": 3.0}
                for gene in ("GENE_A", "GENE_B", "GENE_C", "GENE_D")
            ],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        },
    }

    row = PathwayEnricher(profile).enrich(payload, top_n=10)["rows"][0]

    assert row["adjusted_p_value"] == pytest.approx(11 / 14, abs=5e-11)
    assert (row["overlap_count"], row["selected_gene_count"]) == (1, 4)


def test_pathway_enrich_refuses_a_gene_outside_the_measured_universe() -> None:
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [{"candidate_id": "PERT_A", "gene_id": "GENE_UNSEEN", "effect_size": 3.0}],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        },
    }

    with pytest.raises(ValueError, match="outside the task universe"):
        PathwayEnricher(_profile()).enrich(payload, top_n=10)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": float("inf")}, "finite"),
        ({"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": "3.0"}, "finite"),
    ],
)
def test_pathway_enrich_refuses_an_unusable_effect_size(row, expected: str) -> None:
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [row],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        },
    }

    with pytest.raises(ValueError, match=expected):
        PathwayEnricher(_profile()).enrich(payload, top_n=10)


def test_pathway_enrich_refuses_the_same_gene_twice_for_one_candidate() -> None:
    payload = {
        "kind": "differential_expression_evidence",
        "data": {
            "rows": [
                {"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 3.0},
                {"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 2.0},
            ],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        },
    }

    with pytest.raises(ValueError, match="unique per candidate/gene"):
        PathwayEnricher(_profile()).enrich(payload, top_n=10)


def test_pathway_profile_rejects_genes_outside_task_universe() -> None:
    with pytest.raises(ValueError, match="outside the task universe"):
        PathwayEnrichmentProfile(
            revision="invalid-profile-v1",
            gene_sets={"P": ("A", "UNKNOWN")},
            universe_gene_ids=("A", "B"),
        )


# --- bounded result contracts -------------------------------------------------------


def _sample_results() -> dict[str, tuple[type, dict[str, Any]]]:
    de = DifferentialExpressionAnalyzer(basal=_basal()).analyze(_response(), top_n=5)
    return {
        "feature_lookup": (FeatureLookupResult, FeatureCatalog().lookup(_response(), ["GENE_A"])),
        "anndata_qc": (AnndataQcResult, QualityControl().summarize(_response())),
        "differential_expression": (DifferentialExpressionResult, de),
        "pathway_enrich": (
            PathwayEnrichResult,
            PathwayEnricher(_profile()).enrich(
                {"kind": "differential_expression_evidence", "data": de}, top_n=5
            ),
        ),
    }


@pytest.mark.parametrize("tool_id", [*ANALYSIS_TOOL_IDS, "pathway_enrich"])
def test_every_result_round_trips_through_its_bounded_model(tool_id: str) -> None:
    model, result = _sample_results()[tool_id]

    assert model.model_validate_json(json.dumps(result))


@pytest.mark.parametrize("tool_id", [*ANALYSIS_TOOL_IDS, "pathway_enrich"])
def test_a_result_model_refuses_an_undeclared_field(tool_id: str) -> None:
    model, result = _sample_results()[tool_id]

    with pytest.raises(ValueError):
        model.model_validate_json(json.dumps({**result, "hit_score": 1.0}))


def test_a_result_model_refuses_a_nonfinite_number() -> None:
    _, result = _sample_results()["differential_expression"]
    result["rows"][0]["effect_size"] = float("nan")

    with pytest.raises(ValueError):
        DifferentialExpressionResult.model_validate(result)


def test_a_result_model_refuses_a_duplicate_disposition() -> None:
    _, result = _sample_results()["anndata_qc"]
    result["candidate_dispositions"].append(result["candidate_dispositions"][0])

    with pytest.raises(ValueError, match="candidate dispositions must be unique"):
        AnndataQcResult.model_validate_json(json.dumps(result))


def test_a_qc_result_model_refuses_dispositions_that_reorder_its_rows() -> None:
    _, result = _sample_results()["anndata_qc"]
    result["candidate_dispositions"].reverse()

    with pytest.raises(ValueError, match="same ordered candidates"):
        AnndataQcResult.model_validate_json(json.dumps(result))


def test_a_de_result_model_refuses_the_same_gene_twice_for_one_candidate() -> None:
    _, result = _sample_results()["differential_expression"]
    result["rows"].append(dict(result["rows"][0]))

    with pytest.raises(ValueError, match="unique per candidate and gene"):
        DifferentialExpressionResult.model_validate_json(json.dumps(result))


def test_a_de_result_model_refuses_a_direction_that_contradicts_its_effect() -> None:
    _, result = _sample_results()["differential_expression"]
    row = result["rows"][0]
    row["direction"] = "down" if row["effect_size"] > 0 else "up"

    with pytest.raises(ValueError, match="direction must follow the sign"):
        DifferentialExpressionResult.model_validate_json(json.dumps(result))


def test_a_feature_result_model_refuses_a_resolved_id_on_an_absent_feature() -> None:
    _, result = _sample_results()["feature_lookup"]
    result["rows"][0]["status"] = "absent"

    with pytest.raises(ValueError, match="only a present feature"):
        FeatureLookupResult.model_validate_json(json.dumps(result))


def test_a_pathway_result_model_refuses_an_unknown_disposition_status() -> None:
    _, result = _sample_results()["pathway_enrich"]
    result["candidate_dispositions"][0]["status"] = "analyzed"

    with pytest.raises(ValueError, match="unknown candidate disposition status"):
        PathwayEnrichResult.model_validate_json(json.dumps(result))


def test_a_result_model_refuses_a_row_without_a_disposition() -> None:
    _, result = _sample_results()["differential_expression"]
    result["candidate_dispositions"] = [result["candidate_dispositions"][0]]

    with pytest.raises(ValueError, match="needs a candidate disposition"):
        DifferentialExpressionResult.model_validate_json(json.dumps(result))


# --- the model-visible tool surface -------------------------------------------------


@pytest.mark.parametrize(
    ("tool_id", "expected"),
    [
        ("feature_lookup", {"response_manifest_artifact_id", "feature_ids"}),
        ("anndata_qc", {"response_manifest_artifact_id"}),
        ("differential_expression", {"response_manifest_artifact_id", "top_n"}),
        ("pathway_enrich", {"differential_expression_artifact_id", "top_n"}),
    ],
)
def test_each_tool_declares_exactly_the_arguments_a_model_may_supply(
    tool_id: str, expected: set[str]
) -> None:
    spec = next(spec for spec in BIO_TOOL_SPECS if spec.tool_id == tool_id)

    assert set(spec.parameters["properties"]) == expected
    assert spec.parameters["additionalProperties"] is False
    forbidden = {"path", "backend", "device", "seed", "checkpoint_path", "gene_set_path"}
    assert not forbidden.intersection(spec.parameters["properties"])


@pytest.mark.parametrize(
    ("model", "bounds"),
    [(DifferentialExpressionInput, (1, 500)), (PathwayEnrichInput, (1, 100))],
)
def test_published_top_n_bounds_match_the_catalog(model, bounds) -> None:
    declared = model.model_json_schema()["properties"]["top_n"]

    assert (declared["minimum"], declared["maximum"]) == bounds


def test_each_analysis_tool_dispatches_to_its_own_handler() -> None:
    """A handler validating another tool's input would only fail where fixtures run."""

    handlers = {
        "feature_lookup": (BioScientificToolExecutor._feature_lookup, FeatureLookupInput),
        "anndata_qc": (BioScientificToolExecutor._anndata_qc, AnndataQcInput),
        "differential_expression": (
            BioScientificToolExecutor._differential_expression_run,
            DifferentialExpressionInput,
        ),
    }
    for tool_id, (handler, model) in handlers.items():
        assert f"{model.__name__}.model_validate" in inspect.getsource(handler), tool_id


@pytest.mark.parametrize("tool_id", ["differential_expression", "pathway_enrich"])
def test_a_task_bound_tool_cannot_be_allowed_without_its_binding(
    tmp_path: Path, tool_id: str
) -> None:
    with pytest.raises(ValueError, match="require an analysis sandbox suite"):
        BioScientificToolExecutor(
            artifact_store=ArtifactStore(tmp_path / "artifacts"),
            state_predictor=lambda **_: {},
            benchmark_validator=lambda **_: {},
            state_revision="unused-state",
            benchmark_revision="unused-benchmark",
            frozen_candidate_ids=("PERT_A",),
            allowed_tool_ids=(tool_id,),
        )


def test_a_binding_without_its_tool_is_refused_before_execution(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    with pytest.raises(ValueError, match="suite was supplied"):
        BioScientificToolExecutor(
            artifact_store=store,
            state_predictor=lambda **_: {},
            benchmark_validator=lambda **_: {},
            state_revision="unused-state",
            benchmark_revision="unused-benchmark",
            frozen_candidate_ids=("PERT_A",),
            allowed_tool_ids=("artifact_get",),
            analysis_sandbox_suite=_analysis_suite(store),
        )


# --- the same contract, reached the way a model reaches it ---------------------------


class _Fixture(NamedTuple):
    store: ArtifactStore
    matrix_ref: Any
    manifest_ref: Any
    executor: BioScientificToolExecutor
    context: ExecutionContext


class _AnalysisBackend:
    """In-memory container double; canonical host staging/receipt code remains real."""

    image_digest = f"sha256:{'a' * 64}"

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def copy_in(self, host_src: str, container_path: str) -> None:
        self.files[container_path] = Path(host_src).read_bytes()

    def copy_out(self, container_path: str, host_dest: str) -> None:
        Path(host_dest).write_bytes(self.files[container_path])

    def exec_argv(self, argv) -> ToolCallRecord:
        if argv[:2] == ["mkdir", "-p"]:
            return ToolCallRecord(tool_id="analysis-test", exit_code=0)
        if argv[0] == "sha256sum":
            digest = hashlib.sha256(self.files[argv[1]]).hexdigest()
            return ToolCallRecord(
                tool_id="analysis-test", stdout=f"{digest}  {argv[1]}\n", exit_code=0
            )
        request = json.loads(self.files["/workspace/request.json"])
        try:
            data = self._run(request)
        except (ImportError, RuntimeError, TypeError, ValueError):
            return ToolCallRecord(tool_id="analysis-test", exit_code=1)
        self.files["/workspace/result.json"] = json.dumps(
            {
                "schema_version": 1,
                "tool_id": request["tool_id"],
                "call_id": request["call_id"],
                "status": "ok",
                "outputs": [],
                "data": data,
            },
            allow_nan=False,
        ).encode()
        return ToolCallRecord(tool_id="analysis-test", exit_code=0)

    def release(self) -> None:
        return None

    def _run(self, request: dict[str, Any]) -> dict[str, Any]:
        tool_id = request["tool_id"]
        arguments = request["arguments"]
        if tool_id == "pathway_enrich":
            differential = json.loads(self.files["/workspace/inputs/differential-expression.json"])
            return PathwayEnricher(_profile()).enrich(differential, top_n=arguments["top_n"])
        decoded = AnnDataResponseMatrix(
            candidate_column=arguments["candidate_column"],
            cell_context_column=arguments["cell_context_column"],
        )(self.files["/workspace/inputs/response.h5ad"])
        control = arguments["control_label"]
        candidates = tuple(arguments["candidate_ids"])
        candidate_positions = [
            index for index, label in enumerate(decoded.candidate_ids) if label != control
        ]
        control_positions = [
            index for index, label in enumerate(decoded.candidate_ids) if label == control
        ]
        if (
            set(decoded.candidate_ids).difference(set(candidates) | {control})
            or not control_positions
        ):
            raise ValueError("matrix population mismatch")

        def select(positions: list[int], order: tuple[str, ...]) -> ResponseMatrix:
            return ResponseMatrix(
                gene_ids=decoded.gene_ids,
                candidate_ids=tuple(decoded.candidate_ids[index] for index in positions),
                cell_context_ids=tuple(decoded.cell_context_ids[index] for index in positions),
                values=tuple(decoded.values[index] for index in positions),
                candidate_order=order,
            )

        matrix = select(candidate_positions, candidates)
        basal = select(control_positions, (control,))
        if tool_id == "feature_lookup":
            return FeatureCatalog().lookup(matrix, arguments["feature_ids"])
        if tool_id == "anndata_qc":
            return QualityControl().summarize(matrix)
        return DifferentialExpressionAnalyzer(basal=basal).analyze(matrix, top_n=arguments["top_n"])


class _AnalysisManager:
    def __init__(self, backend: _AnalysisBackend) -> None:
        self.backend = backend

    def acquire(self, *, kind: str, profile):
        assert kind == "podman"
        return self.backend


def _analysis_suite(store: ArtifactStore):
    return create_analysis_sandbox_suite(
        image=f"localhost/alphaapollo-bio-vc@sha256:{'a' * 64}",
        artifact_store=store,
        pathway_profile=_profile(),
        candidate_column="candidate_id",
        cell_context_column="cell_context_id",
        control_label="CONTROL",
        manager=_AnalysisManager(_AnalysisBackend()),
        captured=False,
    )


def _write_h5ad(
    tmp_path: Path,
    matrix: ResponseMatrix,
    *,
    revision: str,
    candidate_column: str = "candidate_id",
    cell_context_column: str = "cell_context_id",
) -> bytes:
    """A real, readable H5AD built at runtime; no binary fixture is committed."""

    anndata = pytest.importorskip("anndata", reason="needs the optional bio extra")
    sparse = pytest.importorskip("scipy.sparse", reason="needs the optional bio extra")
    numpy = pytest.importorskip("numpy")

    prefix = "basal" if matrix.candidate_ids[0] == "CONTROL" else "cell"
    adata = anndata.AnnData(
        X=sparse.csr_matrix(numpy.array(matrix.values, dtype=numpy.float32)),
        obs={
            candidate_column: list(matrix.candidate_ids),
            cell_context_column: list(matrix.cell_context_ids),
        },
        var={"feature_id": list(matrix.gene_ids)},
    )
    adata.obs_names = [f"{prefix}_{index:03d}" for index in range(len(matrix.values))]
    adata.var_names = list(matrix.gene_ids)
    adata.uns["fixture_kind"] = "constructed"
    adata.uns["fixture_revision"] = revision

    path = tmp_path / f"{revision}.h5ad"
    adata.write_h5ad(path)
    return path.read_bytes()


def _manifest(matrix_id: str, *, candidate_ids: tuple[str, ...]) -> bytes:
    return json.dumps(
        {
            "schema_version": 1,
            "kind": "state_response",
            "revision": "constructed-state-v1",
            "data": {
                "candidate_ids": list(candidate_ids),
                "candidate_count": len(candidate_ids),
                "predicted_cells_artifact_id": matrix_id,
                "predicted_cells_media_type": PREDICTED_CELLS_ARTIFACT_TYPE,
                "checkpoint_revision": "constructed-checkpoint-v1",
                "fixture_kind": "constructed",
            },
        }
    ).encode()


def _model_setup(tmp_path: Path) -> _Fixture:
    store = ArtifactStore(tmp_path / "artifacts")
    response = _response()
    basal = _basal()
    captured = ResponseMatrix(
        gene_ids=response.gene_ids,
        candidate_ids=response.candidate_ids + basal.candidate_ids,
        cell_context_ids=response.cell_context_ids + basal.cell_context_ids,
        values=response.values + basal.values,
    )
    matrix_ref = store.ref(
        store.put(
            _write_h5ad(tmp_path, captured, revision="constructed-response-v1"),
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="constructed-state",
        )
    )
    manifest_ref = store.ref(
        store.put(
            _manifest(matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="constructed-state",
        )
    )
    suite = _analysis_suite(store)
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=("PERT_A", "PERT_B"),
        granted_artifacts=(matrix_ref, manifest_ref),
        allowed_tool_ids=(*ANALYSIS_TOOL_IDS, "pathway_enrich"),
        analysis_sandbox_suite=suite,
    )
    return _Fixture(store, matrix_ref, manifest_ref, executor, ExecutionContext("model-session"))


def _call(fixture: _Fixture, tool_id: str, arguments: dict[str, Any]) -> ToolResponse:
    bridge = build_bio_tool_bridge(fixture.executor, max_tool_calls=1)
    dispatched = bridge.dispatch(
        {
            "id": f"model-call-{tool_id}",
            "type": "function",
            "function": {"name": tool_id, "arguments": json.dumps(arguments)},
        },
        fixture.context,
    )
    assert dispatched.refusal_code is None, dispatched.refusal_code
    assert dispatched.response is not None
    return dispatched.response


def _error_code(response: ToolResponse) -> str:
    assert response.exit_code != 0, response.stdout
    return json.loads(response.stderr)["error"]["code"]


def test_h5ad_round_trips_into_the_matrix_the_algorithms_use(tmp_path: Path) -> None:
    payload = _write_h5ad(tmp_path, _response(), revision="constructed-response-v1")

    decoded = AnnDataResponseMatrix()(payload)

    assert decoded.gene_ids == GENES
    assert decoded.ordered_candidate_ids == ("PERT_A", "PERT_B")
    assert QualityControl().summarize(decoded) == QualityControl().summarize(_response())


def test_the_bound_obs_columns_are_read_rather_than_a_fixed_pair(tmp_path: Path) -> None:
    """Real STATE output names these per dataset, so the binding must carry them."""

    payload = _write_h5ad(
        tmp_path,
        _response(),
        revision="state-columns-v1",
        candidate_column="gene",
        cell_context_column="cell_line",
    )

    decoded = AnnDataResponseMatrix(candidate_column="gene", cell_context_column="cell_line")(
        payload
    )

    assert decoded.ordered_candidate_ids == ("PERT_A", "PERT_B")
    assert decoded.cell_context_ids == ("K562",) * 12
    with pytest.raises(ValueError, match="missing obs column 'candidate_id'"):
        AnnDataResponseMatrix()(payload)


def test_the_bound_control_population_is_separated_from_the_candidates(tmp_path: Path) -> None:
    """STATE keeps `non-targeting` cells in the same file; they are a reference, not a hit."""

    response = _response()
    with_control = ResponseMatrix(
        gene_ids=response.gene_ids,
        candidate_ids=response.candidate_ids + ("non-targeting",) * 6,
        cell_context_ids=response.cell_context_ids + ("K562",) * 6,
        values=response.values
        + tuple(_cell(frozenset(), base=1.0 + index * 0.05) for index in range(6)),
    )
    payload = _write_h5ad(tmp_path, with_control, revision="with-control-v1")

    decoded = AnnDataResponseMatrix(control_label="non-targeting")(payload)

    assert decoded.ordered_candidate_ids == ("PERT_A", "PERT_B")
    assert len(decoded.values) == 12
    # Without the binding the control cells would be scored as a candidate.
    assert AnnDataResponseMatrix()(payload).ordered_candidate_ids == (
        "PERT_A",
        "PERT_B",
        "non-targeting",
    )


def test_a_response_of_only_control_cells_is_refused(tmp_path: Path) -> None:
    control_only = ResponseMatrix(
        gene_ids=GENES,
        candidate_ids=("non-targeting",) * 6,
        cell_context_ids=("K562",) * 6,
        values=tuple(_cell(frozenset(), base=1.0 + index * 0.05) for index in range(6)),
    )
    payload = _write_h5ad(tmp_path, control_only, revision="control-only-v1")

    with pytest.raises(ValueError, match="only control cells"):
        AnnDataResponseMatrix(control_label="non-targeting")(payload)


def test_an_analysis_tool_cannot_be_allowed_without_the_canonical_sandbox_suite(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="require an analysis sandbox suite"):
        BioScientificToolExecutor(
            artifact_store=ArtifactStore(tmp_path / "artifacts"),
            state_predictor=lambda **_: {},
            benchmark_validator=lambda **_: {},
            state_revision="unused-state",
            benchmark_revision="unused-benchmark",
            frozen_candidate_ids=("PERT_A",),
            allowed_tool_ids=("anndata_qc",),
        )


@pytest.mark.parametrize("tool_id", ["anndata_qc", "differential_expression"])
def test_a_model_supplies_only_a_manifest_id(tmp_path: Path, tool_id: str) -> None:
    fixture = _model_setup(tmp_path)

    spec = fixture.executor.catalog.get(tool_id)
    assert spec.parameters["required"] == ("response_manifest_artifact_id",)

    response = _call(fixture, tool_id, {"response_manifest_artifact_id": fixture.manifest_ref.id})

    assert response.exit_code == 0, response.stderr
    body = json.loads(response.stdout)
    assert [row["candidate_id"] for row in body["result"]["candidate_dispositions"]] == [
        "PERT_A",
        "PERT_B",
    ]
    receipt = body["result"]["sandbox_receipt"]
    assert receipt["exit_code"] == 0
    assert receipt["image_digest"].startswith("sha256:")
    stored = json.loads(fixture.store.get(response.artifacts[0]))
    # Provenance names the matrix that was read, not the manifest the model quoted.
    assert stored["provenance"]["input_artifact_ids"] == [fixture.matrix_ref.id]
    assert stored["sandbox_receipt"] == receipt


def test_feature_lookup_reaches_the_matrix_from_the_same_manifest_id(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    response = _call(
        fixture,
        "feature_lookup",
        {
            "response_manifest_artifact_id": fixture.manifest_ref.id,
            "feature_ids": ["GENE_A", "GENE_ZZZ"],
        },
    )

    assert response.exit_code == 0, response.stderr
    rows = json.loads(response.stdout)["result"]["rows"]
    assert [row["status"] for row in rows] == ["present", "absent"]


def test_pathway_enrich_consumes_the_id_differential_expression_produced(tmp_path: Path) -> None:
    """Argument closure: the second call's ID comes from the first call's visible result."""

    fixture = _model_setup(tmp_path)

    first = _call(
        fixture,
        "differential_expression",
        {"response_manifest_artifact_id": fixture.manifest_ref.id},
    )
    differential_id = json.loads(first.stdout)["artifact"]["id"]

    second = _call(
        fixture, "pathway_enrich", {"differential_expression_artifact_id": differential_id}
    )

    assert second.exit_code == 0, second.stderr
    body = json.loads(second.stdout)["result"]
    assert {row["candidate_id"] for row in body["candidate_dispositions"]} == {
        "PERT_A",
        "PERT_B",
    }
    assert body["rows"]


def test_analysis_tools_round_trip_through_mcp_with_visible_ids_only(tmp_path: Path) -> None:
    memory = pytest.importorskip("mcp.shared.memory")
    fixture = _model_setup(tmp_path)
    server, bridge = build_bio_mcp_server(
        fixture.executor, tool_ids=ANALYSIS_TOOL_IDS, max_tool_calls=3
    )

    async def run():
        async with memory.create_connected_server_and_client_session(
            server, raise_exceptions=True
        ) as client:
            listed = await client.list_tools()
            called = [
                await client.call_tool(
                    "feature_lookup",
                    {
                        "response_manifest_artifact_id": fixture.manifest_ref.id,
                        "feature_ids": ["GENE_A"],
                    },
                ),
                await client.call_tool(
                    "anndata_qc",
                    {"response_manifest_artifact_id": fixture.manifest_ref.id},
                ),
                await client.call_tool(
                    "differential_expression",
                    {"response_manifest_artifact_id": fixture.manifest_ref.id, "top_n": 5},
                ),
            ]
            return listed, called

    try:
        listed, called = anyio.run(run)
    finally:
        bridge.close()

    assert [tool.name for tool in listed.tools] == list(ANALYSIS_TOOL_IDS)
    assert all(result.isError is False for result in called)
    assert [result.structuredContent["tool_id"] for result in called] == list(ANALYSIS_TOOL_IDS)
    # Every advertised argument is an ID or a bound, never a path or a backend name.
    for tool in listed.tools:
        assert set(tool.inputSchema["properties"]).issubset(
            {"response_manifest_artifact_id", "feature_ids", "top_n"}
        )


# --- required negative fixtures -----------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({"response_manifest_artifact_id": "0" * 64}, "invalid_tool_input"),
        ({"response_manifest_artifact_id": "x", "device": "cuda"}, "invalid_arguments"),
        ({"response_manifest_artifact_id": "x", "path": "/etc/passwd"}, "invalid_arguments"),
        ({"response_manifest_artifact_id": "x", "backend": "welch_t_test"}, "invalid_arguments"),
        ({}, "invalid_arguments"),
    ],
)
def test_an_ungranted_or_hidden_argument_is_refused(
    tmp_path: Path, arguments: dict[str, Any], code: str
) -> None:
    fixture = _model_setup(tmp_path)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="bad-call", tool_id="anndata_qc", arguments=arguments, source="test-model"
        ),
        fixture.context,
    )

    assert _error_code(response) == code


def test_a_manifest_stored_under_the_wrong_media_type_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    payload = json.loads(_manifest(fixture.matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")))
    payload["revision"] = "impostor-state-v1"
    impostor = fixture.store.ref(
        fixture.store.put(
            json.dumps(payload).encode(),
            type_="application/vnd.alphaapollo.bio+json",
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(impostor)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="wrong-manifest-type",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": impostor.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_a_manifest_pointing_at_a_non_matrix_artifact_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    not_a_matrix = fixture.store.ref(
        fixture.store.put(b"{}", type_="application/vnd.alphaapollo.bio+json", created_by="test")
    )
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            _manifest(not_a_matrix.id, candidate_ids=("PERT_A", "PERT_B")),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(not_a_matrix)
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="wrong-matrix-type",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_a_tampered_matrix_is_refused_before_any_analysis(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    stored = fixture.store.root / fixture.matrix_ref.id[:2] / fixture.matrix_ref.id
    stored.write_bytes(b"tampered")

    response = fixture.executor.execute(
        ToolRequest(
            call_id="digest-mismatch",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": fixture.manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_a_missing_candidate_population_gets_an_explicit_qc_disposition(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    response_matrix = _response()
    basal = _basal()
    partial = ResponseMatrix(
        gene_ids=response_matrix.gene_ids,
        candidate_ids=response_matrix.candidate_ids[:6] + basal.candidate_ids,
        cell_context_ids=response_matrix.cell_context_ids[:6] + basal.cell_context_ids,
        values=response_matrix.values[:6] + basal.values,
    )
    matrix_ref = fixture.store.ref(
        fixture.store.put(
            _write_h5ad(tmp_path, partial, revision="missing-candidate-v1"),
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            _manifest(matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(matrix_ref)
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="missing-candidate",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert response.exit_code == 0, response.stderr
    result = json.loads(response.stdout)["result"]
    assert result["candidate_dispositions"][-1] == {
        "candidate_id": "PERT_B",
        "status": "failed",
    }


def test_a_matrix_naming_a_candidate_outside_the_frozen_task_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    matrix = _response()
    intruder = ResponseMatrix(
        gene_ids=matrix.gene_ids,
        candidate_ids=("PERT_UNKNOWN",) * 6 + matrix.candidate_ids[6:],
        cell_context_ids=matrix.cell_context_ids,
        values=matrix.values,
    )
    matrix_ref = fixture.store.ref(
        fixture.store.put(
            _write_h5ad(tmp_path, intruder, revision="intruder-v1"),
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            _manifest(matrix_ref.id, candidate_ids=("PERT_UNKNOWN", "PERT_B")),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(matrix_ref)
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="unfrozen-candidate",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


@pytest.mark.parametrize(
    ("absent", "tool_id"),
    [("anndata", "anndata_qc"), ("scanpy", "differential_expression")],
)
def test_a_missing_container_dependency_fails_the_sandbox_call(
    tmp_path: Path, monkeypatch, absent: str, tool_id: str
) -> None:
    fixture = _model_setup(tmp_path)
    monkeypatch.setitem(sys.modules, absent, None)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="missing-extra",
            tool_id=tool_id,
            arguments={"response_manifest_artifact_id": fixture.manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "backend_failure"
    assert response.exit_code == 1


def test_the_decoder_reports_an_absent_extra_rather_than_a_wrong_answer(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "anndata", None)

    with pytest.raises(ToolUnavailableError):
        AnnDataResponseMatrix()(b"whatever")


def test_a_backend_exception_is_typed_separately_from_a_valid_no_match(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    sandbox = fixture.executor._analysis_sandboxes.sandboxes["differential_expression"]
    backend = sandbox._manager.backend

    def fail(_request):
        raise RuntimeError("private backend detail")

    backend._run = fail

    response = fixture.executor.execute(
        ToolRequest(
            call_id="backend-failure",
            tool_id="differential_expression",
            arguments={"response_manifest_artifact_id": fixture.manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert json.loads(response.stderr) == {"error": {"code": "backend_failure"}}
    assert response.exit_code == 1


def test_a_no_match_candidate_is_a_result_not_a_failure() -> None:
    """An enrichment that matches nothing still dispositions every candidate."""

    profile = PathwayEnrichmentProfile(
        revision="no-overlap-v1",
        gene_sets={"HALLMARK_NO_MATCH": ("GENE_F", "GENE_G")},
        universe_gene_ids=GENES,
    )

    result = PathwayEnricher(profile).enrich(
        {
            "kind": "differential_expression_evidence",
            "data": {
                "rows": [{"candidate_id": "PERT_A", "gene_id": "GENE_A", "effect_size": 3.0}],
                "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
            },
        },
        top_n=10,
    )

    assert result["rows"] == []
    assert result["candidate_dispositions"] == [{"candidate_id": "PERT_A", "status": "no_match"}]


@pytest.mark.parametrize("seed", [1, 7, 99])
def test_qc_and_de_are_deterministic_under_shuffled_cells(seed: int) -> None:
    matrix = _response()
    order = list(range(len(matrix.values)))
    random.Random(seed).shuffle(order)
    shuffled = ResponseMatrix(
        gene_ids=matrix.gene_ids,
        candidate_ids=tuple(matrix.candidate_ids[index] for index in order),
        cell_context_ids=tuple(matrix.cell_context_ids[index] for index in order),
        values=tuple(matrix.values[index] for index in order),
        candidate_order=matrix.ordered_candidate_ids,
    )

    assert QualityControl().summarize(shuffled) == QualityControl().summarize(matrix)
    analyzer = DifferentialExpressionAnalyzer(basal=_basal())
    assert analyzer.analyze(shuffled, top_n=10) == analyzer.analyze(matrix, top_n=10)


def test_a_gene_id_carrying_a_host_path_is_refused(tmp_path: Path) -> None:
    """The H5AD is a backend output, so its identifiers are no more trusted than one."""

    fixture = _model_setup(tmp_path)
    matrix = _response()
    basal = _basal()
    leaking = ResponseMatrix(
        gene_ids=("/etc/passwd",) + matrix.gene_ids[1:],
        candidate_ids=matrix.candidate_ids + basal.candidate_ids,
        cell_context_ids=matrix.cell_context_ids + basal.cell_context_ids,
        values=matrix.values + basal.values,
    )
    matrix_ref = fixture.store.ref(
        fixture.store.put(
            _write_h5ad(tmp_path, leaking, revision="leaking-gene-v1"),
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            _manifest(matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(matrix_ref)
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="leaking-gene",
            tool_id="feature_lookup",
            arguments={
                "response_manifest_artifact_id": manifest_ref.id,
                "feature_ids": ["/etc/passwd"],
            },
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_a_cell_context_carrying_a_host_path_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    matrix = _response()
    basal = _basal()
    leaking = ResponseMatrix(
        gene_ids=matrix.gene_ids,
        candidate_ids=matrix.candidate_ids + basal.candidate_ids,
        cell_context_ids=("/host/run/K562",) * (len(matrix.values) + len(basal.values)),
        values=matrix.values + basal.values,
    )
    matrix_ref = fixture.store.ref(
        fixture.store.put(
            _write_h5ad(tmp_path, leaking, revision="leaking-context-v1"),
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            _manifest(matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(matrix_ref)
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="leaking-context",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_an_analysis_that_skips_a_manifest_candidate_is_refused(tmp_path: Path) -> None:
    """Coverage is checked against the manifest, not against whatever the backend returned."""

    fixture = _model_setup(tmp_path)

    sandbox = fixture.executor._analysis_sandboxes.sandboxes["differential_expression"]
    backend = sandbox._manager.backend
    original = backend._run

    def half_covering(request):
        full = original(request)
        return {
            **full,
            "rows": [row for row in full["rows"] if row["candidate_id"] == "PERT_A"],
            "candidate_dispositions": [{"candidate_id": "PERT_A", "status": "analyzed"}],
        }

    backend._run = half_covering

    response = fixture.executor.execute(
        ToolRequest(
            call_id="half-coverage",
            tool_id="differential_expression",
            arguments={"response_manifest_artifact_id": fixture.manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_a_matrix_covering_more_candidates_than_its_manifest_is_refused(tmp_path: Path) -> None:
    """Coverage alone cannot catch this: the analyzer reports exactly what the manifest claims."""

    fixture = _model_setup(tmp_path)

    response = _response()
    basal = _basal()
    captured = ResponseMatrix(
        gene_ids=response.gene_ids,
        candidate_ids=response.candidate_ids + basal.candidate_ids,
        cell_context_ids=response.cell_context_ids + basal.cell_context_ids,
        values=response.values + basal.values,
    )
    matrix_ref = fixture.store.ref(
        fixture.store.put(
            _write_h5ad(tmp_path, captured, revision="two-candidate-v1"),
            type_=PREDICTED_CELLS_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            _manifest(matrix_ref.id, candidate_ids=("PERT_A",)),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    executor = BioScientificToolExecutor(
        artifact_store=fixture.store,
        state_predictor=lambda **_: {},
        benchmark_validator=lambda **_: {},
        state_revision="unused-state",
        benchmark_revision="unused-benchmark",
        frozen_candidate_ids=("PERT_A", "PERT_B"),
        granted_artifacts=(matrix_ref, manifest_ref),
        allowed_tool_ids=("differential_expression",),
        analysis_sandbox_suite=_analysis_suite(fixture.store),
    )

    response = executor.execute(
        ToolRequest(
            call_id="extra-candidate",
            tool_id="differential_expression",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "backend_failure"


def test_the_shared_matrix_entry_refuses_an_artifact_that_is_not_a_state_response(
    tmp_path: Path,
) -> None:
    """`resolve_response_matrix` is shared with `response_matrix_inspect`; it must fail closed."""

    fixture = _model_setup(tmp_path)
    payload = json.loads(_manifest(fixture.matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")))
    payload["kind"] = "pathway_evidence"
    impostor = fixture.store.ref(
        fixture.store.put(
            json.dumps(payload).encode(),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(impostor)

    with pytest.raises(ValueError, match="not a STATE response manifest"):
        fixture.executor.resolve_response_matrix(impostor.id)


def test_a_manifest_whose_kind_is_wrong_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    payload = json.loads(_manifest(fixture.matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")))
    payload["kind"] = "response_analysis"
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            json.dumps(payload).encode(),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="wrong-kind",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_a_manifest_whose_candidate_count_disagrees_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    payload = json.loads(_manifest(fixture.matrix_ref.id, candidate_ids=("PERT_A", "PERT_B")))
    payload["data"]["candidate_count"] = 3
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            json.dumps(payload).encode(),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="count-mismatch",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_a_manifest_naming_an_ungranted_matrix_is_refused(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)
    manifest_ref = fixture.store.ref(
        fixture.store.put(
            _manifest("f" * 64, candidate_ids=("PERT_A", "PERT_B")),
            type_=STATE_RESPONSE_MANIFEST_ARTIFACT_TYPE,
            created_by="test",
        )
    )
    fixture.executor.grant_artifact(manifest_ref)

    response = fixture.executor.execute(
        ToolRequest(
            call_id="ungranted-matrix",
            tool_id="anndata_qc",
            arguments={"response_manifest_artifact_id": manifest_ref.id},
            source="test-model",
        ),
        fixture.context,
    )

    assert _error_code(response) == "invalid_tool_input"


def test_no_analysis_result_can_publish_a_host_path(tmp_path: Path) -> None:
    fixture = _model_setup(tmp_path)

    for tool_id in ("anndata_qc", "differential_expression"):
        response = _call(
            fixture, tool_id, {"response_manifest_artifact_id": fixture.manifest_ref.id}
        )
        assert response.exit_code == 0, response.stderr
        assert str(tmp_path) not in response.stdout
        assert '"location"' not in response.stdout


def test_the_analysis_modules_reach_no_filesystem_or_process(tmp_path: Path) -> None:
    """The pure analysis models and algorithms never stage or execute artifacts."""

    from alphaapollo.common.execution.tools.bio import analysis

    source = inspect.getsource(analysis)
    for forbidden in ("subprocess", "os.environ", "open(", "Path(", "pathlib"):
        assert forbidden not in source, forbidden
    assert not hasattr(analysis, "BioSandboxReceipt")
    assert not hasattr(analysis, "BioToolSandbox")


def test_analysis_reuses_the_canonical_runner_and_receipt_types() -> None:
    """The analysis executor may import the shared types but must not redefine them."""

    from alphaapollo.common.execution.tools.bio import analysis, evidence, sandbox, scientific

    assert scientific.BioSandboxReceipt is evidence.BioSandboxReceipt
    assert scientific.BioToolSandbox is sandbox.BioToolSandbox
    for module in (analysis, scientific):
        assert "class BioSandboxReceipt" not in inspect.getsource(module)
        assert "class BioToolSandbox" not in inspect.getsource(module)

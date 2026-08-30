"""RDKit chemistry evidence and fixed-operation contract tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("rdkit")

from alphaapollo.common.execution import (  # noqa: E402
    ArtifactStore,
    ExecutionContext,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.bio import BioScientificToolExecutor  # noqa: E402
from alphaapollo.common.execution.tools.bio.chemistry import (  # noqa: E402
    ChemistryCatalog,
    CompoundProfileResult,
    CompoundRecord,
    CompoundSimilarityResult,
    validate_structure_svg,
)


class FakeChemistrySuite:
    def __init__(self, store: ArtifactStore) -> None:
        self.catalog_artifact = store.ref(
            store.put(b"{}", type_="application/json", created_by="test-catalog")
        )
        self.evidence_artifact = store.ref(
            store.put(b"{}", type_="application/json", created_by="test-evidence")
        )

    def execute(
        self, *, tool_id: str, request: ToolRequest, context: ExecutionContext
    ) -> ToolResponse:
        del context
        result = _catalog().profile(request.arguments["candidate_ids"])
        digest = f"sha256:{'a' * 64}"
        return ToolResponse(
            call_id=request.call_id,
            tool_id=tool_id,
            stdout=json.dumps(
                {
                    "result": result,
                    "sandbox_receipt": {
                        "image_digest": digest,
                        "policy_digest": digest,
                        "request_digest": digest,
                        "output_digest": digest,
                        "exit_code": 0,
                        "timed_out": False,
                        "duration_ms": 1,
                        "cost_usd": None,
                        "cost_unavailable": True,
                    },
                    "evidence_artifact_id": self.evidence_artifact.id,
                }
            ),
            artifacts=(self.evidence_artifact,),
        )


def _catalog() -> ChemistryCatalog:
    # Public canonical structures for ethanol, propanol, and caffeine.
    return ChemistryCatalog(
        revision="constructed-public-structures-v1",
        records=(
            CompoundRecord("ethanol::1uM", "CCO"),
            CompoundRecord("propanol::1uM", "CCCO"),
            CompoundRecord("caffeine::1uM", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
            CompoundRecord("unknown::1uM", None),
        ),
    )


def test_profile_returns_bounded_descriptors_in_requested_order() -> None:
    result = CompoundProfileResult.model_validate_json(
        json.dumps(_catalog().profile(["caffeine::1uM", "unknown::1uM"]))
    )

    assert [row.candidate_id for row in result.rows] == [
        "caffeine::1uM",
        "unknown::1uM",
    ]
    assert result.rows[0].status == "resolved"
    assert result.rows[0].molecular_weight == pytest.approx(194.194, rel=1e-4)
    assert result.rows[0].molecular_formula == "C8H10N4O2"
    assert result.rows[0].structure_svg is not None
    assert "<svg" in result.rows[0].structure_svg
    assert "<script" not in result.rows[0].structure_svg.lower()
    assert result.rows[0].fingerprint_on_bits > 0
    assert result.rows[1].status == "missing_structure"
    assert result.rows[1].molecular_weight is None
    assert result.rows[1].molecular_formula is None
    assert result.rows[1].structure_svg is None


def test_similarity_uses_morgan_tanimoto_and_reports_missing_structures() -> None:
    result = CompoundSimilarityResult.model_validate_json(
        json.dumps(
            _catalog().similarity("ethanol::1uM", ["ethanol::1uM", "propanol::1uM", "unknown::1uM"])
        )
    )

    assert result.rows[0].tanimoto_similarity == 1.0
    assert 0.0 < result.rows[1].tanimoto_similarity < 1.0
    assert result.rows[2].status == "missing_structure"
    assert result.rows[2].tanimoto_similarity is None


def test_chemistry_catalog_refuses_unknown_and_duplicate_candidates() -> None:
    with pytest.raises(ValueError, match="outside the task catalog"):
        _catalog().profile(["not-granted"])
    with pytest.raises(ValueError, match="unique"):
        _catalog().profile(["ethanol::1uM", "ethanol::1uM"])


def test_invalid_smiles_is_an_explicit_disposition() -> None:
    catalog = ChemistryCatalog(
        revision="invalid-structure-test",
        records=(CompoundRecord("broken", "this is not smiles"),),
    )

    result = CompoundProfileResult.model_validate_json(json.dumps(catalog.profile(["broken"])))

    assert result.rows[0].status == "invalid_structure"


@pytest.mark.parametrize(
    "active_markup",
    (
        "<svg onload='alert(1)'></svg>",
        "<svg><foreignObject>active HTML</foreignObject></svg>",
        "<svg><image href='https://example.invalid/x'></image></svg>",
    ),
)
def test_structure_svg_rejects_active_or_external_markup(active_markup: str) -> None:
    with pytest.raises(ValueError, match="active or external"):
        validate_structure_svg(f"<?xml version='1.0'?>{active_markup}")


def test_scientific_executor_grants_chemistry_tools_only_for_frozen_candidates(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts")
    suite = FakeChemistrySuite(store)
    executor = BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=lambda **_: None,
        benchmark_validator=lambda **_: {},
        state_revision="unused",
        benchmark_revision="unused",
        frozen_candidate_ids=("ethanol::1uM", "caffeine::1uM"),
        allowed_tool_ids=("compound_profile",),
        chemistry_sandbox_suite=suite,  # type: ignore[arg-type]
    )
    context = ExecutionContext(session_id="chemistry-executor-test")

    accepted = executor.execute(
        ToolRequest(
            call_id="profile",
            tool_id="compound_profile",
            arguments={"candidate_ids": ["ethanol::1uM"]},
        ),
        context,
    )
    refused = executor.execute(
        ToolRequest(
            call_id="outside",
            tool_id="compound_profile",
            arguments={"candidate_ids": ["propanol::1uM"]},
        ),
        context,
    )

    assert accepted.exit_code == 0, accepted.stderr
    body: dict[str, Any] = json.loads(accepted.stdout)
    assert body["result"]["rows"][0]["candidate_id"] == "ethanol::1uM"
    assert body["result"]["sandbox_receipt"]["exit_code"] == 0
    assert json.loads(refused.stderr) == {"error": {"code": "invalid_tool_input"}}

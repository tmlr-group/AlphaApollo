"""Public chemistry has exact inputs and no evaluator dependency."""

import json

import pytest

from alphaapollo.domains.bio import ChemistryCatalog, CompoundRecord, chemistry_identity
from alphaapollo.domains.bio.execution import _ChemistryExecutor
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.domains.bio import run_chemistry

from ._tools import recipe, use_backend


def catalog():
    return ChemistryCatalog(
        revision="public-one",
        records=[
            CompoundRecord("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
            CompoundRecord("unknown", None),
        ],
    )


def test_public_chemistry_has_one_canonical_owner():
    from alphaapollo.domains.bio import chemistry

    assert chemistry.ChemistryCatalog is ChemistryCatalog
    assert ChemistryCatalog.__module__ == "alphaapollo.domains.bio.chemistry"


def test_ordinary_tool_call_and_observed_result_reach_existing_workflow(tmp_path, monkeypatch):
    seen = []

    def profile(self, ids):
        seen.append((self.to_payload(), ids))
        return {
            "catalog_revision": self.revision,
            "rows": [{"observed": "bounded public fixture", "structure_svg": "<svg/>"}],
        }

    monkeypatch.setattr(ChemistryCatalog, "profile", profile)
    data = catalog()
    backend = use_backend(monkeypatch, [("compound_profile", {"candidate_ids": ["caffeine"]})])
    results = run_chemistry(
        recipe(tmp_path, chemistry_identity(data), ("compound_profile",)),
        task_id="chemistry",
        instruction="Inspect the supplied compound.",
        catalog=data,
    )
    assert results[0].status == "completed" and backend.closed == 1
    assert seen == [(data.to_payload(), ["caffeine"])]
    assert any(
        m.get("tool_call_id") == "domain-0" and "bounded public fixture" in m["content"]
        for m in backend.requests[1].messages
    )


def test_executor_copies_catalog_and_identity_refuses_substituted_records(tmp_path):
    data = catalog()
    executor = _ChemistryExecutor(data)
    old = chemistry_identity(data)
    data.revision = "changed"
    assert executor.chemistry.revision == "public-one"
    with pytest.raises(ConfigError, match="identity"):
        run_chemistry(
            recipe(tmp_path, old, ("compound_profile",)),
            task_id="task",
            instruction="Inspect",
            catalog=data,
        )


def test_real_rdkit_public_profile_retains_missing_structure(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    data = catalog()
    backend = use_backend(
        monkeypatch, [("compound_profile", {"candidate_ids": ["caffeine", "unknown"]})]
    )
    result = run_chemistry(
        recipe(tmp_path, chemistry_identity(data), ("compound_profile",)),
        task_id="chemistry",
        instruction="Inspect caffeine and unknown.",
        catalog=data,
    )
    assert result[0].status == "completed"
    trajectory = json.loads((tmp_path / "output/trajectories.jsonl").read_text())
    encoded = json.dumps(trajectory)
    assert "C8H10N4O2" in encoded and "missing_structure" in encoded
    row = data.profile(["caffeine"])["rows"][0]
    assert row["molecular_weight"] == pytest.approx(194.194, rel=1e-4)
    assert backend.closed == 1
    assert row["structure_svg"].startswith("<?xml")
    observed = [m["content"] for m in backend.requests[1].messages if m.get("tool_call_id")]
    assert len(observed) == 1 and "C8H10N4O2" in observed[0]
    assert "missing_structure" in observed[0]
    assert "observation_too_large" not in observed[0]
    assert "structure_svg" not in observed[0]
    from alphaapollo.tool_execution.environments.default.projection import (
        MAX_OBSERVATION_STREAM_BYTES,
    )

    record = trajectory["turns"][0]["environment_transition"]["metadata"]["tool_record"]
    assert len(record["stdout"].encode()) <= MAX_OBSERVATION_STREAM_BYTES

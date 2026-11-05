"""Phase-A grants are opt-in, closed, immutable, and content-addressed."""

import json

import pytest

from examples.bio.tool_bundle_config import ToolBundleConfig, load_tool_bundle, resolve_tool_bundle


def config_payload():
    return {
        "task_id": "captured-task",
        "input_origin": "constructed",
        "candidate_ids": ["STAT1", "IRF1"],
        "requested_tool_ids": ["bio_retrieve"],
        "retrieval": {
            "image": "localhost/retrieval@sha256:" + "a" * 64,
            "snapshot": {"path": "/private/snapshot.jsonl", "digest": "sha256:" + "b" * 64},
            "provider": "constructed-fixture",
            "snapshot_revision": "constructed-snapshot-v1",
            "query_digest": "sha256:" + "c" * 64,
            "record_count": 6,
        },
    }


def resolve(raw):
    return resolve_tool_bundle(ToolBundleConfig.model_validate_json(json.dumps(raw)))


def test_load_resolves_one_immutable_grant_set(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps(config_payload()))
    bundle = load_tool_bundle(path)
    assert bundle.effective_tool_ids == ("bio_retrieve",)
    with pytest.raises(ValueError):
        bundle.config.retrieval.record_count = 0
    with pytest.raises(ValueError):
        bundle.effective_tool_ids = ("state_predict",)


@pytest.mark.parametrize(
    "change",
    [
        {"effective_tool_ids": ["bio_retrieve"]},
        {"requested_tool_ids": ["state_predict"]},
        {"requested_tool_ids": ["bio_retrieve", "bio_retrieve"]},
        {"requested_tool_ids": []},
        {"candidate_ids": ["STAT1", "STAT1"]},
        {"candidate_ids": [" "]},
        {"retrieval": None},
        {"max_tool_calls": True},
        {"max_steps": 0},
        {"tool_timeout_s": -1},
    ],
)
def test_invalid_or_duplicate_authorities_fail(change):
    with pytest.raises(ValueError):
        resolve(config_payload() | change)


def test_private_path_does_not_enter_public_identity():
    raw = config_payload()
    first = resolve(raw)
    raw["retrieval"]["snapshot"]["path"] = "/different/location"
    second = resolve(raw)
    assert first.config_digest == second.config_digest
    assert "/private" not in json.dumps(first.public_projection())
    raw["retrieval"]["snapshot"]["digest"] = "sha256:" + "d" * 64
    assert resolve(raw).config_digest != first.config_digest


def test_direct_resolved_construction_cannot_override_grants():
    from examples.bio.tool_bundle_config import ResolvedToolBundle

    bundle = resolve(config_payload())
    with pytest.raises(ValueError, match="canonical resolution"):
        ResolvedToolBundle(config=bundle.config, effective_tool_ids=("state_predict",))


def test_pathway_requires_same_run_de_and_bound_reference():
    raw = config_payload()
    raw["requested_tool_ids"] = ["pathway_enrich", "bio_retrieve"]
    raw["foundation"] = {
        "image": "localhost/vc@sha256:" + "a" * 64,
        "response_manifest": {"path": "response.json", "digest": "sha256:" + "b" * 64},
        "response_matrix": {"path": "matrix.h5ad", "digest": "sha256:" + "f" * 64},
        "candidate_column": "candidate",
        "cell_context_column": "cell_type",
        "control_label": "control",
    }
    with pytest.raises(ValueError, match="requires differential_expression"):
        resolve(raw)
    raw["requested_tool_ids"].append("differential_expression")
    with pytest.raises(ValueError, match="pathway profile"):
        resolve(raw)
    raw["foundation"]["pathway_profile"] = {"path": "sets.json", "digest": "sha256:" + "e" * 64}
    assert resolve(raw).effective_tool_ids == (
        "differential_expression",
        "pathway_enrich",
        "bio_retrieve",
    )

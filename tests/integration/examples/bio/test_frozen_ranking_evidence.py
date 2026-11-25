"""Validate data relationships independently of the bound artifact bytes."""

import json

import numpy as np
import pytest

from examples.bio.frozen_ranking.config import FrozenRankingConfig, sha256
from examples.bio.frozen_ranking.evidence import prepare

from .test_frozen_ranking import settings as settings


def _replace_arrays(path, **changes):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {**archive, **changes}
    np.savez(path, **arrays)


def _rebind_manifest(root, settings, update):
    path = root / settings["training_manifest"]["path"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    update(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    settings["training_manifest"]["sha256"] = sha256(path)


def _rebind_mapper(root, settings, **changes):
    artifact = settings["splits"]["split-1"]["mapper"]
    path = root / artifact["path"]
    _replace_arrays(path, **changes)
    artifact["sha256"] = sha256(path)
    return artifact["sha256"]


def test_feature_axis_mismatch_fails_with_valid_digests(tmp_path, settings):
    source = tmp_path / settings["evidence"]["path"]
    first = np.arange(502, dtype=float)
    _replace_arrays(
        source,
        state_features=np.column_stack((first[::-1], first)),
        state_feature_ids=["FEATURE_B", "FEATURE_A"],
    )
    settings["evidence"]["sha256"] = sha256(source)
    mapper_digest = _rebind_mapper(
        tmp_path,
        settings,
        state_coefficients=np.tile([1.0, 0.0], (50, 1)),
        state_feature_ids=["FEATURE_A", "FEATURE_B"],
    )

    def update(manifest):
        manifest["source_sha256"] = settings["evidence"]["sha256"]
        manifest["splits"]["1"]["heads_sha256"] = mapper_digest

    _rebind_manifest(tmp_path, settings, update)
    with pytest.raises(ValueError, match="state feature IDs differ"):
        prepare(FrozenRankingConfig.model_validate(settings), tmp_path)


@pytest.mark.parametrize("fit_id", ["G000", "unlisted-fixture"])
def test_mapper_fitted_candidates_must_belong_to_train(tmp_path, settings, fit_id):
    digest = _rebind_mapper(tmp_path, settings, state_train_candidate_ids=[fit_id])

    def update(manifest):
        manifest["splits"]["1"]["heads_sha256"] = digest

    _rebind_manifest(tmp_path, settings, update)
    with pytest.raises(ValueError, match="outside official TRAIN"):
        prepare(FrozenRankingConfig.model_validate(settings), tmp_path)


def test_candidate_index_must_cover_official_test_membership(tmp_path, settings):
    artifact = settings["splits"]["split-1"]["candidate_index"]
    path = tmp_path / artifact["path"]
    packet = json.loads(path.read_text(encoding="utf-8"))
    packet["candidate_ids"][0] = "unlisted-fixture"
    path.write_text(json.dumps(packet), encoding="utf-8")
    artifact["sha256"] = sha256(path)

    with pytest.raises(ValueError, match="does not match official TEST membership"):
        prepare(FrozenRankingConfig.model_validate(settings), tmp_path)

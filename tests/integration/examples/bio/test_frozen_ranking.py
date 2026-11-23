import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alphadiana.scorer.bio import metrics

from examples.bio.frozen_ranking.config import SPLITS, FrozenRankingConfig, sha256
from examples.bio.frozen_ranking.evidence import prepare
from examples.bio.frozen_ranking.grading import grade
from examples.bio.frozen_ranking.runtime import METHOD, write_json


def _artifact(path):
    return {"path": path.name, "sha256": sha256(path)}


@pytest.fixture
def settings(tmp_path):
    ids = [f"G{i:03}" for i in range(502)]
    hallmarks = [f"HALLMARK_{i:02}" for i in range(50)]
    row = np.arange(len(ids), dtype=float)
    state_mask = row > 0
    source = tmp_path / "source.npz"
    np.savez(
        source,
        genes=ids,
        state_features=np.where(state_mask, row, np.nan)[:, None],
        state_available=state_mask,
        database_features=-row[:, None],
        database_available=np.ones(len(ids), dtype=bool),
    )
    splits, bindings = {}, {}
    for number in (1, 2, 3):
        index = tmp_path / f"index-{number}.json"
        write_json(index, {"split": number, "candidate_ids": ids, "hallmarks": hallmarks})
        mapper = tmp_path / f"mapper-{number}.npz"
        heads = {}
        if number == 2:
            heads = {
                "database_coefficients": np.ones((len(hallmarks), 1)),
                "database_intercept": np.zeros(len(hallmarks)),
            }
        np.savez(
            mapper,
            hallmarks=hallmarks,
            state_coefficients=np.ones((len(hallmarks), 1)),
            state_intercept=np.zeros(len(hallmarks)),
            **heads,
        )
        splits[f"split-{number}"] = {
            "candidate_index": _artifact(index),
            "mapper": _artifact(mapper),
            "database_weight": 0.1 if number == 2 else 0,
        }
        bindings[str(number)] = {"split": number, "heads_sha256": sha256(mapper)}

    manifest = tmp_path / "train.json"
    write_json(
        manifest,
        {
            "test_outcomes_read": False,
            "source_sha256": sha256(source),
            "splits": bindings,
        },
    )
    return {
        "evidence": _artifact(source),
        "training_manifest": _artifact(manifest),
        "splits": splits,
        "output_directory": "./out",
        "evaluation": {"effects": {"path": "unopened.parquet", "sha256": "a" * 64}},
    }


def test_database_weight_respects_missing_state_and_zero_weight(tmp_path, settings):
    config = FrozenRankingConfig.model_validate(settings)
    banks = prepare(config, tmp_path)
    assert config.evo2_enabled is False
    assert banks["split-1"].database is None
    np.testing.assert_array_equal(banks["split-1"].ranking(0), banks["split-1"].state[:, 0])
    complement = banks["split-2"]
    result = complement.ranking(0)
    assert result[0] == -2.0
    assert result[-1] == pytest.approx(1 + 0.1 * (1 / 502 - 0.5))
    assert result[1] > complement.state[1, 0]


def test_wrong_split_mapper_fails_before_run(tmp_path, settings):
    settings["splits"]["split-1"]["mapper"] = settings["splits"]["split-2"]["mapper"]
    with pytest.raises(ValueError, match="split-1 STATE mapper"):
        prepare(FrozenRankingConfig.model_validate(settings), tmp_path)


def test_train_manifest_verifies_files_without_inline_digests(tmp_path, settings):
    del settings["evidence"]["sha256"]
    for entry in settings["splits"].values():
        del entry["mapper"]["sha256"]
    config = FrozenRankingConfig.model_validate(settings)
    assert set(prepare(config, tmp_path)) == set(SPLITS)

    mapper = tmp_path / config.splits["split-1"].mapper.path
    with mapper.open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="artifact SHA-256 mismatch: .*mapper-1.npz"):
        prepare(config, tmp_path)


def test_grade_checks_seal_before_reading_labels(tmp_path, settings):
    config = FrozenRankingConfig.model_validate(settings)
    out = tmp_path / "out"
    out.mkdir()
    resolved = out / "resolved-config.json"
    write_json(resolved, config.model_dump(mode="json"))
    seal = out / "prediction-seal.json"
    write_json(
        seal,
        {
            "schema_version": 1,
            "pi_version": "1.5.0",
            "config_sha256": sha256(resolved),
            "splits": {"split-1": {}},
        },
    )
    with pytest.raises(ValueError, match="complete seal"):
        grade(config, tmp_path, out)
    assert not (out / "diana-results.json").exists()


def test_grade_reports_installed_scorer_without_config_pin(tmp_path, settings):
    index = json.loads((tmp_path / "index-1.json").read_text())
    ids, hallmarks = index["candidate_ids"], index["hallmarks"]
    scores = np.repeat(np.arange(len(ids))[:, None], len(hallmarks), axis=1)
    effects = tmp_path / "effects.parquet"
    pd.DataFrame(
        {
            "pert": np.repeat(ids, len(hallmarks)),
            "pheno": np.tile(hallmarks, len(ids)),
            "mean_diff": scores.ravel(),
            **dict.fromkeys(SPLITS, "test"),
        }
    ).to_parquet(effects)
    settings["evaluation"]["effects"] = _artifact(effects)
    config = FrozenRankingConfig.model_validate(settings)
    out = tmp_path / "out"
    out.mkdir()
    resolved = out / "resolved-config.json"
    write_json(resolved, config.model_dump(mode="json"))
    splits = {}
    for split in SPLITS:
        result = out / f"{split}-predictions.npz"
        np.savez(result, ids=ids, hallmarks=hallmarks, state_refit=scores, **{METHOD: -scores})
        splits[split] = {"sha256": sha256(result), "methods": [METHOD, "state_refit"]}
    write_json(
        out / "prediction-seal.json",
        {
            "schema_version": 1,
            "pi_version": "1.5.0",
            "config_sha256": sha256(resolved),
            "splits": splits,
        },
    )

    report, _ = grade(config, tmp_path, out)
    data = json.loads(report.read_text())
    assert data["scorer"] == {
        "package": "alphadiana",
        "version": version("alphadiana"),
        "sha256": sha256(Path(metrics.__file__)),
    }
    assert len(data["tasks"]) == 300
    assert data["summary"]["all"]["state_refit"]["recall_at_budget"] == 1
    assert data["summary"]["all"][METHOD]["recall_at_budget"] == 0
    assert data["summary"]["all"]["state_refit"]["recall_at_fdr"] == 1
    assert data["summary"]["all"][METHOD]["recall_at_fdr"] == 0

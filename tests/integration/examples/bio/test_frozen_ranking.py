import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alphadiana.scorer.bio import metrics, models

from examples.bio.frozen_ranking import grading
from examples.bio.frozen_ranking.config import SPLITS, FrozenRankingConfig, sha256
from examples.bio.frozen_ranking.evidence import prepare
from examples.bio.frozen_ranking.runtime import LEGACY_METHOD, METHOD, write_json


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
        state_feature_ids=["state-fixture"],
        state_features=np.where(state_mask, row, np.nan)[:, None],
        state_available=state_mask,
        database_feature_ids=["database-fixture"],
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
                "database_feature_ids": ["database-fixture"],
                "database_train_candidate_ids": ["train-fixture"],
                "database_coefficients": np.ones((len(hallmarks), 1)),
                "database_intercept": np.zeros(len(hallmarks)),
            }
        np.savez(
            mapper,
            hallmarks=hallmarks,
            state_feature_ids=["state-fixture"],
            state_train_candidate_ids=["train-fixture"],
            state_coefficients=np.ones((len(hallmarks), 1)),
            state_intercept=np.zeros(len(hallmarks)),
            **heads,
        )
        splits[f"split-{number}"] = {
            "candidate_index": _artifact(index),
            "mapper": _artifact(mapper),
            "database_weight": 0.1 if number == 2 else 0,
        }
        split_manifest = tmp_path / f"split-{number}.json"
        write_json(
            split_manifest,
            {
                "unit_id": f"replogle_k562_essential_full-seed{number}",
                "dataset_id": "replogle_k562_essential_full",
                "seed": number,
                "evidence_source": "official",
                "generator_revision": "fixture",
                "environment_digest": f"sha256:{'a' * 64}",
                "members": [
                    *({"perturbation": gene, "split": "test"} for gene in ids),
                    {"perturbation": "train-fixture", "split": "train"},
                    {"perturbation": "val-fixture", "split": "val"},
                ],
            },
        )
        bindings[str(number)] = {
            "split": number,
            "heads_sha256": sha256(mapper),
            "split_manifest": _artifact(split_manifest),
        }

    manifest = tmp_path / "train.json"
    write_json(
        manifest,
        {
            "schema_version": 2,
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
        "runtime": {
            "model": "test-provider/test-model",
            "pi_settings": "settings.json",
            "pi_models": "models.json",
        },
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
        grading.grade(config, tmp_path, out)
    assert not (out / "diana-results.json").exists()


def _seal(tmp_path, config, ids, hallmarks, scores, *, schema=2, permute_first=False):
    out = tmp_path / "out"
    out.mkdir()
    resolved = out / "resolved-config.json"
    if schema == 1:
        method = LEGACY_METHOD
        sealed = config.model_dump(mode="json")
    else:
        method = METHOD
        sealed = {
            **config.model_dump(mode="json", exclude={"evaluation"}),
            "scoring_protocol": config.scoring_protocol.model_dump(mode="json"),
        }
    write_json(resolved, sealed)
    splits = {}
    for split in SPLITS:
        result = out / f"{split}-predictions.npz"
        np.savez(
            result,
            ids=ids[::-1] if split == SPLITS[0] and permute_first else ids,
            hallmarks=hallmarks,
            state_refit=scores,
            **{method: -scores},
        )
        splits[split] = {"sha256": sha256(result), "methods": [method, "state_refit"]}
    write_json(
        out / "prediction-seal.json",
        {
            "schema_version": schema,
            "run_id": "test-run",
            "pi_version": config.runtime.pi_version,
            "config_sha256": sha256(resolved),
            "pi_profile": {"provider": "test-provider", "model_id": "test-model"},
            "audit_directory": None,
            "splits": splits,
        },
    )
    return out, method


def _score_fixture(tmp_path):
    index = json.loads((tmp_path / "index-1.json").read_text())
    ids, hallmarks = index["candidate_ids"], index["hallmarks"]
    return ids, hallmarks, np.repeat(np.arange(len(ids))[:, None], len(hallmarks), axis=1)


def test_grade_rejects_permuted_candidate_axis_before_reading_labels(
    tmp_path, settings, monkeypatch
):
    config = FrozenRankingConfig.model_validate(settings)
    out, _ = _seal(tmp_path, config, *_score_fixture(tmp_path), permute_first=True)
    monkeypatch.setattr(grading, "_load_effects", lambda *_: pytest.fail("opened TEST effects"))
    with pytest.raises(ValueError, match="ordered candidate or Hallmark axis"):
        grading.grade(config, tmp_path, out)


@pytest.mark.parametrize("schema", [1, 2])
def test_grade_recovers_effects_binding_and_reports_applied_scorer(
    tmp_path, settings, monkeypatch, schema
):
    ids, hallmarks, scores = _score_fixture(tmp_path)
    prediction_config = FrozenRankingConfig.model_validate(settings)
    out, method = _seal(tmp_path, prediction_config, ids, hallmarks, scores, schema=schema)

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
    settings["evaluation"]["diana_results_dir"] = "./published"
    config = FrozenRankingConfig.model_validate(settings)
    report, export = grading.grade(config, tmp_path, out)
    data = json.loads(report.read_text())
    assert data["scorer"] == {
        "package": "alphadiana",
        "version": version("alphadiana"),
        "metrics_file": "metrics.py",
        "metrics_sha256": sha256(Path(metrics.__file__)),
        "submission_module_sha256": sha256(Path(models.__file__)),
        "hit_module_sha256": sha256(Path(grading.__file__)),
        "submission_validator": "alphadiana.scorer.bio.models.RankingSubmission.validate",
        "metric_entrypoint": "alphadiana.scorer.bio.metrics.evaluate_perturb_hd_details",
        "hit_construction": "examples.bio.frozen_ranking.grading._truth",
    }
    assert data["effects"]["sha256"] == settings["evaluation"]["effects"]["sha256"]
    assert data["pi"]["provider"] == "test-provider"
    assert data["pi"]["model_id"] == "test-model"
    assert data["pi"]["identity_observed"] is (schema == 2)
    assert len(data["tasks"]) == 300
    assert data["summary"]["all"]["state_refit"]["recall_at_budget"] == 1
    assert data["summary"]["all"][method]["recall_at_budget"] == 0
    assert data["summary"]["all"]["state_refit"]["recall_at_fdr"] == 1
    assert data["summary"]["all"][method]["recall_at_fdr"] == 0
    rows = [json.loads(line) for line in export.read_text().splitlines()]
    assert next(row for row in rows if row["agent_name"] == method)["metadata"]["pi"] == data["pi"]

    settings["evaluation"]["effects"]["sha256"] = "b" * 64
    monkeypatch.setattr(grading, "_load_effects", lambda *_: pytest.fail("opened TEST effects"))
    with pytest.raises(ValueError, match="differs from the existing Diana results"):
        grading.grade(FrozenRankingConfig.model_validate(settings), tmp_path, out)


@pytest.mark.parametrize("mode", ["--validate-config", "--predict-only"])
def test_public_cli_never_imports_grading_dependencies(tmp_path, settings, mode):
    launcher = tmp_path / "launcher.json"
    write_json(launcher, settings)
    script = """
import sys
from importlib.abc import MetaPathFinder
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

class BlockScorer(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {
            'examples.bio.frozen_ranking.grading',
            'alphadiana.scorer.bio.metrics',
            'pandas',
        }:
            raise AssertionError(f'public launch imported {fullname}')

sys.meta_path.insert(0, BlockScorer())
from examples.bio.frozen_ranking.__main__ import main

with patch('examples.bio.pi_profile.load_pi_profile', return_value=SimpleNamespace()), patch(
    'examples.bio.frozen_ranking.runtime.run', return_value=Path('prediction-seal.json')
) as run:
    main(sys.argv[1:])
    assert run.called == ('--predict-only' in sys.argv)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, "--config", str(launcher), mode],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_full_run_seals_the_unchanged_resolved_configuration(settings):
    config = FrozenRankingConfig.model_validate(settings)
    assert config.subset is None
    assert config.selected_splits == SPLITS
    assert list(config.sealed()) == [
        "version",
        "workflow",
        "dataset",
        "membership_source",
        "evidence",
        "training_manifest",
        "evo2_enabled",
        "splits",
        "runtime",
        "output_directory",
        "scoring_protocol",
    ]


@pytest.mark.parametrize(
    "subset",
    [
        {"splits": ["split-4"]},
        {"splits": []},
        {"splits": ["split-1", "split-1"]},
        {"max_hallmarks": 0},
        {"max_hallmarks": 51},
        {"hallmarks": []},
        {"hallmarks": ["HALLMARK_01", "HALLMARK_01"]},
        {"hallmarks": ["apoptosis"]},
        {"hallmarks": ["HALLMARK_01"], "max_hallmarks": 1},
        {"episodes": 1},
    ],
)
def test_invalid_subset_is_rejected(settings, subset):
    with pytest.raises(ValueError, match="subset"):
        FrozenRankingConfig.model_validate({**settings, "subset": subset})


def test_subset_must_name_bound_splits_and_hallmarks(tmp_path, settings):
    with pytest.raises(ValueError, match="splits must bind split-1, split-2 and split-3"):
        FrozenRankingConfig.model_validate(
            {**settings, "splits": {"split-1": settings["splits"]["split-1"]}}
        )
    with pytest.raises(ValueError, match="must bind every subset split"):
        FrozenRankingConfig.model_validate(
            {
                **settings,
                "splits": {"split-1": settings["splits"]["split-1"]},
                "subset": {"splits": ["split-2"]},
            }
        )
    # The fixture's TRAIN manifest binds all three splits, not only the configured one.
    with pytest.raises(ValueError, match="exactly the configured splits"):
        prepare(
            FrozenRankingConfig.model_validate(
                {
                    **settings,
                    "splits": {"split-1": settings["splits"]["split-1"]},
                    "subset": {"splits": ["split-1"]},
                }
            ),
            tmp_path,
        )
    unknown = FrozenRankingConfig.model_validate(
        {**settings, "subset": {"hallmarks": ["HALLMARK_99"]}}
    )
    with pytest.raises(ValueError, match="split-1 has no Hallmark named HALLMARK_99"):
        prepare(unknown, tmp_path)


def _run_with_stub_episodes(tmp_path, config, monkeypatch):
    from types import SimpleNamespace

    from alphaapollo.reasoning.agents.external.agents import pi
    from examples.bio.frozen_ranking import runtime

    episodes = []

    def episode(_config, _output, bank, column, *_):
        episodes.append(runtime.task_id(bank.split, bank.hallmarks[column]))
        return bank.ranking(column)

    monkeypatch.setattr(pi, "probe_pi_cli_version", lambda: "1.5.0")
    monkeypatch.setattr(runtime, "run_episode", episode)
    profile = SimpleNamespace(
        stage=lambda path: path,
        provenance={"provider": "test-provider", "model_id": "test-model"},
    )
    seal = runtime.run(config, tmp_path / "out", prepare(config, tmp_path), profile, {})
    return sorted(episodes), json.loads(seal.read_text())


def test_full_run_still_schedules_every_task(tmp_path, settings, monkeypatch):
    settings["runtime"]["audit"] = False
    config = FrozenRankingConfig.model_validate(settings)
    episodes, seal = _run_with_stub_episodes(tmp_path, config, monkeypatch)
    assert len(episodes) == 150
    assert set(seal["splits"]) == set(SPLITS)
    assert "subset" not in seal
    assert not seal["run_id"].startswith("bio-k562-subset-")
    assert "subset" not in json.loads((tmp_path / "out" / "resolved-config.json").read_text())


def test_subset_runs_seals_and_grades_only_the_selected_episodes(tmp_path, settings, monkeypatch):
    settings["runtime"]["audit"] = False
    full = prepare(FrozenRankingConfig.model_validate(settings), tmp_path)
    subset = {"splits": ["split-2"], "hallmarks": ["HALLMARK_07", "HALLMARK_03"]}
    config = FrozenRankingConfig.model_validate({**settings, "subset": subset})
    (bank,) = prepare(config, tmp_path).values()
    assert bank.split == "split-2"
    assert bank.hallmarks == ("HALLMARK_03", "HALLMARK_07")
    np.testing.assert_array_equal(bank.state, full["split-2"].state[:, [3, 7]])
    np.testing.assert_array_equal(bank.database, full["split-2"].database[:, [3, 7]])
    np.testing.assert_array_equal(bank.ranking(1), full["split-2"].ranking(7))

    episodes, seal = _run_with_stub_episodes(tmp_path, config, monkeypatch)
    assert episodes == ["k562-split-2-HALLMARK_03", "k562-split-2-HALLMARK_07"]
    assert seal["run_id"].startswith("bio-k562-subset-")
    assert set(seal["splits"]) == {"split-2"}
    assert seal["subset"] == {
        "hallmarks": {"split-2": ["HALLMARK_03", "HALLMARK_07"]},
        "episodes": 2,
    }
    out = tmp_path / "out"
    resolved = json.loads((out / "resolved-config.json").read_text())
    assert resolved["subset"] == {**subset, "max_hallmarks": None}
    assert not (out / "split-1-predictions.npz").exists()
    with np.load(out / "split-2-predictions.npz") as predictions:
        assert predictions["hallmarks"].tolist() == ["HALLMARK_03", "HALLMARK_07"]
        assert predictions[METHOD].shape == (502, 2)

    ids, hallmarks, scores = _score_fixture(tmp_path)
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
    for mismatch in (None, {"splits": ["split-2"], "max_hallmarks": 2}):
        with pytest.raises(ValueError, match="same subset as the sealed predictions"):
            grading.grade(
                FrozenRankingConfig.model_validate({**settings, "subset": mismatch}), tmp_path, out
            )
    assert not (out / "diana-results.json").exists()

    report, _ = grading.grade(
        FrozenRankingConfig.model_validate({**settings, "subset": subset}), tmp_path, out
    )
    data = json.loads(report.read_text())
    assert data["subset"] == seal["subset"]
    assert list(data["summary"]) == ["split-2", "all"]
    assert {(task["task_id"], task["method"]) for task in data["tasks"]} == {
        (f"k562-split-2-{hallmark}", method)
        for hallmark in ("HALLMARK_03", "HALLMARK_07")
        for method in (METHOD, "state_refit")
    }
    assert data["summary"]["all"]["state_refit"]["tasks"] == 2

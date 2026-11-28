"""Exercise the frozen bundle producer and the public prediction configuration path."""

import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from examples.bio.frozen_ranking import build_bundle, fit_public
from examples.bio.frozen_ranking.__main__ import main as launch
from examples.bio.frozen_ranking.config import SPLITS, Subset, load_config, sha256
from examples.bio.frozen_ranking.evidence import prepare
from examples.bio.frozen_ranking.runtime import METHOD, task_id
from tests.integration.examples.bio.frozen_ranking_gateway import MODEL, start_gateway


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path.name


@pytest.fixture
def bundle_sources(tmp_path):
    genes = np.array([f"G{i:03}" for i in range(502)])
    hallmarks = [f"HALLMARK_{i:02}" for i in range(50)]
    row = np.arange(len(genes), dtype=float)
    database_order = np.roll(np.arange(len(genes)), 9)
    np.savez(
        tmp_path / "state.npz",
        genes=genes[::-1][:-1],
        feature_ids=["tail", "front", "unused"],
        features=np.column_stack((row, row * 2, -row))[::-1][:-1],
        available=np.ones(len(genes) - 1, dtype=bool),
    )
    np.savez(
        tmp_path / "database.npz",
        genes=genes[database_order],
        feature_ids=["left", "right"],
        features=np.column_stack((row, -row))[database_order],
        available=(row != 1)[database_order],
    )
    np.savez(
        tmp_path / "state-fit.npz",
        coefficients=np.column_stack((np.ones(50), 2 + np.arange(50))),
        intercept=3 + np.arange(50),
        x_mean=[2.0, 4.0],
        x_scale=[2.0, 4.0],
    )
    np.savez(
        tmp_path / "database-fit.npz",
        coefficients=np.column_stack((1 + np.arange(50), np.full(50, 0.25))).astype("float32"),
        intercept=np.arange(50, dtype="float32"),
    )
    state_axes = _write_json(
        tmp_path / "state-fit.json",
        {
            "gene_ids": ["front", "tail"],
            "phenotype_ids": hallmarks[::-1],
            "train_ids": ["train-fixture"],
        },
    )
    database_axes = _write_json(
        tmp_path / "database-fit.json",
        {
            "feature_ids": ["right", "left"],
            "phenotype_ids": hallmarks[::-1],
            "train_ids": ["train-fixture"],
        },
    )
    splits = {}
    index_genes = np.roll(genes, 11)
    for number, split in enumerate(SPLITS, 1):
        unit = f"replogle_k562_essential_full-seed{number}"
        membership = _write_json(
            tmp_path / f"{split}-official-membership.json",
            {
                "unit_id": unit,
                "dataset_id": "replogle_k562_essential_full",
                "seed": number,
                "evidence_source": "official",
                "generator_revision": "synthetic-test-fixture",
                "environment_digest": f"sha256:{'a' * 64}",
                "members": [
                    *({"perturbation": gene, "split": "test"} for gene in genes),
                    {"perturbation": "train-fixture", "split": "train"},
                    {"perturbation": "val-fixture", "split": "val"},
                ],
            },
        )
        splits[split] = {
            "split_manifest": membership,
            "state": {"head": "state-fit.npz", "axes": state_axes},
        }
        if split != SPLITS[0]:
            pairs = ((gene, hallmark) for gene in index_genes for hallmark in hallmarks[::-1])
            splits[split].update(
                candidate_index=_write_json(
                    tmp_path / f"{split}-official-candidates.json",
                    {
                        "unit_id": unit,
                        "rows": [
                            {"position": i, "pert": gene, "pheno": hallmark}
                            for i, (gene, hallmark) in enumerate(pairs)
                        ],
                    },
                ),
                database={"head": "database-fit.npz", "axes": database_axes},
            )

    inputs_path = tmp_path / "sources.yaml"
    inputs_path.write_text(
        yaml.safe_dump(
            {
                "test_outcomes_read": False,
                "state_features": "state.npz",
                "database_features": "database.npz",
                "splits": splits,
            }
        ),
        encoding="utf-8",
    )
    return inputs_path, tuple(index_genes), tuple(hallmarks)


def test_bundle_preserves_fitted_readouts_and_loads_on_its_own(tmp_path, bundle_sources):
    inputs, genes, hallmarks = bundle_sources
    output = tmp_path / "bundle"
    build_bundle.main(["--inputs", str(inputs), "--out", str(output)])
    launcher = output / "frozen-ranking.yaml"
    assert launch(["--config", str(launcher), "--validate-config"]) == 0
    config = load_config(launcher)
    assert config.evaluation.effects is None
    banks = prepare(config, output)
    entry = banks["split-2"]
    assert entry.ids == genes
    assert entry.hallmarks == hallmarks
    assert banks["split-1"].ids == tuple(sorted(genes))
    assert banks["split-1"].hallmarks == hallmarks
    assert banks["split-1"].database is None
    row = np.array([int(gene[1:]) for gene in genes])

    with (
        np.load(output / config.evidence.path) as features,
        np.load(output / config.splits["split-2"].mapper.path) as mapper,
    ):
        assert tuple(mapper["state_train_candidate_ids"]) == ("train-fixture",)
        assert tuple(mapper["database_train_candidate_ids"]) == ("train-fixture",)
        bank_rows = {gene: i for i, gene in enumerate(features["genes"])}
        positions = [bank_rows[gene] for gene in genes]
        for source, original_rows, available in (
            ("state", np.column_stack((row * 2, row)), row != 0),
            ("database", np.column_stack((-row, row)), row != 1),
        ):
            with np.load(tmp_path / f"{source}-fit.npz") as original:
                if source == "state":
                    original_rows = (original_rows - original["x_mean"]) / original["x_scale"]
                expected = (
                    original_rows @ original["coefficients"][::-1].T + original["intercept"][::-1]
                )
                actual = (
                    features[f"{source}_features"][positions] @ mapper[f"{source}_coefficients"].T
                    + mapper[f"{source}_intercept"]
                )
                np.testing.assert_array_equal(actual[available], expected[available])
                np.testing.assert_array_equal(features[f"{source}_available"][positions], available)
                ordering = np.argsort(expected[available], axis=0)
                percentiles = (np.argsort(ordering, axis=0) + 1) / sum(available)
                ranks = getattr(entry, source)
                np.testing.assert_allclose(ranks[available], percentiles)
                np.testing.assert_array_equal(ranks[~available], -2.0)
                if source == "database":
                    np.testing.assert_array_equal(
                        mapper["database_coefficients"], original["coefficients"][::-1, ::-1]
                    )
                    assert mapper["database_coefficients"].dtype == original["coefficients"].dtype

    manifest = json.loads((output / config.training_manifest.path).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["test_outcomes_read"] is False
    assert set(manifest["splits"]) == {"1", "2", "3"}


def test_bundle_rejects_non_train_fit_and_leaves_destination_absent(tmp_path, bundle_sources):
    inputs, _, _ = bundle_sources
    axes = tmp_path / "state-fit.json"
    invalid = json.loads(axes.read_text(encoding="utf-8"))
    invalid["train_ids"] = ["G000"]
    _write_json(axes, invalid)
    output = tmp_path / "bundle"
    with pytest.raises(ValueError, match="outside official TRAIN"):
        build_bundle.build_bundle(inputs, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".bundle-*"))


def test_historical_bundle_requires_declared_membership_source(tmp_path, bundle_sources):
    inputs, _, _ = bundle_sources
    sources = yaml.safe_load(inputs.read_text(encoding="utf-8"))
    for split in sources["splits"].values():
        path = tmp_path / split["split_manifest"]
        membership = json.loads(path.read_text(encoding="utf-8"))
        membership["evidence_source"] = "artifact-derived"
        _write_json(path, membership)
    bundle = tmp_path / "bundle"
    with pytest.raises(ValueError, match="must contain official split membership"):
        build_bundle.build_bundle(inputs, bundle)

    sources["membership_source"] = "artifact-derived"
    inputs.write_text(yaml.safe_dump(sources), encoding="utf-8")
    launcher = build_bundle.build_bundle(inputs, bundle)
    config = load_config(launcher)
    assert config.membership_source == "artifact-derived"
    assert launch(["--config", str(launcher), "--validate-config"]) == 0
    wrong_source = config.model_copy(update={"membership_source": "official"})
    with pytest.raises(ValueError, match="needs the official split manifest"):
        prepare(wrong_source, bundle)


def test_subset_bundle_binds_only_the_selected_split_and_hallmarks(
    tmp_path, bundle_sources, capsys
):
    inputs, genes, hallmarks = bundle_sources
    sources = yaml.safe_load(inputs.read_text(encoding="utf-8"))
    # A split-1 smoke needs no database capture: split-1 has database_weight 0.
    del sources["database_features"]
    sources["splits"] = {"split-1": sources["splits"]["split-1"]}
    inputs.write_text(yaml.safe_dump(sources), encoding="utf-8")
    with pytest.raises(ValueError, match="must bind split-1, split-2 and split-3"):
        build_bundle.build_bundle(inputs, tmp_path / "full")
    for arguments in (["--splits", "split-2"], ["--splits", "split-4"], ["--max-hallmarks", "0"]):
        with pytest.raises(SystemExit) as exit_status:
            build_bundle.main(["--inputs", str(inputs), "--out", str(tmp_path / "bad"), *arguments])
        assert exit_status.value.code == 2
    assert not (tmp_path / "bad").exists()

    output = tmp_path / "bundle"
    build_bundle.main(
        ["--inputs", str(inputs), "--out", str(output), "--splits", "split-1"]
        + ["--max-hallmarks", "1"]
    )
    launcher = output / "frozen-ranking.yaml"
    settings = yaml.safe_load(launcher.read_text(encoding="utf-8"))
    assert list(settings["splits"]) == ["split-1"]
    assert settings["subset"] == {"splits": ["split-1"], "max_hallmarks": 1}
    capsys.readouterr()
    assert launch(["--config", str(launcher), "--validate-config"]) == 0
    assert "split-1, 1 episode(s); this is not the full 150-task" in capsys.readouterr().out
    (bank,) = prepare(load_config(launcher), output).values()
    assert (bank.split, bank.ids, bank.hallmarks) == (
        "split-1",
        tuple(sorted(genes)),
        hallmarks[:1],
    )
    assert bank.state.shape == (len(genes), 1)
    manifest = json.loads((output / settings["training_manifest"]["path"]).read_text())
    assert set(manifest["splits"]) == {"1"}


def test_public_fit_requires_database_features_only_for_weighted_splits(tmp_path):
    with pytest.raises(ValueError, match="split-2 use database evidence"):
        fit_public.fit_public_bundle(
            tmp_path / "unread.zip",
            tmp_path,
            tmp_path / "unread.npz",
            None,
            tmp_path / "bundle",
            subset=Subset(splits=("split-2",), max_hallmarks=1),
        )


@pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_FROZEN_SMOKE") != "1",
    reason="set ALPHAAPOLLO_FROZEN_SMOKE=1 to run all tasks with real Pi and a loopback gateway",
)
@pytest.mark.parametrize(
    "subset_arguments",
    [[], ["--splits", "split-2", "--hallmarks", "HALLMARK_07"]],
    ids=["all-150", "one-episode"],
)
def test_generated_bundle_predicts_and_grades_with_pi(
    tmp_path, bundle_sources, monkeypatch, subset_arguments
):
    """Build and grade a synthetic bundle through the same entry points as the real run."""
    assert shutil.which("pi"), "install Pi 1.5.0 on PATH"
    sources, genes, all_hallmarks = bundle_sources
    bundle = tmp_path / "synthetic-bundle"
    build_bundle.main(["--inputs", str(sources), "--out", str(bundle), *subset_arguments])
    generated = bundle / "frozen-ranking.yaml"
    settings = yaml.safe_load(generated.read_text())
    original_models = bundle / settings["runtime"]["pi_models"]
    (profile,) = json.loads(original_models.read_text())["providers"].values()
    profile["apiKey"] = "$FROZEN_SMOKE_KEY"
    profile["models"][0]["id"] = MODEL
    monkeypatch.setenv("FROZEN_SMOKE_KEY", "synthetic-credential")
    monkeypatch.setenv("PI_OFFLINE", "1")
    for variable in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(variable, "localhost,127.0.0.1")

    settings["runtime"].update(
        model=f"fixture/{MODEL}", pi_models="synthetic-models.json", audit=False, concurrency=8
    )
    settings["output_directory"] = "synthetic-predictions"
    settings["evaluation"]["diana_results_dir"] = None
    prediction_config = bundle / "synthetic-predict.yaml"
    output = bundle / settings["output_directory"]
    effects = tmp_path / "synthetic-effects.parquet"
    with start_gateway() as base_url:
        profile["baseUrl"] = base_url
        _write_json(bundle / "synthetic-models.json", {"providers": {"fixture": profile}})
        prediction_config.write_text(yaml.safe_dump(settings), encoding="utf-8")
        assert launch(["--config", str(prediction_config), "--validate-config"]) == 0
        assert not effects.exists()
        assert launch(["--config", str(prediction_config), "--predict-only"]) == 0

    seal = json.loads((output / "prediction-seal.json").read_text())
    assert not (output / "diana-results.json").exists()
    selected = list(settings["splits"])
    hallmarks = all_hallmarks if subset_arguments == [] else ("HALLMARK_07",)
    assert set(seal["splits"]) == set(selected)
    episodes = len(selected) * len(hallmarks)
    assert len(list((output / "episodes").iterdir())) == episodes
    if subset_arguments:
        assert seal["subset"] == {"hallmarks": {"split-2": ["HALLMARK_07"]}, "episodes": 1}
        assert json.loads((output / "resolved-config.json").read_text())["subset"]["splits"] == [
            "split-2"
        ]
    else:
        assert selected == list(SPLITS)
        assert "subset" not in seal
    for split in selected:
        candidate_order = tuple(sorted(genes)) if split == "split-1" else genes
        with np.load(output / f"{split}-predictions.npz", allow_pickle=False) as scores:
            assert tuple(scores["ids"]) == candidate_order
            assert tuple(scores["hallmarks"]) == hallmarks
            assert scores[METHOD].shape == (len(genes), len(hallmarks))
        expected = ["query_state"]
        if settings["splits"][split]["database_weight"] > 0:
            expected.append("query_database")
        for hallmark in hallmarks:
            receipts = output / "episodes" / task_id(split, hallmark) / "tool-receipts.jsonl"
            assert [json.loads(row)["action"] for row in receipts.read_text().splitlines()] == [
                *expected,
                "finalize",
            ]

    # Only the grading phase can access outcomes. The gateway has already shut down.
    pd.DataFrame(
        {
            "pert": np.repeat(genes, len(all_hallmarks)),
            "pheno": np.tile(all_hallmarks, len(genes)),
            "mean_diff": np.repeat([int(gene[1:]) for gene in genes], len(all_hallmarks)),
            **dict.fromkeys(SPLITS, "test"),
        }
    ).to_parquet(effects)
    settings["evaluation"]["effects"] = {
        "path": str(effects),
        "sha256": sha256(effects),
    }
    grading_config = bundle / "synthetic-grade.yaml"
    grading_config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    assert launch(["--config", str(grading_config), "--grade-only"]) == 0
    report = json.loads((output / "diana-results.json").read_text())
    assert report["pi"]["model_id"] == MODEL
    assert report["scorer"]["metric_entrypoint"] == (
        "alphadiana.scorer.bio.metrics.evaluate_perturb_hd_details"
    )
    for method in (METHOD, "state_refit"):
        assert report["summary"]["all"][method]["tasks"] == episodes
    assert report["summary"]["all"]["state_refit"]["recall_at_budget"] == 1.0

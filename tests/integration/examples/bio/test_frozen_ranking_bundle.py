"""Exercise the frozen bundle producer and the public prediction configuration path."""

import json

import numpy as np
import pytest
import yaml

from examples.bio.frozen_ranking import build_bundle
from examples.bio.frozen_ranking.__main__ import main as launch
from examples.bio.frozen_ranking.config import SPLITS, load_config
from examples.bio.frozen_ranking.evidence import prepare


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
                "generator_revision": "fixture",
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

    with np.load(output / config.evidence.path) as features, np.load(
        output / config.splits["split-2"].mapper.path
    ) as mapper:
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

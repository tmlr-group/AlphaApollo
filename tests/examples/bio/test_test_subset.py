"""Check real STATE membership and measured-data export without model calls."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from examples.bio.prepare_test_subset import SubsetConfig, build_manifest, export_effects

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "examples/bio/configs/test-subset.yaml"
FROZEN = ROOT / "examples/bio/subsets/state-fewshot-small.json"


@pytest.fixture
def manifest():
    return build_manifest(SubsetConfig.model_validate(yaml.safe_load(CONFIG.read_text())))


def test_frozen_real_membership_and_two_arm_matrix(manifest):
    assert manifest == json.loads(FROZEN.read_text())
    assert len(manifest["tasks"]) == 40
    assert {task["arm"] for task in manifest["tasks"]} == {"agent_only", "agent_state"}
    expected = {
        "k562": (415, 100, 124, 644),
        "rpe1": (438, 0, 151, 810),
        "hepg2": (395, 0, 135, 710),
        "jurkat": (453, 0, 154, 830),
    }
    for cell, axes in manifest["cells"].items():
        names = [
            "state_train_genes",
            "previously_exposed_genes",
            "dev_genes",
            "test_genes",
            "reserved_test_genes",
        ]
        sets = [set(axes[name]) for name in names]
        assert len(sets[3]) == 100
        assert tuple(len(sets[i]) for i in (0, 1, 2, 4)) == expected[cell]
        assert all("non-targeting" not in genes for genes in sets)
        assert sum(map(len, sets)) == len(set.union(*sets))
        for hallmark in manifest["config"]["hallmarks"]:
            tasks = [
                t
                for t in manifest["tasks"]
                if t["cell_context"] == cell and t["hallmark"] == hallmark
            ]
            assert len(tasks) == 2


def test_k562_first_pass_preserves_the_same_partition(manifest):
    config = SubsetConfig.model_validate(
        yaml.safe_load((ROOT / "examples/bio/configs/test-subset-k562.yaml").read_text())
    )
    narrowed = build_manifest(config)
    assert len(narrowed["tasks"]) == 10
    assert list(narrowed["cells"]) == ["k562"]
    assert narrowed["cells"]["k562"] == manifest["cells"]["k562"]


@pytest.fixture
def effects(tmp_path, manifest):
    axes = manifest["cells"]["k562"]
    genes = axes["state_train_genes"] + axes["dev_genes"] + axes["test_genes"]
    # Include unwanted rows and a conflicting old split to exercise the boundary.
    index = pd.MultiIndex.from_product(
        [
            genes + axes["previously_exposed_genes"] + ["non-targeting"],
            manifest["config"]["hallmarks"],
        ],
        names=["pert", "pheno"],
    )
    frame = index.to_frame(index=False)
    frame["mean_diff"] = 0.1
    frame["split-1"] = "train"
    source = tmp_path / "measured.parquet"
    frame.to_parquet(source, index=False)
    return source


def test_export_is_complete_disjoint_and_private(tmp_path, manifest, effects):
    output = tmp_path / "export"
    receipt = export_effects(manifest, cell="k562", source=effects, output=output)
    assert json.loads((output / "receipt.json").read_text()) == receipt
    train = pd.read_parquet(output / "public/train.parquet")
    test = pd.read_parquet(output / "private/test.parquet")
    dev = pd.read_parquet(output / "private/dev.parquet")
    assert (len(train), len(dev), len(test)) == (2075, 620, 500)
    assert not set(train.pert) & set(test.pert)
    assert not set(dev.pert) & set(test.pert)
    assert set(test.pert) == set(manifest["cells"]["k562"]["test_genes"])
    assert set(test.columns) == {"pert", "pheno", "mean_diff", "subset_split"}
    candidates = json.loads((output / "public/candidates.json").read_text())
    assert candidates["genes"] == manifest["cells"]["k562"]["test_genes"]
    with pytest.raises(FileExistsError):
        export_effects(manifest, cell="k562", source=effects, output=output)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "nonfinite", "edited_manifest"])
def test_invalid_input_does_not_publish_output(tmp_path, manifest, effects, defect):
    frame = pd.read_parquet(effects)
    if defect == "missing":
        frame = frame.iloc[1:]
    elif defect == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    elif defect == "nonfinite":
        frame.loc[0, "mean_diff"] = float("inf")
    else:
        manifest["cells"]["k562"]["test_genes"][0] = "EXPOSED"
    frame.to_parquet(effects, index=False)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        export_effects(manifest, cell="k562", source=effects, output=output)
    assert not output.exists()

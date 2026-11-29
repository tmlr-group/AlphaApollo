"""Baseline publication boundaries; no GPU training or provider requests."""

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from examples.bio.minicell.assets import frozen, sha
from examples.bio.minicell.baselines import common
from examples.bio.minicell.baselines.grade import grade, validate_predictions


@pytest.fixture
def predictions():
    config = frozen()
    frame = pd.MultiIndex.from_product(
        [config["candidate_ids"], config["phenotype_ids"]], names=["pert", "pheno"]
    ).to_frame(index=False)
    frame["hit_score"] = 1.0
    return frame


@pytest.mark.parametrize("failure", ["missing", "duplicate", "extra", "wrong_axis", "nan", "inf"])
def test_prediction_contract(predictions, failure):
    frame = predictions.copy()
    if failure == "missing":
        frame = frame.iloc[:-1]
    elif failure == "duplicate":
        frame.iloc[0] = frame.iloc[1]
    elif failure == "extra":
        frame["truth"] = 0
    elif failure == "wrong_axis":
        frame.loc[0, "pert"] = "NOT_A_CANDIDATE"
    else:
        frame.loc[0, "hit_score"] = np.nan if failure == "nan" else np.inf
    with pytest.raises(ValueError):
        validate_predictions(frame)


def test_constant_predictions_and_order_are_preserved(predictions):
    actual = validate_predictions(predictions.sample(frac=1, random_state=7))
    assert len(actual) == 5000 and (actual.hit_score == 1).all()
    assert actual.equals(actual.sort_values(["pert", "pheno"]).reset_index(drop=True))


def test_asset_tampering_and_path_escape(tmp_path):
    path = tmp_path / "asset"
    path.write_text("original")
    digest = sha(path)
    common.verify_files(tmp_path, {"asset": digest})
    path.write_text("changed")
    with pytest.raises(ValueError, match="hash"):
        common.verify_files(tmp_path, {"asset": digest})
    with pytest.raises(ValueError, match="escapes"):
        common.verify_files(tmp_path, {"../asset": digest})


def test_grader_checks_predictions_before_reading_truth(tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("No parquet should load before the first hash check")

    monkeypatch.setattr(pd, "read_parquet", reject)
    with pytest.raises(FileNotFoundError):
        grade(tmp_path, tmp_path / "native.py", tmp_path / "truth.pq", tmp_path / "out")


@pytest.mark.parametrize(
    "operator", ["cpu", "linear_tabpfn", "presage_prepare", "presage_train", "presage_mapper"]
)
def test_operator_help_starts_no_training(operator):
    result = subprocess.run(
        [sys.executable, "-m", "examples.bio.minicell.baselines." + operator, "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--root" in result.stdout
    if operator in {"linear_tabpfn", "presage_train", "presage_mapper"}:
        assert "--gpu-lock" in result.stdout


def test_official_function_loader_skips_module_side_effects(tmp_path):
    from examples.bio.minicell.baselines.cpu import official_function

    path = tmp_path / "official.py"
    path.write_text(
        "raise RuntimeError('module side effect')\ndef fit_and_predict(x):\n    return x + 1\n"
    )
    function = official_function(tmp_path, "official.py", "fit_and_predict")
    assert function(4) == 5
    path.write_text("def other():\n    return 0\n")
    with pytest.raises(ValueError):
        official_function(tmp_path, "official.py", "fit_and_predict")


def test_catalog_has_all_seeds_and_six_deterministic_branches():
    module = importlib.import_module("examples.bio.minicell.baselines.grade")
    catalog = common.read(Path(module.__file__).with_name("predictions.json"))
    random = {name for name, row in catalog.items() if row["method"] == "Random-100"}
    assert random == {f"Random-{seed:03}.pq" for seed in range(100)}
    assert len(catalog) == 106
    assert len({row["method"] for row in catalog.values()}) == 7


def test_presage_config_paths_can_move_but_science_cannot(tmp_path):
    config = common.read(Path(common.__file__).with_name("presage-config.json"))
    config["data"]["data_dir"] = str(tmp_path / "prepared")
    config["data"]["seed"] = str(tmp_path / "prepared/splits.json")
    common.verify_presage_config(config, tmp_path)
    config["model"]["lr"] *= 10
    with pytest.raises(ValueError, match="Scientific"):
        common.verify_presage_config(config, tmp_path)

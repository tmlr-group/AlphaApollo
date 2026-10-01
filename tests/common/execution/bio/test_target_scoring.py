"""Target calibration must preserve direction and isolate held-out labels."""

import numpy as np
import pytest

from alphaapollo.common.execution.bio.target_scoring import (
    fit_train_mapping,
    freeze_mapping,
    score_matrix,
)

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")


@pytest.mark.parametrize("sparse", [False, True])
def test_train_only_serialized_mapping_matches_estimator(tmp_path, sparse):
    ad = pytest.importorskip("anndata")
    x = np.asarray([[0, 0], [1, 0], [0, 1], [2, 1], [-2, 1], [9, 9]], dtype=float)
    if sparse:
        from scipy.sparse import csr_matrix

        values = csr_matrix(x)
    else:
        values = x
    matrix = ad.AnnData(values, obs={"gene": ["control", "A", "B", "C", "D", "held"]})
    matrix.var_names = ["feature1", "feature2"]
    path = tmp_path / "matrix.h5ad"
    matrix.write_h5ad(path)
    benchmark = pd.DataFrame(
        {
            "pert": ["A", "B", "C", "D", "held"],
            "pheno": ["target"] * 5,
            "split": ["train"] * 4 + ["val"],
            "mean_diff": [1.0, -1.0, 1.0, -3.0, 100.0],
        }
    )

    def fit(frame):
        return fit_train_mapping(
            path,
            frame,
            phenotype="target",
            split_column="split",
            control="control",
            alphas=[0.01, 1.0, 10.0],
        )

    model, train_ids, _ = fit(benchmark)
    frozen = freeze_mapping(
        model, feature_ids=matrix.var_names, phenotype="target", train_ids=train_ids
    )
    with pytest.raises(ValueError, match="ordered TRAIN"):
        freeze_mapping(
            model,
            feature_ids=list(reversed(matrix.var_names)),
            phenotype="target",
            train_ids=train_ids,
        )
    benchmark.loc[benchmark["split"] == "val", "mean_diff"] = -1e12
    other, ids, _ = fit(benchmark)
    assert frozen == freeze_mapping(
        other, feature_ids=matrix.var_names, phenotype="target", train_ids=ids
    )
    assert "held" not in train_ids
    diagnostics = model.calibration_diagnostics_
    assert len(diagnostics["predicted"]) == len(train_ids)
    assert set(diagnostics["fold_ids"]) == set(range(4))
    assert diagnostics["oof_mse"] >= 0
    assert "observed" not in frozen["validation"]
    assert "predicted" not in frozen["validation"]
    scores = score_matrix(path, frozen, ("A", "B", "C", "D", "held"), control="control")
    np.testing.assert_allclose(
        list(scores.values()),
        model.predict(pd.DataFrame(x[1:], columns=matrix.var_names)),
        atol=1e-12,
    )
    assert scores["A"] > 0 > scores["D"]
    frozen["feature_ids"] = list(reversed(frozen["feature_ids"]))
    with pytest.raises(ValueError, match="gene axis"):
        score_matrix(path, frozen, ("A",), control="control")


def test_training_targets_must_be_finite_and_unique(tmp_path):
    ad = pytest.importorskip("anndata")
    path = tmp_path / "matrix.h5ad"
    ad.AnnData(np.eye(4), obs={"gene": ["control", "A", "B", "C"]}).write_h5ad(path)
    frame = pd.DataFrame(
        {
            "pert": ["A", "B", "C"],
            "pheno": ["target"] * 3,
            "split": ["train"] * 3,
            "mean_diff": [1.0, 2.0, np.nan],
        }
    )
    with pytest.raises(ValueError, match="finite"):
        fit_train_mapping(
            path, frame, phenotype="target", split_column="split", control="control", alphas=[1.0]
        )
    with pytest.raises(ValueError, match="unique"):
        fit_train_mapping(
            path,
            pd.concat([frame, frame]),
            phenotype="target",
            split_column="split",
            control="control",
            alphas=[1.0],
        )


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 1},
        {"feature_ids": ["x", "x"]},
        {"coefficients": []},
        {"coefficients": [float("nan")]},
        {"intercept": float("inf")},
        {"phenotype": ""},
    ],
)
def test_invalid_mapper_fails_before_matrix_access(tmp_path, change):
    mapping = {
        "schema_version": 2,
        "feature_ids": ["x"],
        "coefficients": [1.0],
        "intercept": 0.0,
        "phenotype": "target",
    }
    mapping.update(change)
    with pytest.raises(ValueError):
        score_matrix(tmp_path / "must-not-be-opened.h5ad", mapping, ("A",), control="control")


def test_fold_scaler_never_sees_all_training_rows_during_selection(tmp_path, monkeypatch):
    import anndata as ad
    from sklearn.preprocessing import StandardScaler

    fit_sizes = []
    original_fit = StandardScaler.fit

    def record(self, x, *args, **kwargs):
        fit_sizes.append(len(x))
        return original_fit(self, x, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", record)
    matrix = ad.AnnData(
        np.arange(14, dtype=float).reshape(7, 2),
        obs={"gene": ["control", "A", "B", "C", "D", "E", "F"]},
    )
    matrix.var_names = ["G1", "G2"]
    path = tmp_path / "train.h5ad"
    matrix.write_h5ad(path)
    frame = pd.DataFrame(
        {
            "pert": list("ABCDEF"),
            "pheno": ["t"] * 6,
            "split": ["train"] * 6,
            "mean_diff": [1.0, 2.0, 0.0, 3.0, 2.0, 4.0],
        }
    )
    model, ids, _ = fit_train_mapping(
        path,
        frame,
        phenotype="t",
        split_column="split",
        control="control",
        alphas=[0.1, 1.0],
        cv_folds=3,
    )
    # Only the final refit may see all six rows; CV preprocessing sees smaller folds.
    assert fit_sizes.count(6) == 1
    assert min(fit_sizes) < 4
    frozen = freeze_mapping(model, feature_ids=matrix.var_names, phenotype="t", train_ids=ids)
    frozen["expression_identity"] = {"control": "control", "expression_space": "verified"}
    with pytest.raises(ValueError, match="expression space/control"):
        score_matrix(path, frozen, ["A"], control="control")
    matrix.uns["apollo_expression"] = frozen["expression_identity"]
    matrix.write_h5ad(path)
    assert np.isfinite(score_matrix(path, frozen, ["A"], control="control")["A"])
    with pytest.raises(ValueError, match="missing requested populations"):
        score_matrix(path, frozen, ["missing"], control="control")

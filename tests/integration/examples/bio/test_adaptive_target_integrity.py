"""Adaptive TRAIN calibration consumes the prepared release identity."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.bio import gene_discovery
from examples.bio.adaptive_vc import AdaptiveVCBudget
from examples.bio.tool_config import TargetScoringConfig


@pytest.mark.parametrize("release_state", ["intact", "changed", "missing-pin", "legacy-provider"])
def test_adaptive_target_mapping_checks_prepared_release_before_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release_state: str
) -> None:
    ad = pytest.importorskip("anndata")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from alphadiana.data_preprocess.bio import state_mapping, target_scoring

    released = tmp_path / "released.h5ad"
    matrix = ad.AnnData(
        X=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        obs=pd.DataFrame(
            {"gene": [gene_discovery.CONTROL, "T1", "T2", "T3"]},
            index=["c0", "c1", "c2", "c3"],
        ),
        var=pd.DataFrame(index=["G1", "G2"]),
    )

    def write_matrix():
        write_options = (
            ad.settings.override(allow_write_nullable_strings=True)
            if hasattr(ad.settings, "allow_write_nullable_strings")
            else nullcontext()
        )
        with write_options:
            matrix.write_h5ad(released)

    write_matrix()
    prepared = SimpleNamespace(
        candidates=("E1",),
        basal_path=tmp_path / "basal.h5ad",
        candidate_tsv=tmp_path / "candidates.tsv",
        released_prediction=released,
        released_prediction_sha256=gene_discovery._file_sha256(released),
    )
    if release_state == "changed":
        matrix.X *= 3
        write_matrix()
    elif release_state == "missing-pin":
        prepared.released_prediction_sha256 = None
    elif release_state == "legacy-provider":
        del prepared.released_prediction_sha256
    parquet = tmp_path / "train.parquet"
    pd.DataFrame(
        {
            "pert": ["T1", "T2", "T3"],
            "pheno": [gene_discovery.PHENOTYPE] * 3,
            "split-3": ["train"] * 3,
            "mean_diff": [1.0, 2.0, 3.0],
        }
    ).to_parquet(parquet)
    paths = gene_discovery.GeneDiscoveryInputs(
        state_model_dir=tmp_path,
        perturbhd_parquet=parquet,
        run_dir=tmp_path / "run",
        cells_per_perturbation=1,
    )
    fit_calls = []
    real_fit = target_scoring.fit_train_mapping

    def measured_fit(*args, **kwargs):
        result = real_fit(*args, **kwargs)
        fit_calls.append(result)
        return result

    class ReachedStateExecution(Exception):
        pass

    executor_calls = []

    def stop_before_state_execution(config):
        executor_calls.append(config)
        raise ReachedStateExecution

    monkeypatch.setattr(target_scoring, "fit_train_mapping", measured_fit)
    monkeypatch.setattr(
        state_mapping,
        "load_state_public_mapping",
        lambda _: SimpleNamespace(gene_axis=("G1", "G2")),
    )
    monkeypatch.setattr(
        gene_discovery, "create_adaptive_state_executor", stop_before_state_execution
    )
    expected = ReachedStateExecution if release_state == "intact" else ValueError
    message = None if release_state == "intact" else "released prediction.*SHA-256"
    with pytest.raises(expected, match=message):
        gene_discovery._run_adaptive_gene_discovery(
            paths,
            prepared,
            binding=SimpleNamespace(model_spec=object(), checkpoint_sha256="a" * 64),
            budget=AdaptiveVCBudget(1, 1, 1, (42,)),
            rounds=1,
            model="not-started",
            thinking="off",
            grading=None,
            agent="pi",
            session_timeout_s=1,
            tool_ids=("state_predict",),
            config_digest=None,
            pi_environment={},
            target_scoring=TargetScoringConfig(alphas=[1.0]),
        )
    if release_state == "intact":
        assert len(fit_calls) == len(executor_calls) == 1
        assert fit_calls[0][1] == ("T1", "T2", "T3")
        mapping = executor_calls[0]["target_mapping"]
        assert mapping["feature_ids"] == ["G1", "G2"]
        assert mapping["train_candidate_ids"] == ["T1", "T2", "T3"]
        assert np.isfinite(mapping["coefficients"]).all()
        assert mapping["selected_alpha"] == 1.0
    else:
        assert fit_calls == executor_calls == []
        assert not (paths.run_dir / "frozen-target-mapping.json").exists()

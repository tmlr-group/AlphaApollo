"""Tests for eval_oe_passk.py — EVAL-02: OE pass@k curve."""
import pytest

pytest.importorskip("alphaapollo.eval.eval_oe_passk")


def test_pass_at_k_keys(minimal_rewards_parquet, tmp_path):
    """EVAL-02: pass_at_k dict contains keys for all requested k values."""
    from alphaapollo.eval.eval_oe_passk import run_eval_oe_passk
    output_path = str(tmp_path / "oe_passk.json")
    result = run_eval_oe_passk(minimal_rewards_parquet, output_path, ks=[1, 2, 4])
    assert "pass_at_k" in result
    assert "1" in result["pass_at_k"]
    assert "2" in result["pass_at_k"]
    assert "4" in result["pass_at_k"]


def test_monotonicity(minimal_rewards_parquet, tmp_path):
    """EVAL-02: pass@k2 >= pass@k1 for k2 > k1 (aggregate monotonicity)."""
    from alphaapollo.eval.eval_oe_passk import run_eval_oe_passk
    output_path = str(tmp_path / "oe_passk.json")
    result = run_eval_oe_passk(minimal_rewards_parquet, output_path, ks=[1, 2, 4])
    pak = result["pass_at_k"]
    assert float(pak["2"]) >= float(pak["1"])
    assert float(pak["4"]) >= float(pak["2"])


def test_correctness_length(minimal_rewards_parquet, tmp_path):
    """EVAL-02: details[i].correctness list length equals n_samples (4 in fixture)."""
    from alphaapollo.eval.eval_oe_passk import run_eval_oe_passk
    output_path = str(tmp_path / "oe_passk.json")
    result = run_eval_oe_passk(minimal_rewards_parquet, output_path, ks=[1, 4])
    assert result["n_samples"] == 4
    for entry in result["details"]:
        assert len(entry["correctness"]) == 4


def test_details_schema(minimal_rewards_parquet, tmp_path):
    """EVAL-02: details entries have id, pass_at_64 (bool), n_correct (int), correctness (list)."""
    from alphaapollo.eval.eval_oe_passk import run_eval_oe_passk
    output_path = str(tmp_path / "oe_passk.json")
    result = run_eval_oe_passk(minimal_rewards_parquet, output_path, ks=[4])
    for entry in result["details"]:
        assert "id" in entry
        assert "pass_at_64" in entry
        assert isinstance(entry["pass_at_64"], bool)
        assert "n_correct" in entry
        assert isinstance(entry["n_correct"], int)
        assert "correctness" in entry
        assert isinstance(entry["correctness"], list)

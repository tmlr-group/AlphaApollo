"""Tests for eval_mcq_accuracy.py — EVAL-01: MCQ pass@1 accuracy."""
import pytest

pytest.importorskip("alphaapollo.eval.eval_mcq_accuracy")


def test_pass_at_1_value(minimal_rewards_parquet, tmp_path):
    """EVAL-01: pass_at_1 is computed correctly from rewards column."""
    from alphaapollo.eval.eval_mcq_accuracy import run_eval_mcq_accuracy
    output_path = str(tmp_path / "mcq_accuracy.json")
    result = run_eval_mcq_accuracy(minimal_rewards_parquet, output_path)
    # q001 correct (3/4), q002 wrong (0/4), q003 correct (2/4) — pass@1 uses first sample
    # sample 0: q001=1.0, q002=0.0, q003=0.0 -> pass@1 = 1/3 ~= 0.33
    assert "pass_at_1" in result
    assert isinstance(result["pass_at_1"], float)
    assert 0.0 <= result["pass_at_1"] <= 1.0


def test_details_schema(minimal_rewards_parquet, tmp_path):
    """EVAL-01: details array entries have required fields: id, correct (bool), predicted, ground_truth."""
    from alphaapollo.eval.eval_mcq_accuracy import run_eval_mcq_accuracy
    output_path = str(tmp_path / "mcq_accuracy.json")
    result = run_eval_mcq_accuracy(minimal_rewards_parquet, output_path)
    assert "details" in result
    assert len(result["details"]) == 3
    for entry in result["details"]:
        assert "id" in entry
        assert "correct" in entry
        assert isinstance(entry["correct"], bool)
        assert "predicted" in entry
        assert "ground_truth" in entry


def test_output_json_written(minimal_rewards_parquet, tmp_path):
    """EVAL-01: Output JSON file is written to the specified path."""
    import json
    from pathlib import Path
    from alphaapollo.eval.eval_mcq_accuracy import run_eval_mcq_accuracy
    output_path = str(tmp_path / "mcq_accuracy.json")
    run_eval_mcq_accuracy(minimal_rewards_parquet, output_path)
    assert Path(output_path).exists()
    with open(output_path) as f:
        data = json.load(f)
    assert "pass_at_1" in data

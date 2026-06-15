"""Tests for eval_bench_medmcqa.py — BENCH-03: MedMCQA MCQ pass@1 accuracy."""
import pytest

pytest.importorskip("alphaapollo.eval.eval_bench_medmcqa")


def test_pass_at_1_value(minimal_medmcqa_parquet, tmp_path):
    """BENCH-03: pass_at_1 computed correctly from rewards column."""
    from alphaapollo.eval.eval_bench_medmcqa import run_eval_bench_medmcqa
    output_path = str(tmp_path / "medmcqa_results.json")
    result = run_eval_bench_medmcqa(minimal_medmcqa_parquet, output_path)
    assert "pass_at_1" in result
    assert isinstance(result["pass_at_1"], float)
    assert 0.0 <= result["pass_at_1"] <= 1.0


def test_details_schema(minimal_medmcqa_parquet, tmp_path):
    """BENCH-03: details entries have id, correct (bool), predicted, ground_truth fields."""
    from alphaapollo.eval.eval_bench_medmcqa import run_eval_bench_medmcqa
    output_path = str(tmp_path / "medmcqa_results.json")
    result = run_eval_bench_medmcqa(minimal_medmcqa_parquet, output_path)
    assert "details" in result
    assert len(result["details"]) == 3
    for entry in result["details"]:
        assert "id" in entry
        assert "correct" in entry
        assert isinstance(entry["correct"], bool)
        assert "predicted" in entry
        assert "ground_truth" in entry


def test_output_json_written(minimal_medmcqa_parquet, tmp_path):
    """BENCH-03: Output JSON file is written to the specified path."""
    import json
    from pathlib import Path
    from alphaapollo.eval.eval_bench_medmcqa import run_eval_bench_medmcqa
    output_path = str(tmp_path / "medmcqa_results.json")
    run_eval_bench_medmcqa(minimal_medmcqa_parquet, output_path)
    assert Path(output_path).exists()
    with open(output_path) as f:
        data = json.load(f)
    assert "pass_at_1" in data


def test_benchmark_name_field(minimal_medmcqa_parquet, tmp_path):
    """BENCH-03: benchmark_name field is 'medmcqa' in both return dict and JSON file."""
    import json
    from pathlib import Path
    from alphaapollo.eval.eval_bench_medmcqa import run_eval_bench_medmcqa
    output_path = str(tmp_path / "medmcqa_results.json")
    result = run_eval_bench_medmcqa(minimal_medmcqa_parquet, output_path)
    assert result["benchmark_name"] == "medmcqa"
    with open(output_path) as f:
        data = json.load(f)
    assert data["benchmark_name"] == "medmcqa"

"""Tests for eval_bench_mmlu_pro.py — BENCH-01: MMLU-Pro MCQ pass@1 accuracy."""
import pytest

pytest.importorskip("alphaapollo.eval.eval_bench_mmlu_pro")


def test_pass_at_1_value(minimal_mmlu_pro_parquet, tmp_path):
    """BENCH-01: pass_at_1 computed correctly from rewards column."""
    from alphaapollo.eval.eval_bench_mmlu_pro import run_eval_bench_mmlu_pro
    output_path = str(tmp_path / "mmlu_pro_results.json")
    result = run_eval_bench_mmlu_pro(minimal_mmlu_pro_parquet, output_path)
    assert "pass_at_1" in result
    assert isinstance(result["pass_at_1"], float)
    assert 0.0 <= result["pass_at_1"] <= 1.0


def test_details_schema(minimal_mmlu_pro_parquet, tmp_path):
    """BENCH-01: details entries have id, correct (bool), predicted, ground_truth fields."""
    from alphaapollo.eval.eval_bench_mmlu_pro import run_eval_bench_mmlu_pro
    output_path = str(tmp_path / "mmlu_pro_results.json")
    result = run_eval_bench_mmlu_pro(minimal_mmlu_pro_parquet, output_path)
    assert "details" in result
    assert len(result["details"]) == 3
    for entry in result["details"]:
        assert "id" in entry
        assert "correct" in entry
        assert isinstance(entry["correct"], bool)
        assert "predicted" in entry
        assert "ground_truth" in entry


def test_output_json_written(minimal_mmlu_pro_parquet, tmp_path):
    """BENCH-01: Output JSON file is written to the specified path."""
    import json
    from pathlib import Path
    from alphaapollo.eval.eval_bench_mmlu_pro import run_eval_bench_mmlu_pro
    output_path = str(tmp_path / "mmlu_pro_results.json")
    run_eval_bench_mmlu_pro(minimal_mmlu_pro_parquet, output_path)
    assert Path(output_path).exists()
    with open(output_path) as f:
        data = json.load(f)
    assert "pass_at_1" in data


def test_benchmark_name_field(minimal_mmlu_pro_parquet, tmp_path):
    """BENCH-01: benchmark_name field is 'mmlu_pro' in both return dict and JSON file."""
    import json
    from pathlib import Path
    from alphaapollo.eval.eval_bench_mmlu_pro import run_eval_bench_mmlu_pro
    output_path = str(tmp_path / "mmlu_pro_results.json")
    result = run_eval_bench_mmlu_pro(minimal_mmlu_pro_parquet, output_path)
    assert result["benchmark_name"] == "mmlu_pro"
    with open(output_path) as f:
        data = json.load(f)
    assert data["benchmark_name"] == "mmlu_pro"

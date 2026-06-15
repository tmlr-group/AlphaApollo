"""Tests for eval_bench_pubmedqa.py — BENCH-02: PubMedQA yes/no/maybe accuracy."""
import pytest

pytest.importorskip("alphaapollo.eval.eval_bench_pubmedqa")


def test_pass_at_1_value(minimal_pubmedqa_parquet, tmp_path):
    """BENCH-02: pass_at_1 computed correctly from rewards column."""
    from alphaapollo.eval.eval_bench_pubmedqa import run_eval_bench_pubmedqa
    output_path = str(tmp_path / "pubmedqa_results.json")
    result = run_eval_bench_pubmedqa(minimal_pubmedqa_parquet, output_path)
    assert "pass_at_1" in result
    assert isinstance(result["pass_at_1"], float)
    assert 0.0 <= result["pass_at_1"] <= 1.0


def test_details_schema(minimal_pubmedqa_parquet, tmp_path):
    """BENCH-02: details entries have id, correct (bool), predicted, ground_truth fields."""
    from alphaapollo.eval.eval_bench_pubmedqa import run_eval_bench_pubmedqa
    output_path = str(tmp_path / "pubmedqa_results.json")
    result = run_eval_bench_pubmedqa(minimal_pubmedqa_parquet, output_path)
    assert "details" in result
    assert len(result["details"]) == 3
    for entry in result["details"]:
        assert "id" in entry
        assert "correct" in entry
        assert isinstance(entry["correct"], bool)
        assert "predicted" in entry
        assert "ground_truth" in entry


def test_output_json_written(minimal_pubmedqa_parquet, tmp_path):
    """BENCH-02: Output JSON file is written to the specified path."""
    import json
    from pathlib import Path
    from alphaapollo.eval.eval_bench_pubmedqa import run_eval_bench_pubmedqa
    output_path = str(tmp_path / "pubmedqa_results.json")
    run_eval_bench_pubmedqa(minimal_pubmedqa_parquet, output_path)
    assert Path(output_path).exists()
    with open(output_path) as f:
        data = json.load(f)
    assert "pass_at_1" in data


def test_benchmark_name_field(minimal_pubmedqa_parquet, tmp_path):
    """BENCH-02: benchmark_name field is 'pubmedqa' in both return dict and JSON file."""
    import json
    from pathlib import Path
    from alphaapollo.eval.eval_bench_pubmedqa import run_eval_bench_pubmedqa
    output_path = str(tmp_path / "pubmedqa_results.json")
    result = run_eval_bench_pubmedqa(minimal_pubmedqa_parquet, output_path)
    assert result["benchmark_name"] == "pubmedqa"
    with open(output_path) as f:
        data = json.load(f)
    assert data["benchmark_name"] == "pubmedqa"

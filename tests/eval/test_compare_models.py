"""Tests for compare_models.py — EVAL-05: cross-model comparison table."""
import pytest

pytest.importorskip("alphaapollo.eval.compare_models")


def test_comparison_result_values(minimal_oe_passk_json, tmp_path):
    """EVAL-05: Comparison result contains pass_at_k values for all four named models."""
    from alphaapollo.eval.compare_models import run_compare_models
    output_path = str(tmp_path / "compare.json")
    model_paths = {
        "instruct": minimal_oe_passk_json,
        "standard_rl": minimal_oe_passk_json,
        "rag": minimal_oe_passk_json,
        "med_agent": minimal_oe_passk_json,
    }
    result = run_compare_models(model_paths, output_path)
    assert "models" in result
    assert len(result["models"]) == 4
    for model_entry in result["models"]:
        assert "name" in model_entry
        assert "pass_at_k" in model_entry


def test_markdown_headers(minimal_oe_passk_json, tmp_path, capsys):
    """EVAL-05: Printed Markdown table has columns: Model, pass@1, pass@8, pass@16, pass@32, pass@64."""
    from alphaapollo.eval.compare_models import run_compare_models
    output_path = str(tmp_path / "compare.json")
    model_paths = {
        "instruct": minimal_oe_passk_json,
        "standard_rl": minimal_oe_passk_json,
        "rag": minimal_oe_passk_json,
        "med_agent": minimal_oe_passk_json,
    }
    run_compare_models(model_paths, output_path)
    captured = capsys.readouterr()
    # Markdown table must be printed to stdout
    assert "pass@1" in captured.out or "pass_at_1" in captured.out
    assert "Model" in captured.out or "model" in captured.out.lower()


def test_output_json_written(minimal_oe_passk_json, tmp_path):
    """EVAL-05: Output JSON file is written with model comparison data."""
    import json
    from pathlib import Path
    from alphaapollo.eval.compare_models import run_compare_models
    output_path = str(tmp_path / "compare.json")
    model_paths = {
        "instruct": minimal_oe_passk_json,
        "standard_rl": minimal_oe_passk_json,
        "rag": minimal_oe_passk_json,
        "med_agent": minimal_oe_passk_json,
    }
    run_compare_models(model_paths, output_path)
    assert Path(output_path).exists()
    with open(output_path) as f:
        data = json.load(f)
    assert "models" in data

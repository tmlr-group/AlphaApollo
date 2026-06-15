"""Tests for tool_usage_stats.py — EVAL-04: tool call frequency statistics."""
import pytest

pytest.importorskip("alphaapollo.eval.tool_usage_stats")


def test_tool_count_basic(minimal_history_parquet, tmp_path):
    """EVAL-04: tool_call_counts has correct counts for med_search, drug_kb, guideline_search.

    minimal_history_parquet: med_search=3, drug_kb=1, guideline_search=1 total across all questions.
    """
    from alphaapollo.eval.tool_usage_stats import run_tool_usage_stats
    output_path = str(tmp_path / "tool_stats.json")
    result = run_tool_usage_stats(minimal_history_parquet, output_path, checkpoint="ck1")
    counts = result["tool_call_counts"]
    assert counts["med_search"] == 3
    assert counts["drug_kb"] == 1
    assert counts["guideline_search"] == 1


def test_output_fields(minimal_history_parquet, tmp_path):
    """EVAL-04: Output JSON has all required fields from locked spec."""
    from alphaapollo.eval.tool_usage_stats import run_tool_usage_stats
    output_path = str(tmp_path / "tool_stats.json")
    result = run_tool_usage_stats(minimal_history_parquet, output_path, checkpoint="ck1")
    assert "checkpoint" in result
    assert result["checkpoint"] == "ck1"
    assert "total_episodes" in result
    assert result["total_episodes"] == 3
    assert "avg_calls_per_episode" in result
    assert isinstance(result["avg_calls_per_episode"], float)
    assert "avg_per_tool" in result
    assert "med_search" in result["avg_per_tool"]
    assert "drug_kb" in result["avg_per_tool"]
    assert "guideline_search" in result["avg_per_tool"]


def test_delta_table(minimal_history_parquet, tmp_path, capsys):
    """EVAL-04: Multi-checkpoint mode prints Markdown table with delta column headers."""
    from alphaapollo.eval.tool_usage_stats import print_delta_table
    stats_a = {
        "checkpoint": "ck1", "total_episodes": 3,
        "tool_call_counts": {"med_search": 3, "drug_kb": 1, "guideline_search": 1},
        "avg_calls_per_episode": 1.67,
        "avg_per_tool": {"med_search": 1.0, "drug_kb": 0.33, "guideline_search": 0.33},
    }
    stats_b = {
        "checkpoint": "ck2", "total_episodes": 3,
        "tool_call_counts": {"med_search": 5, "drug_kb": 2, "guideline_search": 1},
        "avg_calls_per_episode": 2.67,
        "avg_per_tool": {"med_search": 1.67, "drug_kb": 0.67, "guideline_search": 0.33},
    }
    print_delta_table([stats_a, stats_b])
    captured = capsys.readouterr()
    assert "ck1" in captured.out
    assert "ck2" in captured.out
    assert "Δ" in captured.out

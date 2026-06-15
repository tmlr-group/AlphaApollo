"""Tests for label_inscope.py — EVAL-03: in/out-scope labeling."""
import pytest

pytest.importorskip("alphaapollo.eval.label_inscope")


def test_zero_pass_is_out_scope(minimal_oe_passk_json, tmp_path):
    """EVAL-03: Question with pass_at_64=False is labeled out_scope."""
    from alphaapollo.eval.label_inscope import run_label_inscope
    output_path = str(tmp_path / "labels.json")
    result = run_label_inscope(minimal_oe_passk_json, output_path)
    labels_by_id = {e["id"]: e["label"] for e in result["labels"]}
    assert labels_by_id["q002"] == "out_scope"


def test_nonzero_pass_is_in_scope(minimal_oe_passk_json, tmp_path):
    """EVAL-03: Questions with pass_at_64=True are labeled in_scope."""
    from alphaapollo.eval.label_inscope import run_label_inscope
    output_path = str(tmp_path / "labels.json")
    result = run_label_inscope(minimal_oe_passk_json, output_path)
    labels_by_id = {e["id"]: e["label"] for e in result["labels"]}
    assert labels_by_id["q001"] == "in_scope"
    assert labels_by_id["q003"] == "in_scope"


def test_label_entry_schema(minimal_oe_passk_json, tmp_path):
    """EVAL-03: Label entries have id, label, pass_at_64 (float), n_correct (int)."""
    from alphaapollo.eval.label_inscope import run_label_inscope
    output_path = str(tmp_path / "labels.json")
    result = run_label_inscope(minimal_oe_passk_json, output_path)
    assert "n_in_scope" in result
    assert "n_out_scope" in result
    assert result["n_in_scope"] == 2
    assert result["n_out_scope"] == 1
    for entry in result["labels"]:
        assert "id" in entry
        assert entry["label"] in ("in_scope", "out_scope")
        assert "pass_at_64" in entry
        assert isinstance(entry["pass_at_64"], float)
        assert "n_correct" in entry
        assert isinstance(entry["n_correct"], int)

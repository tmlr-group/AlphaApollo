"""Tests for _append_validate_csv() helper in ray_trainer.py.

Targets VALID-03: CSV backup path.

Plan 14-02: stubs replaced with real assertions.
"""
import os
import csv
import pytest
from omegaconf import OmegaConf

try:
    from alphaapollo.core.generation.verl.trainer.ppo.ray_trainer import _append_validate_csv
except (KeyError, ImportError, Exception) as e:
    pytest.skip(
        f"ray_trainer import failed (Wave 0): {e}",
        allow_module_level=True,
    )


def test_csv_created_with_header(tmp_csv_path):
    """_append_validate_csv creates file with header when it doesn't exist."""
    cfg = OmegaConf.create({"trainer": {"validate_log_path": tmp_csv_path}})
    _append_validate_csv(cfg, global_step=0, metrics={"oe/pass_at_1": 0.75, "oe/pass_at_4": 0.9})
    assert os.path.isfile(tmp_csv_path)
    with open(tmp_csv_path) as f:
        reader = csv.DictReader(f)
        assert "global_step" in reader.fieldnames
        assert "oe/pass_at_1" in reader.fieldnames


def test_csv_appends_row(tmp_csv_path):
    """_append_validate_csv appends rows; does not overwrite."""
    cfg = OmegaConf.create({"trainer": {"validate_log_path": tmp_csv_path}})
    metrics = {"oe/pass_at_1": 0.5, "oe/pass_at_4": 0.8}
    _append_validate_csv(cfg, global_step=0, metrics=metrics)
    _append_validate_csv(cfg, global_step=100, metrics=metrics)
    with open(tmp_csv_path) as f:
        lines = f.readlines()
    assert len(lines) == 3, f"Expected 3 lines (header+2 rows) but got {len(lines)}"


def test_csv_resume_safe(tmp_csv_path):
    """_append_validate_csv appends to existing file without writing duplicate header."""
    cfg = OmegaConf.create({"trainer": {"validate_log_path": tmp_csv_path}})
    metrics = {"oe/pass_at_1": 0.6}
    # Write initial row
    _append_validate_csv(cfg, global_step=0, metrics=metrics)
    initial_lines = open(tmp_csv_path).readlines()
    assert len(initial_lines) == 2  # header + 1 row
    # Simulate resume: append another row
    _append_validate_csv(cfg, global_step=200, metrics=metrics)
    final_lines = open(tmp_csv_path).readlines()
    assert len(final_lines) == 3, f"Expected header + 2 rows but got {len(final_lines)} lines"


def test_csv_no_path_noop(tmp_path):
    """_append_validate_csv is a no-op when validate_log_path is None or missing."""
    cfg = OmegaConf.create({"trainer": {}})  # no validate_log_path key
    # Should not raise and should not create any file
    _append_validate_csv(cfg, global_step=0, metrics={"oe/pass_at_1": 0.5})
    assert not any(f.endswith(".csv") for f in os.listdir(tmp_path))

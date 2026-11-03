"""Compatibility glue retains Hydra's old relative configuration anchor."""

import sys
from pathlib import Path

import pytest

from alphaapollo.learning._cli_compat import invoke_hydra, legacy_config_paths


@pytest.mark.parametrize("option", ["--config-path", "-cp"])
@pytest.mark.parametrize("joined", [False, True])
def test_legacy_relative_config_path_keeps_original_module_anchor(option, joined, tmp_path):
    args = ["program", f"{option}=recipes"] if joined else ["program", option, "recipes"]
    expected = str(tmp_path / "recipes")
    actual = legacy_config_paths(args, tmp_path)
    assert actual == (
        ["program", f"{option}={expected}"] if joined else ["program", option, expected]
    )
    assert args[-1].endswith("recipes")


@pytest.mark.parametrize("path", ["pkg://recipes", "/tmp/recipes", ""])
def test_package_absolute_and_empty_paths_remain_exact(path, tmp_path):
    args = ["program", "--config-path", path]
    assert legacy_config_paths(args, tmp_path) == args


def test_unrelated_overrides_are_not_rewritten(tmp_path):
    args = ["program", "--config-dir", "relative", "alphaapollo.path=relative", "--cfg", "job"]
    assert legacy_config_paths(args, tmp_path) == args


def test_failed_parser_restores_original_argv(monkeypatch, tmp_path):
    original = ["program", "--config-path=recipes"]
    monkeypatch.setattr(sys, "argv", original)

    def fail():
        assert sys.argv == ["program", f"--config-path={tmp_path / 'recipes'}"]
        raise ValueError("invalid recipe")

    with pytest.raises(ValueError, match="invalid recipe"):
        invoke_hydra(fail, Path(tmp_path))
    assert sys.argv is original

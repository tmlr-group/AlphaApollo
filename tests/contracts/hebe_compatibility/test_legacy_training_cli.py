"""Compatibility glue retains Hydra's old relative configuration anchor."""

import sys
from pathlib import Path

import pytest

from alphaapollo.integrations.hebe.legacy_cli import (
    invoke_hydra,
    legacy_config_paths,
    legacy_off_policy_overrides,
)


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


def test_old_training_overrides_resolve_in_canonical_packaged_recipe():
    assert legacy_off_policy_overrides(
        [
            "program",
            "alphaapollo.off_policy_algo=dpo",
            "+alphaapollo.dpo.beta=0.2",
            "~alphaapollo.dpo.loss_type",
            "alphaapollo.run_name=custom",
        ]
    ) == [
        "program",
        "alphahebe.off_policy_algo=dpo",
        "+alphahebe.dpo.beta=0.2",
        "~alphahebe.dpo.loss_type",
        "alphaapollo.run_name=custom",
    ]


@pytest.mark.parametrize("option", ["--config-path", "-cp", "--config-dir", "-cd"])
@pytest.mark.parametrize("joined", [False, True])
def test_custom_recipe_keeps_its_original_training_namespace(option, joined):
    args = ["program", f"{option}=recipes"] if joined else ["program", option, "recipes"]
    args += ["alphaapollo.off_policy_algo=dpo", "alphaapollo.dpo.beta=0.2"]
    assert legacy_off_policy_overrides(args) == args


@pytest.mark.parametrize("option", ["--converter", "--load-hf"])
@pytest.mark.parametrize("joined", [False, True])
def test_obsolete_pretraining_options_fail_before_optional_provider_import(
    option, joined, monkeypatch
):
    from alphaapollo.learning.off_policy.pretrain import main_pretrain

    args = ["program", f"{option}=model"] if joined else ["program", option, "model"]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(main_pretrain, "import_module", lambda _: pytest.fail("provider imported"))
    with pytest.raises(ValueError, match="not supported by the training entry"):
        main_pretrain.main_entry()

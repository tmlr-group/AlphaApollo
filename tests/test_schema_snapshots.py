"""Base schemas remain usable without optional evaluation/training providers."""

import importlib
import json
import subprocess
import sys

import pytest

from alphaapollo import _schema_export as export


def test_component_json_schema_snapshots_are_current() -> None:
    assert export.check_snapshots() == []


def _assert_owned_resources(owners):
    for owner in owners:
        expected = {f"{name}.json" for name in owner.models}
        packaged = {
            item.name
            for item in export.schema_resource_directory(owner).iterdir()
            if item.name.endswith(".json")
        }
        assert packaged == expected


def test_all_base_snapshots_are_owned_or_named_legacy_resources() -> None:
    assert [owner.package for owner in export.SCHEMA_OWNERS] == [
        "alphacore.artifacts",
        "alphacore.execution.tools",
        "alphaapollo.records.trajectory",
    ]
    _assert_owned_resources(export.SCHEMA_OWNERS)


@pytest.mark.parametrize("integration", ["diana", "hebe"])
def test_selected_optional_schema_profile(integration):
    pytest.importorskip(f"alpha{integration}")
    assert export.check_snapshots(integrations=(integration,)) == []
    _assert_owned_resources(export.schema_owners(integrations=(integration,)))


@pytest.mark.parametrize("command", ["import", "help", "check"])
def test_base_schema_entry_does_not_import_optional_providers(command):
    code = f"""
import importlib.abc, runpy, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'alphadiana', 'alphahebe', 'torch', 'rdkit', 'mujoco'}}:
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, Guard())
if {command!r} == 'import':
    import alphaapollo._schema_export
else:
    sys.argv = ['alphaapollo._schema_export'] + (['--help'] if {command!r} == 'help' else [])
    runpy.run_module('alphaapollo._schema_export', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("integration", "extra"), [("diana", "evaluation"), ("hebe", "learning")])
def test_explicit_missing_provider_has_actionable_error(monkeypatch, integration, extra):
    def missing(name):
        raise ModuleNotFoundError("provider absent", name=f"alpha{integration}")

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ImportError, match=rf"alphaapollo\[{extra}\]"):
        export.schema_owners(integrations=(integration,))


def test_optional_profile_does_not_disguise_missing_transitive_dependency(monkeypatch):
    failure = ModuleNotFoundError("broken provider dependency", name="unrelated_dependency")

    def broken(name):
        raise failure

    monkeypatch.setattr(importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError) as caught:
        export.schema_owners(integrations=("hebe",))
    assert caught.value is failure


def test_unknown_profile_is_refused_before_loading_provider():
    with pytest.raises(ValueError, match="unknown schema integration"):
        export.schema_owners(integrations=("unknown",))


def test_core_resource_fallback_requires_absent_canonical_directory(monkeypatch, tmp_path):
    owner = export.SCHEMA_OWNERS[0]
    canonical = tmp_path / "canonical" / "json"
    legacy = tmp_path / "legacy" / "json"
    legacy.mkdir(parents=True)
    expected = export.rendered_schemas()[(owner.package, "artifact.json")]
    (legacy / "artifact.json").write_text(expected)
    directories = {owner.package: canonical, owner.legacy_resource_package: legacy}
    monkeypatch.setattr(export, "_package_schema_directory", directories.__getitem__)
    monkeypatch.setattr(export, "SCHEMA_OWNERS", (owner,))
    assert export.schema_resource_directory(owner) == legacy
    assert export.check_snapshots() == []
    canonical.mkdir(parents=True)
    assert export.schema_resource_directory(owner) == canonical
    assert export.check_snapshots() == ["alphacore.artifacts:artifact.json"]
    (canonical / "artifact.json").write_text(json.dumps({"invalid": "schema"}))
    assert export.check_snapshots() == ["alphacore.artifacts:artifact.json"]
    (canonical / "artifact.json").write_text(expected)
    assert export.check_snapshots() == []

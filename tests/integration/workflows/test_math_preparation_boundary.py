"""Data-only Math preparation and the application CLI migration."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import pytest

from alphaapollo.data_preprocess.math import prepare as math_data
from alphaapollo.data_preprocess.math.task import MathTask
from alphaapollo.workflows import prepare_math


def test_old_recipe_entry_point_explains_migration_without_creating_output(tmp_path):
    output = tmp_path / "prepared"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.data_preprocess.math.prepare",
            "--config",
            str(tmp_path / "absent.yaml"),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "python -m alphaapollo.workflows.prepare_math" in result.stderr
    assert "same arguments" in result.stderr
    assert not output.exists()
    with pytest.raises(ValueError, match="alphaapollo.workflows.prepare_math"):
        math_data.prepare(tmp_path / "absent.yaml", output)


def test_math_data_and_verifiers_import_without_loading_workflows():
    code = """
import sys
from alphaapollo.data_preprocess.math import prepare, ale_bench, algotune
from alphaapollo.data_preprocess.math.horizon_math import problem
from alphaapollo.domains.math.verification import native
assert not any(name == 'alphaapollo.workflows' or name.startswith('alphaapollo.workflows.')
               for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_data_writer_preserves_catalog_order_and_metadata_without_run_config(tmp_path):
    tasks = (
        MathTask("second", "B", {"nested": {"values": [2, 1]}}),
        MathTask("first", "A", {"optional": "present"}),
    )
    output = tmp_path / "dataset"
    data, keys, digest = math_data.write_dataset("algotune", tasks, (1, 0), output, {})
    assert keys == ("nested", "optional")
    assert [json.loads(line) for line in data.read_text().splitlines()] == [
        {"id": "first", "problem": "A", "optional": "present", "nested": None},
        {"id": "second", "problem": "B", "nested": {"values": [2, 1]}, "optional": None},
    ]
    manifest = json.loads((output / "task_manifest.json").read_text())
    assert manifest == {
        "version": 1,
        "benchmark": "algotune",
        "catalog": [
            {"task_id": 0, "official_task_id": "second"},
            {"task_id": 1, "official_task_id": "first"},
        ],
        "selected": [1, 0],
        "dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
    }
    assert digest == manifest["dataset_sha256"]
    assert {p.name for p in output.iterdir()} == {"tasks.jsonl", "task_manifest.json"}


def test_recipe_binding_failure_removes_only_the_new_preparation(tmp_path, monkeypatch):
    import yaml

    from tests.integration.workflows.test_math_integration import _run_mapping

    source = tmp_path / "recipe.yaml"
    source.write_text(yaml.safe_dump(_run_mapping(tmp_path, verifier_name="math.algotune")))
    monkeypatch.setattr(math_data, "load_catalog", lambda *args: (MathTask("one", "Problem"),))
    parse = prepare_math.parse_run_config
    calls = 0

    def reject_bound_config(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("bound configuration is invalid")
        return parse(*args, **kwargs)

    monkeypatch.setattr(prepare_math, "parse_run_config", reject_bound_config)
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="bound configuration"):
        prepare_math.prepare(source, output, indices=[0])
    assert not output.exists()
    assert source.exists()

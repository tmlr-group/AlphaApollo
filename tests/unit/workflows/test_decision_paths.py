"""Exporting a decision must preserve each resource's native path semantics."""

from pathlib import Path

import yaml

from alphaapollo.workflows import decisions
from alphaapollo.workflows.config import compose_config_mapping, load_run_config, parse_run_config

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"


def test_math_memory_seed_keeps_its_manifest_base(tmp_path):
    recipe = EXAMPLES / "math/circle_packing/configs/topk.yaml"
    raw = compose_config_mapping(recipe)
    raw["workflow"] = compose_config_mapping(recipe.parent / raw["workflow"])
    seed = tmp_path / "initial_program.py"
    seed.write_text("def constructor(): return ()")
    raw["memory"]["options"]["initial_program_path"] = seed.name
    expected = parse_run_config(raw, base_dir=tmp_path)

    decisions._anchor_manifest_paths(raw, tmp_path)
    exported = tmp_path / "selections" / "task" / "run.yaml"
    exported.parent.mkdir(parents=True)
    exported.write_text(yaml.safe_dump(raw))
    loaded = load_run_config(exported)
    assert loaded.memory == expected.memory
    assert Path(loaded.memory.options["initial_program_path"]).read_bytes() == seed.read_bytes()


def test_only_official_verifier_inputs_are_anchored(tmp_path):
    home_manifest = "~/public/task-list.json"
    data = {"dataset_root": "assets", "manifest_path": home_manifest}
    plugin_options = {"data": dict(data), "data_dir": "leave-as-configured"}
    host = {
        "dataset": {"path": "tasks.jsonl"},
        "verifiers": {
            "official": {
                "type": "custom",
                "options": {"name": "software.flashinfer_bench", "config": {"data": data}},
            },
            "plugin": {"type": "custom", "options": {"name": "external", "config": plugin_options}},
        },
    }
    decisions._anchor_manifest_paths(host, tmp_path)
    assert data["dataset_root"] == str(tmp_path / "assets")
    assert data["manifest_path"] == str(Path(home_manifest).expanduser().resolve())
    assert plugin_options["data"]["dataset_root"] == "assets"
    assert plugin_options["data"]["manifest_path"] == home_manifest
    assert plugin_options["data_dir"] == "leave-as-configured"

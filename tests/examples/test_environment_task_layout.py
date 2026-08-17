"""Repository-level contracts for task-owned environment examples."""

from __future__ import annotations

import ast
from pathlib import Path

import yaml


_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLES = _ROOT / "examples"


def test_environment_examples_are_grouped_by_task() -> None:
    assert not (_EXAMPLES / "_unowned").exists()
    expected = {
        "alfworld": ("configs/alfworld_textworld.yaml",),
        "search": (
            "configs/search.yaml",
            "prepare_search_r1_dataset.py",
            "retriever/download_search_r1.py",
            "retriever/retrieval_server.py",
            "run_retrieval_server.sh",
        ),
        "sokoban": ("configs/sokoban.yaml",),
        "webshop": ("configs/webshop_local.yaml",),
    }
    for task, relative_paths in expected.items():
        for relative_path in relative_paths:
            assert (_EXAMPLES / task / relative_path).is_file()


def test_environment_fragments_name_their_task() -> None:
    expected = {
        "search": "search",
        "sokoban": "sokoban",
        "webshop": "webshop",
    }
    for task, env_name in expected.items():
        config_name = "webshop_local.yaml" if task == "webshop" else f"{task}.yaml"
        config = yaml.safe_load(
            (_EXAMPLES / task / "configs" / config_name).read_text(encoding="utf-8")
        )
        assert config["env"]["env_name"] == env_name

    alfworld = yaml.safe_load(
        (_EXAMPLES / "alfworld/configs/alfworld_textworld.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert alfworld["env"]["type"] == "AlfredTWEnv"


def test_task_owned_python_examples_parse() -> None:
    for path in (_EXAMPLES / "search").rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_search_launcher_targets_task_local_server() -> None:
    launcher = (_EXAMPLES / "search/run_retrieval_server.sh").read_text(
        encoding="utf-8"
    )
    assert "${search_script_dir}/retriever/retrieval_server.py" in launcher


def test_docs_do_not_reference_the_removed_holding_area() -> None:
    referenced_files = [
        _ROOT / "examples/README.md",
        *(_ROOT / "docs/environments").glob("*.md"),
    ]
    for path in referenced_files:
        assert "examples/_unowned" not in path.read_text(encoding="utf-8")

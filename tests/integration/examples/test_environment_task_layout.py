"""Repository-level contracts for task-owned environment examples."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]
_EXAMPLES = _ROOT / "examples"
_TASK_PATHS = {
    "alfworld": "software/alfworld",
    "circle_packing": "math/circle_packing",
    "search": "basic/search",
    "sokoban": "software/sokoban",
    "webshop": "software/webshop",
}


def test_environment_examples_are_grouped_by_task() -> None:
    assert not (_EXAMPLES / "_unowned").exists()
    expected = {
        "alfworld": (
            "configs/alfworld.yaml",
            "configs/alfworld_textworld.yaml",
            "configs/train.yaml",
            "run_alfworld.sh",
        ),
        "circle_packing": (
            "Containerfile",
            "README.md",
            "initial_program.py",
            "run_candidate.py",
        ),
        "search": (
            "configs/search.yaml",
            "configs/train.yaml",
            "prepare_search_r1_dataset.py",
            "retriever/download_search_r1.py",
            "retriever/retrieval_server.py",
            "run_retrieval_server.sh",
            "run_search.sh",
        ),
        "sokoban": ("configs/sokoban.yaml", "configs/train.yaml", "run_sokoban.sh"),
        "webshop": (
            "configs/webshop_local.yaml",
            "configs/train.yaml",
            "run_webshop.sh",
        ),
    }
    for task, relative_paths in expected.items():
        for relative_path in relative_paths:
            assert (_EXAMPLES / _TASK_PATHS[task] / relative_path).is_file()


def test_environment_fragments_name_their_task() -> None:
    expected = {
        "alfworld": "alfworld",
        "search": "search",
        "sokoban": "sokoban",
        "webshop": "webshop",
    }
    for task, env_name in expected.items():
        config_name = {
            "alfworld": "alfworld.yaml",
            "webshop": "webshop_local.yaml",
        }.get(task, f"{task}.yaml")
        config = yaml.safe_load(
            (_EXAMPLES / _TASK_PATHS[task] / "configs" / config_name).read_text(encoding="utf-8")
        )
        assert config["env"]["env_name"] == env_name

    alfworld = yaml.safe_load(
        (_EXAMPLES / "software/alfworld/configs/alfworld_textworld.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert alfworld["env"]["type"] == "AlfredTWEnv"


def test_task_owned_python_examples_parse() -> None:
    for task in ("circle_packing", "search"):
        paths = tuple((_EXAMPLES / _TASK_PATHS[task]).rglob("*.py"))
        assert paths
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_circle_packing_image_bounds_native_thread_pools() -> None:
    containerfile = (_EXAMPLES / "math/circle_packing/Containerfile").read_text(encoding="utf-8")

    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert f"{variable}=1" in containerfile


def test_search_launcher_targets_task_local_server() -> None:
    launcher = (_EXAMPLES / "basic/search/run_retrieval_server.sh").read_text(encoding="utf-8")
    assert "${search_script_dir}/retriever/retrieval_server.py" in launcher


def test_training_launchers_are_valid_shell_and_select_task_config() -> None:
    exposed_config_keys = (
        "data.max_prompt_length",
        "actor_rollout_ref.actor.optim.lr",
        "actor_rollout_ref.rollout.tensor_model_parallel_size",
        "alphaapollo.use_invalid_action_penalty",
        "env.env_name",
        "env.history_length",
        "env.rollout.n",
        "trainer.total_training_steps",
    )
    for task in ("alfworld", "search", "sokoban", "webshop"):
        launcher_path = _EXAMPLES / _TASK_PATHS[task] / f"run_{task}.sh"
        result = subprocess.run(
            ["bash", "-n", launcher_path],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr

        launcher = launcher_path.read_text(encoding="utf-8")
        assert f'examples/{_TASK_PATHS[task]}/configs"' in launcher
        assert 'model_path="${AA_MODEL_PATH:-' in launcher
        assert 'group_size="${AA_GROUP_SIZE:-' in launcher
        assert 'total_training_steps="${AA_TOTAL_TRAINING_STEPS:-' in launcher
        assert '"$python_bin" -m alphaapollo.learning.on_policy.main_on_policy' in launcher
        for config_key in exposed_config_keys:
            assert config_key in launcher
        assert '"$@"' in launcher


def test_docs_do_not_reference_the_removed_holding_area() -> None:
    referenced_files = [
        _ROOT / "examples/README.md",
        *(_ROOT / "docs/guides/environments").glob("*.md"),
    ]
    for path in referenced_files:
        assert "examples/_unowned" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "relative_path",
    (
        "math/aime/_aime26_common.sh",
        "basic/deep_research/run_research.sh",
        "basic/search/run_search.sh",
        "software/alfworld/run_alfworld.sh",
        "software/sokoban/run_sokoban.sh",
        "software/webshop/run_webshop.sh",
    ),
)
def test_relocated_launcher_resolves_repository_root(relative_path, tmp_path) -> None:
    launcher = _EXAMPLES / relative_path
    assignment = next(
        line for line in launcher.read_text().splitlines() if line.startswith("repo_root=")
    )
    # Evaluate only the root assignment: never execute training or preparation.
    result = subprocess.run(
        [
            "bash",
            "-c",
            assignment.replace("${BASH_SOURCE[0]}", "$1") + '; printf "%s" "$repo_root"',
            "launcher-root-contract",
            str(launcher),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert Path(result.stdout) == _ROOT

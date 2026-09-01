"""Strict configuration boundary for Math search memory."""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.workflows.config import ConfigError, config_digest, parse_run_config
from alphaapollo.workflows.memory.adapter import build_workflow_memory_adapter
from alphaapollo.workflows.memory.math import MathMemoryAdapter, math_search_name


def _run_config(memory: dict[str, object]) -> dict[str, object]:
    return {
        "version": 1,
        "workflow": {
            "version": 1,
            "name": "math_topk",
            "roles": [
                {
                    "id": "solver",
                    "target": "solver",
                    "system_prompt": "write a program",
                }
            ],
            "steps": [
                {
                    "id": "solve",
                    "kind": "agent",
                    "role": "solver",
                    "output": True,
                }
            ],
            "entry_step": "solve",
            "transitions": [],
        },
        "dataset": {"path": "tasks.jsonl"},
        "runtimes": {"solver": {"type": "fake"}},
        "verifiers": {},
        "environment": {"type": "default"},
        "output": {"directory": "runs"},
        "memory": memory,
    }


def test_math_memory_options_are_json_safe_and_immutable(tmp_path: Path) -> None:
    config = parse_run_config(
        _run_config(
            {
                "adapter": "math",
                "options": {
                    "candidate_budget": 10,
                    "database": {"beam_width": 5},
                    "initial_program_path": "initial_program.py",
                },
            }
        ),
        base_dir=tmp_path,
    )

    assert config.memory is not None
    assert config.memory.adapter == "math"
    assert config.memory.options == {
        "candidate_budget": 10,
        "database": {"beam_width": 5},
        "initial_program_path": str(tmp_path / "initial_program.py"),
    }
    with pytest.raises(TypeError, match="do not support mutation"):
        config.memory.options["candidate_budget"] = 11  # type: ignore[index]


def test_math_config_digest_binds_program_content_without_checkout_path(tmp_path: Path) -> None:
    first_root = tmp_path / "checkout-a"
    second_root = tmp_path / "checkout-b"
    first_root.mkdir()
    second_root.mkdir()
    first_program = first_root / "initial_program.py"
    second_program = second_root / "initial_program.py"
    first_program.write_text("def run_packing():\n    return 1\n", encoding="utf-8")
    second_program.write_text(first_program.read_text(encoding="utf-8"), encoding="utf-8")
    memory = {
        "adapter": "math",
        "options": {
            "candidate_budget": 10,
            "initial_program_path": "initial_program.py",
        },
    }

    first = parse_run_config(_run_config(memory), base_dir=first_root)
    second = parse_run_config(_run_config(memory), base_dir=second_root)

    assert config_digest(first) == config_digest(second)

    second_program.write_text("def run_packing():\n    return 2\n", encoding="utf-8")
    changed = parse_run_config(_run_config(memory), base_dir=second_root)

    assert config_digest(changed) != config_digest(first)


def test_math_memory_does_not_accept_a_parallel_method_selector(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="workflow name"):
        parse_run_config(
            _run_config(
                {
                    "adapter": "math",
                    "options": {"method": "beam_search"},
                }
            ),
            base_dir=tmp_path,
        )


def test_math_workflow_name_is_the_only_algorithm_selector() -> None:
    assert math_search_name("math_topk") == "topk"
    assert math_search_name("math_best_of_n") == "best_of_n"
    assert math_search_name("math_beam_search") == "beam_search"
    assert math_search_name("math_openevolve_native") == "openevolve_native"
    assert math_search_name("math_adaevolve") == "adaevolve"

    with pytest.raises(ValueError, match="supported Math workflow"):
        math_search_name("math_gepa_native")
    with pytest.raises(ValueError, match="supported Math workflow"):
        math_search_name("math_evox")


def test_builtin_factory_registers_math_without_importing_skydiscover() -> None:
    adapter = build_workflow_memory_adapter("math")

    assert isinstance(adapter, MathMemoryAdapter)

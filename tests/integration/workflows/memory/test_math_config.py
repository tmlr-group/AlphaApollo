"""Strict configuration boundary for Math search memory."""

from __future__ import annotations

from pathlib import Path

import pytest

from alphaapollo.workflows.config import ConfigError, config_digest, parse_run_config
from alphaapollo.workflows.memory.adapter import build_workflow_memory_adapter
from alphaapollo.workflows.memory.math import MathMemoryAdapter, math_search_name
from alphaapollo.workflows.resources import compose_resources, validate_composition_config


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
        "runtimes": {
            "solver": {
                "type": "alphaapollo",
                "options": {
                    "backend": {"type": "fake"},
                    "model": "offline-model",
                    "sampling": {"temperature": 0.0, "max_tokens": 64},
                    "max_turns": 1,
                },
            }
        },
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


def test_math_composition_requires_circle_packing_before_resource_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_program = tmp_path / "initial_program.py"
    initial_program.write_text("def run_packing():\n    return 1\n", encoding="utf-8")
    config = parse_run_config(
        _run_config(
            {
                "adapter": "math",
                "options": {"initial_program_path": str(initial_program)},
            }
        ),
        base_dir=tmp_path,
    )

    created = False

    def must_not_create(*_args: object, **_kwargs: object) -> object:
        nonlocal created
        created = True
        raise AssertionError("runtime must not be created for invalid MathMemory config")

    monkeypatch.setattr(
        "alphaapollo.workflows.setup.resources.runtime._build_runtime", must_not_create
    )

    with pytest.raises(ConfigError, match="environment.type='circle_packing'"):
        compose_resources(config)

    assert created is False


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"candidate_budget": 0}, "candidate_budget"),
        ({}, "initial_program_path"),
    ],
)
def test_math_composition_rejects_invalid_root_options(
    tmp_path: Path,
    options: dict[str, object],
    message: str,
) -> None:
    raw = _run_config({"adapter": "math", "options": options})
    raw["environment"] = {"type": "circle_packing"}
    config = parse_run_config(raw, base_dir=tmp_path)

    with pytest.raises(ConfigError, match=message):
        validate_composition_config(config)


def test_math_composition_rejects_unsupported_workflow(tmp_path: Path) -> None:
    initial_program = tmp_path / "initial_program.py"
    initial_program.write_text("def run_packing():\n    return 1\n", encoding="utf-8")
    raw = _run_config(
        {
            "adapter": "math",
            "options": {"initial_program_path": str(initial_program)},
        }
    )
    workflow = raw["workflow"]
    assert isinstance(workflow, dict)
    workflow["name"] = "math_gepa_native"
    raw["environment"] = {"type": "circle_packing"}
    config = parse_run_config(raw, base_dir=tmp_path)

    with pytest.raises(ConfigError, match="supported Math workflow"):
        validate_composition_config(config)


def test_math_composition_rejects_non_agent_steps(tmp_path: Path) -> None:
    initial_program = tmp_path / "initial_program.py"
    initial_program.write_text("def run_packing():\n    return 1\n", encoding="utf-8")
    raw = _run_config(
        {
            "adapter": "math",
            "options": {"initial_program_path": str(initial_program)},
        }
    )
    workflow = raw["workflow"]
    assert isinstance(workflow, dict)
    workflow["roles"].append(  # type: ignore[union-attr]
        {
            "id": "judge",
            "target": "judge",
            "system_prompt": "judge",
            "output_format": "json",
        }
    )
    workflow["steps"][0]["output"] = False  # type: ignore[index]
    workflow["steps"].append(  # type: ignore[union-attr]
        {"id": "judge", "kind": "verifier", "role": "judge", "output": True}
    )
    workflow["transitions"] = [{"source": "solve", "target": "judge"}]
    raw["verifiers"] = {"judge": {"type": "lean4"}}
    raw["environment"] = {"type": "circle_packing"}
    config = parse_run_config(raw, base_dir=tmp_path)

    with pytest.raises(ConfigError, match="agent-only workflow"):
        validate_composition_config(config)


def test_math_composition_rejects_unknown_database_options(tmp_path: Path) -> None:
    pytest.importorskip("skydiscover")
    initial_program = tmp_path / "initial_program.py"
    initial_program.write_text("def run_packing():\n    return 1\n", encoding="utf-8")
    raw = _run_config(
        {
            "adapter": "math",
            "options": {
                "initial_program_path": str(initial_program),
                "database": {"unknown_option": True},
            },
        }
    )
    raw["environment"] = {"type": "circle_packing"}
    config = parse_run_config(raw, base_dir=tmp_path)

    with pytest.raises(ConfigError, match="unknown topk database options"):
        validate_composition_config(config)


def test_builtin_factory_registers_math_without_importing_skydiscover() -> None:
    adapter = build_workflow_memory_adapter("math")

    assert isinstance(adapter, MathMemoryAdapter)


@pytest.mark.parametrize("run_id", ["first-run", "second-run"])
def test_math_cross_run_is_rejected_before_resources_or_search_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_id: str
) -> None:
    raw = _run_config(
        {
            "adapter": "math",
            "mode": "persistent",
            "cross_run": True,
            "persistent_backend": "sqlite",
            "persistent_config": {"path": str(tmp_path / "memory.sqlite")},
        }
    )
    raw["environment"] = {"type": "circle_packing"}
    config = parse_run_config(raw, base_dir=tmp_path)

    def must_not_create(*_args: object, **_kwargs: object) -> object:
        pytest.fail("unsupported cross-run memory must fail before resource construction")

    monkeypatch.setattr(
        "alphaapollo.workflows.setup.resources.runtime._build_runtime", must_not_create
    )
    monkeypatch.setattr(
        "alphaapollo.workflows.memory.math._load_skydiscover_prompt_builder", must_not_create
    )
    with pytest.raises(ConfigError, match="cross_run.*false"):
        compose_resources(config)

    from alphaapollo.workflows.memory.math import MathMemorySession

    with pytest.raises(ValueError, match="cross_run.*false"):
        MathMemorySession(
            config.memory,
            workflow_name="math_topk",
            run_id=run_id,
            journal_path=tmp_path / f"{run_id}.jsonl",
            environment_factory=must_not_create,
            runtime=object(),
        )
    assert not (tmp_path / f"{run_id}.jsonl").exists()
    assert not (tmp_path / "memory.sqlite").exists()

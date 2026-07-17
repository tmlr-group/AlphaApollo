from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.environment import Env, EnvStepOutput

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_legacy_env(relative_path: str) -> type[Env]:
    """Load a compatibility module without importing the heavy legacy package.

    ``alphaapollo.core.environments.__init__`` eagerly imports optional training
    dependencies such as ``fire``. The shim itself is dependency-free, so this
    unit test loads that file directly. Full-package imports remain a separate
    installed-environment regression gate.
    """

    path = _REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(f"_compat_{path.parent.name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Env


class _StringEnv(Env[str, str]):
    def __init__(self) -> None:
        self.closed = False

    def init(self, *kwargs: Any) -> tuple[str, dict[str, Any]]:
        return "initial", {"kwargs": kwargs}

    def step(self, action: str) -> EnvStepOutput:
        return {
            "observations": action.upper(),
            "reward": 1.0,
            "done": True,
            "metadata": None,
        }

    def close(self) -> None:
        self.closed = True


def test_legacy_paths_reexport_the_same_env_type() -> None:
    training_env = _load_legacy_env(
        "alphaapollo/core/environments/informal_math_training/core.py"
    )
    evolving_env = _load_legacy_env(
        "alphaapollo/core/environments/informal_math_evolving/core.py"
    )
    assert training_env is Env
    assert evolving_env is Env


def test_contract_preserves_init_step_close_and_context_manager() -> None:
    env = _StringEnv()
    with env as active:
        assert active is env
        assert active.init("seed") == ("initial", {"kwargs": ("seed",)})
        assert active.step("answer") == {
            "observations": "ANSWER",
            "reward": 1.0,
            "done": True,
            "metadata": None,
        }
    assert env.closed is True


def test_base_methods_fail_loud_except_idempotent_close() -> None:
    env: Env[Any, Any] = Env()
    with pytest.raises(NotImplementedError):
        env.init()
    with pytest.raises(NotImplementedError):
        env.step(None)
    assert env.close() is None


def test_contract_does_not_invent_reset() -> None:
    assert not hasattr(Env, "reset")


def test_step_output_preserves_legacy_required_keys() -> None:
    assert EnvStepOutput.__required_keys__ == {
        "observations",
        "reward",
        "done",
        "metadata",
    }

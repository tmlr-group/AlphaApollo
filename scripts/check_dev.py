"""Explicit offline inference-development checks, not the full CPU suite."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _present(spec: str, root: Path = ROOT) -> bool:
    target = spec.removeprefix("--deselect=").split("::", 1)[0]
    return (root / target).exists()


TESTS = [
    spec
    for spec in (
        "tests/integration/task_service",
        "tests/contracts/installation/test_development.py",
        "tests/unit/common/generation/test_base.py",
        "tests/unit/common/generation/test_openai_compatible.py",
        "tests/unit/common/generation/test_chat_stream.py",
        "tests/unit/common/execution/test_process_group.py",
        "tests/unit/common/generation/test_review_hardening.py",
        "tests/unit/common/generation/test_local_profile.py",
        "tests/unit/common/generation/test_local_probe.py",
        "tests/unit/common/prompts/test_prompts.py",
        "tests/integration/workflows/resources/test_composition_contract.py",
        "tests/integration/workflows/core/test_config.py",
        "tests/integration/workflows/test_public_execution.py",
        "tests/integration/workflows/test_main.py::test_injected_fake_run_preserves_order_persists_and_cleans_up",
    )
    if _present(spec)
]
# These checks exercise separately installed providers in the full CPU suite.
CPU_PROVIDER_TESTS = [
    spec
    for spec in (
        "--deselect=tests/unit/common/generation/test_local_profile.py::"
        "test_bounded_sampler_admits_local_profile",
        "--deselect=tests/integration/workflows/core/test_config.py::"
        "test_bio_grading_group_parses_without_enabling_generic_execution",
    )
    if _present(spec)
]
LINT_PATHS = [
    path
    for path in (
        "alphaapollo/task_service",
        "alphaapollo/execution.py",
        "tests/integration/task_service",
        "scripts/doctor.py",
        "scripts/check_dev.py",
        "scripts/check_package.py",
        "scripts/check_wheel.py",
        "scripts/check_workbench.py",
        "scripts/check_model_lifecycle.py",
        "examples/basic/local_inference",
        "tests/contracts/installation/test_development.py",
        "alphaapollo/reasoning/agents/model",
        "alphaapollo/tool_execution/tools/readonly.py",
        "alphaapollo/tool_execution/tools/scoped.py",
        "alphaapollo/tool_execution/tools/approved_python.py",
        "alphaapollo/tool_execution/sandbox/approved_python.py",
        "alphaapollo/tool_execution/control.py",
        "alphaapollo/tool_execution/environments/default/bridge.py",
        "alphaapollo/tool_execution/environments/default/_environment.py",
        "alphaapollo/reasoning/agents/alphaapollo_agent_runtime.py",
        "alphaapollo/prompts",
        "alphaapollo/workflows",
        *[path.split("::")[0] for path in TESTS[1:]],
    )
    if _present(path)
]


def run_checks(checks: list[list[str]], root: Path = ROOT) -> int:
    started = time.monotonic()
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.defpath)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    for args in checks:
        print("+ " + " ".join(args), flush=True)
        result = subprocess.run(args, cwd=root, env=env, check=False)
        if result.returncode:
            print(f"FAILED ({result.returncode}): {' '.join(args)}", flush=True)
            print(f"Elapsed: {time.monotonic() - started:.2f}s")
            return result.returncode if result.returncode > 0 else 1
    print(f"Fast checks passed in {time.monotonic() - started:.2f}s", flush=True)
    return 0


def main() -> int:
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="apollo-fast-") as directory:
        checks = [
            [py, "-m", "pip", "check"],
            [py, "-m", "ruff", "check", *LINT_PATHS],
            [py, "-m", "ruff", "format", "--check", *LINT_PATHS],
            [py, "-m", "alphaapollo.workflows.main", "--help"],
            [
                py,
                "scripts/check_package.py",
                "--recipe",
                "examples/basic/local_inference/workflow.yaml",
                "--output",
                directory,
                "--expect-source",
                str(ROOT),
            ],
            [py, "-m", "pytest", "-q", "-ra", *CPU_PROVIDER_TESTS, *TESTS],
            ["git", "diff", "--check"],
        ]
        return run_checks(checks)


if __name__ == "__main__":
    raise SystemExit(main())

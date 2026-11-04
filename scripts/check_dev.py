"""Explicit offline inference-development checks, not the full CPU suite."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = [
    "tests/workbench",
    "tests/installation/test_development.py",
    "tests/common/generation/test_base.py",
    "tests/common/generation/test_openai_compatible.py",
    "tests/common/generation/test_chat_stream.py",
    "tests/common/execution/test_process_group.py",
    "tests/common/generation/test_review_hardening.py",
    "tests/common/generation/test_local_profile.py",
    "tests/common/prompts/test_prompts.py",
    "tests/workflows/resources/test_composition_contract.py",
    "tests/workflows/core/test_config.py",
    "tests/workflows/test_run_end_to_end.py",
    "tests/workflows/test_public_execution.py",
    "tests/workflows/test_main.py::test_injected_fake_run_preserves_order_persists_and_cleans_up",
]
LINT_PATHS = [
    "alphaapollo/workbench",
    "alphaapollo/execution.py",
    "tests/workbench",
    "scripts/doctor.py",
    "scripts/check_dev.py",
    "scripts/check_package.py",
    "scripts/check_wheel.py",
    "scripts/check_workbench.py",
    "scripts/check_model_lifecycle.py",
    "examples/local_inference",
    "tests/installation/test_development.py",
    "alphaapollo/common/generation",
    "alphaapollo/common/execution/tools/readonly.py",
    "alphaapollo/common/execution/tools/scoped.py",
    "alphaapollo/common/execution/tools/approved_python.py",
    "alphaapollo/common/execution/sandbox/approved_python.py",
    "alphaapollo/common/execution/control.py",
    "alphaapollo/common/execution/process_group.py",
    "alphaapollo/common/execution/sandbox/_podman/runner.py",
    "alphaapollo/common/environment/default/bridge.py",
    "alphaapollo/common/environment/default/_environment.py",
    "alphaapollo/reasoning/runtime/alphaapollo_agent_runtime.py",
    "alphaapollo/common/prompts",
    "alphaapollo/workflows",
    *[path.split("::")[0] for path in TESTS[1:]],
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
                "examples/local_inference/workflow.yaml",
                "--output",
                directory,
                "--expect-source",
                str(ROOT),
            ],
            [py, "-m", "pytest", "-q", "-ra", *TESTS],
            ["git", "diff", "--check"],
        ]
        return run_checks(checks)


if __name__ == "__main__":
    raise SystemExit(main())

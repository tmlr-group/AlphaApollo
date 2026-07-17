from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_COMMON_ROOT = Path(__file__).resolve().parents[2] / "alphaapollo" / "common"
_SCHEMA_ROOT = Path(__file__).resolve().parents[2] / "alphaapollo" / "schema"
_FORBIDDEN_PRODUCT_PREFIXES = {
    "alphaapollo.reasoning",
    "alphaapollo.learning",
    "alphaapollo.evolving",
}


def test_common_has_no_product_line_imports() -> None:
    violations: list[str] = []
    for path in _COMMON_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in _FORBIDDEN_PRODUCT_PREFIXES
                ):
                    violations.append(f"{path.relative_to(_COMMON_ROOT)}: {name}")
    assert violations == []


def test_schema_has_no_common_product_or_runtime_imports() -> None:
    forbidden = {
        "alphaapollo.common",
        "alphaapollo.reasoning",
        "alphaapollo.learning",
        "alphaapollo.evolving",
        "verl",
        "torch",
        "ray",
        "vllm",
        "sglang",
    }
    violations: list[str] = []
    for path in _SCHEMA_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if any(
                    name == prefix or name.startswith(prefix + ".")
                    for prefix in forbidden
                ):
                    violations.append(f"{path.relative_to(_SCHEMA_ROOT)}: {name}")
    assert violations == []


def test_common_imports_without_gpu_or_provider_packages() -> None:
    script = """
import sys
for name in ('openai', 'torch', 'ray', 'verl', 'vllm', 'sglang'):
    sys.modules[name] = None
import alphaapollo.common
import alphaapollo.common.environment
import alphaapollo.common.execution
import alphaapollo.common.generation
import alphaapollo.common.trajectory
import alphaapollo.schema
print('OK')
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"

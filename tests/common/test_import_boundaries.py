from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_ROOT = _PROJECT_ROOT / "alphaapollo"
_COMMON_ROOT = _PACKAGE_ROOT / "common"
_SCHEMA_ROOT = _PACKAGE_ROOT / "schema"
_PRODUCTS = ("reasoning", "learning", "evolving")
_PRODUCT_PREFIXES = {f"alphaapollo.{name}" for name in _PRODUCTS}


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def _find_violations(root: Path, forbidden: set[str]) -> list[str]:
    violations: list[str] = []
    for path in root.rglob("*.py"):
        for name in _imports(path):
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                violations.append(f"{path.relative_to(_PACKAGE_ROOT)}: {name}")
    return violations


def test_target_packages_are_real_and_importable() -> None:
    targets = (
        "alphaapollo.reasoning",
        "alphaapollo.learning",
        "alphaapollo.evolving",
        "alphaapollo.workflows",
        "alphaapollo.common.execution.tools",
        "alphaapollo.common.execution.sandbox",
        "alphaapollo.common.execution.workspace",
    )
    for name in targets:
        module = importlib.import_module(name)
        assert Path(module.__file__).name == "__init__.py"


def test_common_has_no_product_line_imports() -> None:
    assert _find_violations(_COMMON_ROOT, _PRODUCT_PREFIXES) == []


def test_schema_has_no_common_product_or_runtime_imports() -> None:
    forbidden = {
        "alphaapollo.common",
        *_PRODUCT_PREFIXES,
        "alphaapollo.workflows",
        "verl",
        "torch",
        "ray",
        "vllm",
        "sglang",
    }
    assert _find_violations(_SCHEMA_ROOT, forbidden) == []


def test_product_lines_do_not_import_sibling_policy_or_workflows() -> None:
    for product in _PRODUCTS:
        forbidden = {prefix for prefix in _PRODUCT_PREFIXES if prefix != f"alphaapollo.{product}"}
        forbidden.add("alphaapollo.workflows")
        assert _find_violations(_PACKAGE_ROOT / product, forbidden) == []


def test_lower_layers_do_not_import_workflows() -> None:
    for root in (_SCHEMA_ROOT, _COMMON_ROOT, *(_PACKAGE_ROOT / name for name in _PRODUCTS)):
        assert _find_violations(root, {"alphaapollo.workflows"}) == []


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

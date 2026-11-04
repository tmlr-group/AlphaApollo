"""Pin the stable-facade shape for every module split into a private package.

`.agents/skills/write-clear-code/references/patterns.md` states the three rules
that make the pattern work: the facade holds only re-exports, the implementations
live in a sibling `_<facade>` package, and the split is recorded in the owning
package's README module map. Identity checks here and beside domain tests pin
canonical implementations. Static guards cover thin facades; fresh-interpreter
checks cover lazy VLA exports.
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.common.execution._workspace.export import WorkspaceExporter as SplitExporter
from alphaapollo.common.execution._workspace.lease import WorkspaceLease as SplitLease
from alphaapollo.common.execution._workspace.snapshot import (
    WorkspaceSnapshotter as SplitSnapshotter,
)
from alphaapollo.common.execution._workspace.store import ArtifactStore as SplitArtifactStore
from alphaapollo.common.execution._workspace.store import (
    InMemoryArtifactStore as SplitInMemoryArtifactStore,
)
from alphaapollo.common.execution._workspace.verifier import (
    VerifierWorkspace as SplitVerifierWorkspace,
)
from alphaapollo.common.execution.workspace import (
    ArtifactStore,
    InMemoryArtifactStore,
    VerifierWorkspace,
    WorkspaceExporter,
    WorkspaceLease,
    WorkspaceSnapshotter,
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "alphaapollo"
_COMMON_ROOT = _PACKAGE_ROOT / "common"


_README = _COMMON_ROOT / "README.md"


_FACADES = (
    "environment/default/environment.py",
    "execution/session.py",
    "execution/tools/builtins/shell.py",
    "execution/workspace.py",
    "trajectory/recorder.py",
)

# The recorder's implementation facade moved intact; its old path is now an
# exact module alias. Keep every structural guard on the canonical facade.
_RELOCATED_FACADES = {
    "trajectory/recorder.py": "alphaapollo.records.trajectory.recorder",
}


def _module_name(relative: str) -> str:
    return _RELOCATED_FACADES.get(
        relative, "alphaapollo.common." + relative.removesuffix(".py").replace("/", ".")
    )


def _facade_path(relative: str) -> Path:
    return _PACKAGE_ROOT.parent / (_module_name(relative).replace(".", "/") + ".py")


def _facade_body(relative: str) -> tuple[list[ast.stmt], list[str]]:
    """Return the statements that are not re-exports, and the exported names."""

    tree = ast.parse(_facade_path(relative).read_text(encoding="utf-8"))
    other: list[ast.stmt] = []
    exported: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom):
            continue
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Assign) and [
            target.id for target in node.targets if isinstance(target, ast.Name)
        ] == ["__all__"]:
            exported = [element.value for element in node.value.elts]  # type: ignore[attr-defined]
            continue
        other.append(node)
    return other, exported


@pytest.mark.parametrize("relative", _FACADES)
def test_facade_contains_only_reexports(relative: str) -> None:
    other, exported = _facade_body(relative)
    assert [f"{type(node).__name__} at line {node.lineno}" for node in other] == []
    assert exported, f"{relative} must declare __all__"


@pytest.mark.parametrize("relative", _FACADES)
def test_facade_exports_exactly_what_it_imports(relative: str) -> None:
    tree = ast.parse(_facade_path(relative).read_text(encoding="utf-8"))
    imported = sorted(
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    )
    _, exported = _facade_body(relative)
    assert sorted(exported) == imported


@pytest.mark.parametrize("relative", _FACADES)
def test_facade_implementations_live_in_a_private_sibling_package(relative: str) -> None:
    module = importlib.import_module(_module_name(relative))
    private = "_" + Path(relative).stem
    owners = {
        getattr(getattr(module, name), "__module__", "")
        for name in module.__all__
        if hasattr(getattr(module, name), "__module__")
    }
    # A facade may also re-export a lower-level primitive that another module
    # canonically owns (``shell.py`` re-exports ``execution.output``); what must
    # not happen is a public name owned by the facade module itself.
    assert _module_name(relative) not in owners
    assert any(private in owner.split(".") for owner in owners), owners


@pytest.mark.parametrize("relative", _FACADES)
def test_facade_is_recorded_in_the_common_module_map(relative: str) -> None:
    assert relative in _README.read_text(encoding="utf-8")


def _is_recorder_alias(source: str) -> bool:
    tree = ast.parse(source)
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    expected = ast.parse(
        "import sys as _sys\n"
        "from importlib import import_module as _import_module\n"
        '_sys.modules[__name__] = _import_module("alphaapollo.records.trajectory.recorder")\n'
    )
    return ast.dump(ast.Module(body=body, type_ignores=[])) == ast.dump(expected)


def test_relocated_recorder_keeps_exact_legacy_module_alias() -> None:
    assert _is_recorder_alias((_COMMON_ROOT / "trajectory/recorder.py").read_text())
    old = importlib.import_module("alphaapollo.common.trajectory.recorder")
    canonical = importlib.import_module("alphaapollo.records.trajectory.recorder")
    assert old is canonical
    assert old.__all__
    for name in old.__all__:
        assert getattr(old, name) is getattr(canonical, name)


@pytest.mark.parametrize("mutation", ["wrong_owner", "added_behavior"])
def test_relocated_recorder_guard_rejects_wrong_owner_or_behavior(mutation: str) -> None:
    source = (_COMMON_ROOT / "trajectory/recorder.py").read_text()
    if mutation == "wrong_owner":
        source = source.replace(
            "alphaapollo.records.trajectory.recorder", "alphaapollo.records.workflow"
        )
    else:
        source += "\ndef record_again():\n    return None\n"
    assert not _is_recorder_alias(source)


def test_star_import_preserves_all_public_object_identities(tmp_path: Path) -> None:
    # Use a fresh interpreter: other tests may already have resolved the facade.
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import alphaapollo.common.generation.vla as vla
from alphaapollo.common.generation.vla import PublicVLAAdapter
from alphacore.generation.vla.base import PublicVLAAdapter as CorePublicVLAAdapter
assert PublicVLAAdapter is CorePublicVLAAdapter
assert 'numpy' not in sys.modules
assert 'alphaapollo.reasoning' not in sys.modules
assert 'alphaapollo.common.generation.vla.adapters' not in sys.modules
assert set(vla.__all__) <= set(dir(vla))
from alphaapollo.common.generation.vla import *
from alphaapollo.common.generation.vla import adapters, base, openpi, result
expected = {name: getattr(adapters, name) for name in adapters.__all__}
expected.update(
    VLAPolicy=base.VLAPolicy,
    PublicVLAAdapter=base.PublicVLAAdapter,
    OpenPIClientPolicy=openpi.OpenPIClientPolicy,
    VLAResult=result.VLAResult,
)
assert set(vla.__all__) == set(expected)
for name, implementation in expected.items():
    assert globals()[name] is implementation, name
    assert getattr(vla, name) is implementation, name
    assert vars(vla)[name] is implementation, name
assert not hasattr(vla, 'unknown_export')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(Path(__file__).resolve().parents[2])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_openpi_alias_and_benchmark_adapters_use_public_contract() -> None:
    from alphaapollo.common.generation.vla import (
        LiberoOpenPIAdapter,
        PublicVLAAdapter,
        RoboCasaOpenPIAdapter,
    )
    from alphaapollo.common.generation.vla.adapters._openpi import OpenPIAdapterProtocol

    assert OpenPIAdapterProtocol is PublicVLAAdapter
    assert issubclass(LiberoOpenPIAdapter, PublicVLAAdapter)
    assert issubclass(RoboCasaOpenPIAdapter, PublicVLAAdapter)


def test_workspace_facade_reexports_split_implementations() -> None:
    assert ArtifactStore is SplitArtifactStore
    assert InMemoryArtifactStore is SplitInMemoryArtifactStore
    assert WorkspaceLease is SplitLease
    assert WorkspaceSnapshotter is SplitSnapshotter
    assert WorkspaceExporter is SplitExporter
    assert VerifierWorkspace is SplitVerifierWorkspace


@pytest.mark.parametrize(
    ("relative", "owner"),
    [
        ("execution/sandbox/podman.py", "alphacore.execution.sandbox.podman"),
        ("execution/tools/builtins/files.py", "alphacore.execution.tools.builtins.files"),
    ],
)
def test_core_facades_are_exact_module_aliases(relative: str, owner: str) -> None:
    tree = ast.parse((_COMMON_ROOT / relative).read_text(encoding="utf-8"))
    expected = ast.parse(
        "import importlib\nimport sys\nsys.modules[__name__] = importlib.import_module("
        + repr(owner)
        + ")\n"
    )
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    assert ast.dump(ast.Module(body=body, type_ignores=[])) == ast.dump(expected)
    facade = importlib.import_module(_module_name(relative))
    provider = importlib.import_module(owner)
    assert facade is provider
    assert facade.__all__
    for name in facade.__all__:
        assert getattr(facade, name) is getattr(provider, name)
    assert relative in _README.read_text(encoding="utf-8")

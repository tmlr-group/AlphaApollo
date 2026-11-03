"""Apollo supplies policy while imported execution mechanisms have one owner."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "suffix",
    [
        "tools.schemas",
        "tools.mcp_content",
        "tools.web._http",
        "tools.web._pdf",
        "tools.builtins.files",
        "tools.builtins._files.tools",
        "tools.builtins._files.command",
        "tools.builtins._files.worker",
        "tools.builtins._shell.bash",
        "output",
        "process_group",
        "sandbox.local",
        "sandbox.podman",
        "sandbox._podman.backend",
        "sandbox._podman.cli",
        "sandbox._podman.runner",
        "sandbox._podman.transfer",
    ],
)
def test_mechanism_module_has_exact_core_identity(suffix):
    assert import_module(f"alphaapollo.common.execution.{suffix}") is import_module(
        f"alphacore.execution.{suffix}"
    )


def test_records_and_profiles_preserve_exact_core_types():
    from alphacore.execution.sandbox.base import SandboxProfile
    from alphacore.execution.tools import base as core

    from alphaapollo.common.execution.sandbox.base import PYTHON_DEFAULT
    from alphaapollo.common.execution.tools import base as apollo

    for name in ("ExecutionContext", "ToolRequest", "ToolResponse", "ToolError", "ToolSpec"):
        assert getattr(apollo, name) is getattr(core, name)
    assert type(PYTHON_DEFAULT) is SandboxProfile
    assert not hasattr(core, "list_tool_specs")


def test_apollo_still_selects_catalog_and_lifecycle_defaults():
    from alphacore.execution.sandbox.base import SandboxLifecycleManager as CoreLifecycle
    from alphacore.execution.tools.registry import ToolCatalog as CoreCatalog

    from alphaapollo.common.execution.sandbox.base import PYTHON_DEFAULT, SandboxLifecycleManager
    from alphaapollo.common.execution.tools.base import PUBLIC_TOOL_IDS
    from alphaapollo.common.execution.tools.registry import ToolCatalog

    catalog = ToolCatalog()
    assert isinstance(catalog, CoreCatalog)
    assert tuple(item.tool_id for item in catalog.list_specs()) == PUBLIC_TOOL_IDS
    manager = SandboxLifecycleManager(backend_factory=lambda _: None)
    assert isinstance(manager, CoreLifecycle)
    assert manager.default_profile is PYTHON_DEFAULT


def test_workspace_and_native_facade_share_canonical_artifact_store():
    from alphacore.artifacts.store import ArtifactStore, InMemoryArtifactStore

    from alphaapollo import native_runtime
    from alphaapollo.common.execution import workspace

    assert workspace.ArtifactStore is ArtifactStore
    assert workspace.InMemoryArtifactStore is InMemoryArtifactStore
    assert native_runtime.ArtifactStore is ArtifactStore


def test_model_media_bounds_have_one_canonical_owner():
    from alphacore import media

    from alphaapollo.common.environment import model_content

    assert model_content is media

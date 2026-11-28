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
def test_mechanism_module_has_core_owner_and_no_apollo_forwarder(suffix):
    module = import_module(f"alphacore.execution.{suffix}")
    canonical_suffix = "tools.builtins.bash" if suffix == "tools.builtins._shell.bash" else suffix
    canonical_name = f"alphacore.execution.{canonical_suffix}"
    assert module is import_module(canonical_name)
    assert module.__name__ == canonical_name
    with pytest.raises(ModuleNotFoundError):
        import_module(f"alphaapollo.tool_execution.{suffix}")


def test_records_and_profiles_preserve_exact_core_types():
    from alphacore.execution.sandbox.base import SandboxProfile
    from alphacore.execution.tools import base as core

    from alphaapollo.tool_execution.sandbox.base import PYTHON_DEFAULT
    from alphaapollo.tool_execution.tools import base as apollo

    for name in ("ExecutionContext", "ToolRequest", "ToolResponse", "ToolError", "ToolSpec"):
        assert getattr(apollo, name) is getattr(core, name)
    assert type(PYTHON_DEFAULT) is SandboxProfile
    assert not hasattr(core, "list_tool_specs")


def test_apollo_still_selects_catalog_and_lifecycle_defaults():
    from alphacore.execution.sandbox.base import SandboxLifecycleManager as CoreLifecycle
    from alphacore.execution.tools.registry import ToolCatalog as CoreCatalog

    from alphaapollo.tool_execution.sandbox.base import PYTHON_DEFAULT, SandboxLifecycleManager
    from alphaapollo.tool_execution.tools.base import PUBLIC_TOOL_IDS
    from alphaapollo.tool_execution.tools.registry import ToolCatalog

    catalog = ToolCatalog()
    assert isinstance(catalog, CoreCatalog)
    assert tuple(item.tool_id for item in catalog.list_specs()) == PUBLIC_TOOL_IDS
    manager = SandboxLifecycleManager(backend_factory=lambda _: None)
    assert isinstance(manager, CoreLifecycle)
    assert manager.default_profile is PYTHON_DEFAULT


def test_workspace_and_native_facade_share_canonical_artifact_store():
    from alphacore.artifacts.store import ArtifactStore, InMemoryArtifactStore

    from alphaapollo import native_runtime
    from alphaapollo.tool_execution import workspace

    assert workspace.ArtifactStore is ArtifactStore
    assert workspace.InMemoryArtifactStore is InMemoryArtifactStore
    assert native_runtime.ArtifactStore is ArtifactStore


def test_model_media_bounds_are_defined_in_core():
    from alphacore import media
    from alphacore.model_content import content_limits

    assert media is content_limits
    assert media.__name__ == "alphacore.model_content.content_limits"
    assert "/alphacore/model_content/content_limits.py" in media.__file__
    with pytest.raises(ModuleNotFoundError):
        import_module("alphaapollo.tool_execution.environments.model_content")

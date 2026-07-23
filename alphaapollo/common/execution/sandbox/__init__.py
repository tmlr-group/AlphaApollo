"""Sandbox execution substrate."""

from alphaapollo.common.execution.sandbox.protocols import (
    SandboxBackend,
    SandboxLifecycle,
    Snapshotter,
)

__all__ = ["SandboxBackend", "SandboxLifecycle", "Snapshotter"]

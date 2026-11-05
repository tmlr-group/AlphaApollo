"""Sandbox mechanisms are Core-owned; Apollo retains its selection policy."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "alphaapollo.tool_execution.backends",
        "alphaapollo.tool_execution.sandbox.local",
        "alphaapollo.tool_execution.sandbox.podman",
        "alphaapollo.tool_execution.sandbox.docker",
    ],
)
def test_retired_sandbox_forwarders_are_not_importable(name):
    with pytest.raises(ModuleNotFoundError):
        import_module(name)


def test_backend_implementations_and_apollo_policy_have_separate_owners():
    from alphacore.execution.sandbox.docker import DockerBackend
    from alphacore.execution.sandbox.local import LocalSubprocessBackend
    from alphacore.execution.sandbox.podman import PodmanBackend

    from alphaapollo.tool_execution.sandbox import SandboxManager

    assert all(
        implementation.__module__.startswith("alphacore.execution.sandbox.")
        for implementation in (DockerBackend, LocalSubprocessBackend, PodmanBackend)
    )
    assert SandboxManager.__module__ == "alphaapollo.tool_execution.sandbox.manager"

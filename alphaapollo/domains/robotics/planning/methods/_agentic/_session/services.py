# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Run-scoped external service detachment, preflight checks, and audit evidence."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.tools.perception import PerceptionProvider


class _DetachedPerceptionProvider:
    """Forward perception calls without owning the run-scoped transport.

    ``PerceptionTools.close()`` closes its provider, and Episode teardown
    closes every tool, so handing the shared provider to each Episode would
    close it after the first one and leave every later ``segment`` call
    reporting a recoverable tool failure against a dead transport. The run
    owns the real provider; an Episode only borrows it.
    """

    __slots__ = ("_provider",)

    def __init__(self, provider: PerceptionProvider) -> None:
        self._provider = provider

    def inspect(self, request: Any) -> Any:
        return self._provider.inspect(request)

    def close(self) -> None:
        """Detach only: ``RobotEvaluationResources`` closes the real provider."""

        return None


def check_locate_service(
    url: str | None,
    expected_identity: Mapping[str, str] | None,
) -> None:
    """Refuse to start against a dead or different single-view locate service.

    Raised before the model sees the task, so the episode is infrastructure-invalid
    (retried or recorded as missing), never a model failure or a silent two-view run.
    """

    if url is None or expected_identity is None:
        return
    from alphaapollo.domains.robotics.tools.default_toolset import (
        SingleViewClient,
        SingleViewServiceError,
    )

    identity = SingleViewClient(url).health()
    if identity != expected_identity:
        raise SingleViewServiceError(
            f"single-view locate service {url} now reports {identity}, not the "
            f"{expected_identity} this run started with"
        )


def check_vla_service(service: Mapping[str, Any] | None) -> None:
    """Refuse to start against a dead or different shared VLA service.

    Raised before the model sees the task, so the episode is infrastructure-invalid
    (retried or recorded as missing), never a model failure.
    """

    if service is None:
        return
    from alphaapollo.domains.robotics.policy.serving.robodojo import (
        SharedPolicyServiceError,
        shared_policy_identity,
    )

    identity = shared_policy_identity(
        port=service["port"], checkpoint_sha256=service["checkpoint_sha256"]
    )
    if identity != service["identity"]:
        raise SharedPolicyServiceError(
            f"shared VLA service now reports {identity}, not the "
            f"{service['identity']} this run started with"
        )


def locate_service_evidence(
    expected_identity: Mapping[str, str] | None,
    toolset: Any,
) -> dict[str, Any]:
    """Return the service identity and this episode's single-view calls, when present.

    ``locate_service.service_faults > 0`` marks an episode in which single-view
    locate failed for a service reason at least once.
    """

    if expected_identity is None or toolset is None:
        return {}
    return {
        "locate_service": {
            **expected_identity,
            **deepcopy(toolset.single_view_audit),
        }
    }

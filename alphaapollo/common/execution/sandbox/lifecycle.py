"""SandboxLifecycleManager — decide WHEN a sandbox is created / reused / torn down.

A sandbox is a small isolated box a tool runs in. A solve can span many problems,
many branches, and many tool calls, so a policy is needed for *how long* a box
lives and *when a new one is built*. This module owns that decision — it is a pure
state machine over sandbox handles and performs NO container execution itself: it
calls an injected ``backend_factory(profile) -> backend`` to build a box and the
backend's ``release()`` to tear it down. Because the factory is injected, the same
logic is exercised with a fake backend in tests (no Podman/Docker needed) and with
the real Podman/Docker backend in production.

Three lifecycles (EXEC-lifecycle):

* ``PER_PROBLEM`` — one box for a whole problem, reused across its branches/calls
  (cheapest; branches share state).
* ``PER_BRANCH`` — one box per solve branch (branches are isolated from each other).
* ``PER_CALL`` — a fresh box for every tool call (strongest isolation, most cost).

``fork`` derives a child handle from a live box (e.g. to branch two continuations
from the same mid-solve state); the child gets a new branch-scoped key. In this
pure-logic layer ``fork`` records the parent linkage and builds the child handle
via the factory — the byte-for-byte state copy is a backend capability wired in a
later step (the real Podman session), so a factory that supports it can honour the
recorded ``parent_key``.

Design constraints:

* **Injected backend factory** — the manager never imports Podman/Docker; it only
  calls ``backend_factory(profile)``. Testable now with a fake factory.
* **Uses SandboxProfile** (step 1) to say *what* box to build; this module decides
  *when*.
* **Additive** — no existing file is modified; no §3 schema field is added (XCUT-03).

This module imports NO verl symbols (XCUT-02).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from alphaapollo.common.execution.sandbox.profiles import PYTHON_DEFAULT, SandboxProfile
from alphaapollo.common.execution.sandbox.protocols import SandboxLifecycle

logger = logging.getLogger(__name__)


class SandboxLifecycleError(Exception):
    """Raised on an invalid lifecycle operation (fail-loud, never a silent no-op)."""


#: An injected callable that builds a backend for a given profile. A backend is any
#: object with ``release() -> None`` (the manager only ever tears down via release);
#: production passes ``SandboxManager.acquire``-shaped factories, tests pass a fake.
BackendFactory = Callable[[SandboxProfile], Any]
_ScopeKey = tuple[str, ...]


@dataclass
class _Handle:
    """A live sandbox handle tracked by the manager."""

    key: _ScopeKey
    backend: Any
    profile: SandboxProfile
    parent_key: _ScopeKey | None = None


@dataclass
class SandboxLifecycleManager:
    """Create / reuse / tear down sandboxes according to a lifecycle policy.

    The manager keeps a registry of live handles keyed by a lifecycle-dependent
    scope key and delegates the actual build to ``backend_factory`` and teardown to
    each backend's ``release()``. It never executes a command itself.
    """

    backend_factory: BackendFactory
    lifecycle: SandboxLifecycle = SandboxLifecycle.PER_PROBLEM
    default_profile: SandboxProfile = PYTHON_DEFAULT
    _live: dict[_ScopeKey, _Handle] = field(default_factory=dict, init=False, repr=False)
    _call_counter: int = field(default=0, init=False, repr=False)
    _fork_counter: int = field(default=0, init=False, repr=False)

    # ------------------------------------------------------------------
    # scope key
    # ------------------------------------------------------------------
    def _scope_key(self, *, problem_id: str, branch_id: str | None) -> _ScopeKey:
        """Compute the registry key for the current lifecycle policy.

        PER_PROBLEM keys by problem (branches/calls reuse one box); PER_BRANCH keys
        by (problem, branch); PER_CALL keys by a monotonically increasing counter so
        every acquire is a distinct box.
        """
        if self.lifecycle is SandboxLifecycle.PER_PROBLEM:
            return ("problem", problem_id)
        if self.lifecycle is SandboxLifecycle.PER_BRANCH:
            if branch_id is None:
                raise SandboxLifecycleError(
                    "PER_BRANCH lifecycle requires a branch_id at acquire time"
                )
            return ("branch", problem_id, branch_id)
        # PER_CALL — a distinct key per acquire.
        self._call_counter += 1
        return ("call", problem_id, branch_id or "", str(self._call_counter))

    @staticmethod
    def _branch_key(*, problem_id: str, branch_id: str) -> _ScopeKey:
        """Build an unambiguous branch key.

        IDs are user-controlled strings and may contain punctuation (including
        colons), so they must never be identified by concatenated strings.
        """
        return ("branch", problem_id, branch_id)

    @staticmethod
    def _display_key(key: _ScopeKey) -> str:
        """Return the historical human-readable key without using it for identity."""
        if key[0] == "problem":
            return f"problem:{key[1]}"
        if key[0] == "branch":
            return f"branch:{key[1]}:{key[2]}"
        return f"call:{key[1]}:{key[3]}"

    # ------------------------------------------------------------------
    # acquire / reuse
    # ------------------------------------------------------------------
    def acquire_for(
        self,
        *,
        problem_id: str,
        branch_id: str | None = None,
        profile: SandboxProfile | None = None,
    ) -> Any:
        """Return the backend for this scope, building a new one only when needed.

        Under PER_PROBLEM/PER_BRANCH an existing box for the same scope key is
        REUSED; under PER_CALL a fresh box is always built. The chosen ``profile``
        (or ``default_profile``) is passed to the factory when a build happens.
        """
        if not problem_id:
            raise SandboxLifecycleError("acquire_for requires a non-empty problem_id")
        key = self._scope_key(problem_id=problem_id, branch_id=branch_id)
        chosen = profile or self.default_profile
        existing = self._live.get(key)
        if existing is not None:
            if existing.profile != chosen:
                raise SandboxLifecycleError(
                    f"profile mismatch for {self._display_key(key)!r}: "
                    f"live={existing.profile.name!r}, requested={chosen.name!r}"
                )
            logger.debug("sandbox reuse: %s", key)
            return existing.backend
        backend = self.backend_factory(chosen)
        self._live[key] = _Handle(key=key, backend=backend, profile=chosen)
        logger.debug("sandbox build: %s (profile=%s)", key, chosen.name)
        return backend

    # ------------------------------------------------------------------
    # fork
    # ------------------------------------------------------------------
    def fork(
        self,
        *,
        problem_id: str,
        parent_branch_id: str,
        child_branch_id: str | None = None,
    ) -> tuple[str, Any]:
        """Derive a child sandbox from a live parent branch box.

        Returns ``(child_branch_id, backend)``. The parent must be a live
        PER_BRANCH box. The child is registered under its own branch key with the
        parent linkage recorded (``parent_key``) so a state-copying backend can
        honour it later. Fork is only meaningful for the PER_BRANCH lifecycle.
        """
        if self.lifecycle is not SandboxLifecycle.PER_BRANCH:
            raise SandboxLifecycleError(
                f"fork is only supported under PER_BRANCH lifecycle, not {self.lifecycle.value}"
            )
        parent_key = self._branch_key(problem_id=problem_id, branch_id=parent_branch_id)
        parent = self._live.get(parent_key)
        if parent is None:
            raise SandboxLifecycleError(
                f"cannot fork: no live parent sandbox for {self._display_key(parent_key)!r}"
            )
        if child_branch_id is None:
            self._fork_counter += 1
            child_branch_id = f"{parent_branch_id}.fork-{self._fork_counter}"
        child_key = self._branch_key(problem_id=problem_id, branch_id=child_branch_id)
        if child_key in self._live:
            raise SandboxLifecycleError(
                f"fork target already live: {self._display_key(child_key)!r}"
            )
        child_backend = self.backend_factory(parent.profile)
        self._live[child_key] = _Handle(
            key=child_key,
            backend=child_backend,
            profile=parent.profile,
            parent_key=parent_key,
        )
        logger.debug("sandbox fork: %s -> %s", parent_key, child_key)
        return child_branch_id, child_backend

    # ------------------------------------------------------------------
    # release
    # ------------------------------------------------------------------
    def release(self, *, problem_id: str, branch_id: str | None = None) -> None:
        """Release the box(es) for a scope. Idempotent (releasing twice is a no-op).

        PER_PROBLEM releases the problem box (and thus every branch sharing it);
        PER_BRANCH releases just that branch's box. PER_CALL boxes are keyed per
        call and are released via ``release_all`` (there is no stable per-call key
        to name here).
        """
        if self.lifecycle is SandboxLifecycle.PER_PROBLEM:
            self._release_key(("problem", problem_id))
            return
        if self.lifecycle is SandboxLifecycle.PER_BRANCH:
            if branch_id is None:
                raise SandboxLifecycleError("PER_BRANCH release requires a branch_id")
            self._release_key(self._branch_key(problem_id=problem_id, branch_id=branch_id))
            return
        # PER_CALL has no single stable key, so release every live call matching
        # the supplied scope.  This makes the public release API useful for the
        # normal acquire/execute/release path while retaining release_all() for
        # emergency cleanup.
        matching = [
            key
            for key in self._live
            if key[0] == "call"
            and key[1] == problem_id
            and (branch_id is None or key[2] == branch_id)
        ]
        for key in matching:
            self._release_key(key)

    def release_all(self) -> None:
        """Tear down every live sandbox, retaining failed handles for retry."""
        for key in list(self._live):
            self._release_key(key)

    def _release_key(self, key: _ScopeKey) -> None:
        handle = self._live.get(key)
        if handle is None:
            return  # idempotent
        try:
            handle.backend.release()
        except Exception as exc:  # noqa: BLE001 — teardown is best-effort
            logger.warning("error releasing sandbox %s: %s", self._display_key(key), exc)
            return
        self._live.pop(key, None)

    # ------------------------------------------------------------------
    # introspection (for tests / observability)
    # ------------------------------------------------------------------
    @property
    def live_count(self) -> int:
        """Number of currently-live sandboxes."""
        return len(self._live)

    def live_keys(self) -> list[str]:
        """Sorted keys of the currently-live sandboxes."""
        return sorted(self._display_key(key) for key in self._live)


__all__ = [
    "SandboxLifecycle",
    "SandboxLifecycleManager",
    "SandboxLifecycleError",
    "BackendFactory",
]

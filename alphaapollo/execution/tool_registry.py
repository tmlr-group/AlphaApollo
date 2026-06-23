"""ToolRegistry — a YAML + ``ToolSpec`` facade over the core/tools ``ToolGroup`` (EXEC-02).

The house tool framework (``alphaapollo/core/tools/core.py``) is a *decorator*
registry: a :class:`~alphaapollo.core.tools.core.ToolGroup` scans its ``@tool``
methods into ``self._tool_registry: dict[str, Callable]`` and exposes
``get_tool`` / ``get_tool_names`` / ``execute_tool``. ``ToolRegistry`` is a thin
*declarative* surface OVER that registry — it does NOT build a new plugin system
and does NOT reach past the documented ``ToolGroup`` public methods:

* a frozen :class:`~alphaapollo.schema.models.ToolSpec` (id, allowed_tools,
  trust_level, required_sandbox, …) is the registration unit;
* a YAML file (``configs/tools.yaml``) maps each ``ToolSpec.id`` to an existing
  ``ToolGroup`` *tool name*, so later plans (AnswerChecker / FormalVerifier
  routing) can resolve a callable by spec id;
* ``register`` / ``get`` / ``list_`` wrap the underlying ``ToolGroup`` discovery.

Why a facade and not a replacement: the ``ToolGroup`` is the existing, tested
dispatch surface; the registry only adds the typed ``ToolSpec`` envelope + a
declarative YAML binding. This keeps the trust/contract metadata (``trust_level``,
``required_sandbox``) on the frozen ``ToolSpec`` bus while the actual execution
stays in the house framework.

Security (threat T-02-11, disposition *accept*): YAML only maps ids to tool
*names that already exist* in the injected ``ToolGroup`` — it never imports or
constructs an arbitrary callable, so a malicious config cannot inject code. Custom
config keys stay under the ``alphaapollo.*`` namespace (config-namespace
isolation invariant); ``tools.yaml`` is a standalone registry file, never merged
into a verl-owned config node.

This module imports only stdlib + pyyaml + the frozen schema bus + the public
``core/tools`` surface; it has ZERO verl coupling (XCUT-02) and does NOT extend
the ``ToolSpec`` contract (``extra="forbid"`` — frozen §3 bus).
"""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import yaml

from alphaapollo.schema.models import ToolSpec

if TYPE_CHECKING:  # pragma: no cover — typing only, avoids importing core at module load
    from alphaapollo.core.tools.core import ToolGroup

logger = logging.getLogger(__name__)

# Default registry config shipped with the package (ToolSpec.id -> ToolGroup tool name).
DEFAULT_TOOLS_CONFIG = pathlib.Path(__file__).parent / "configs" / "tools.yaml"


class ToolRegistryError(Exception):
    """Raised when a registry lookup or registration fails (unknown id / tool)."""


class ToolRegistry:
    """Declarative ``ToolSpec`` register/get/list facade over a ``ToolGroup``.

    The registry holds, per ``ToolSpec.id``: the ``ToolSpec`` itself and the
    ``ToolGroup`` *tool name* it binds to. ``get`` resolves the bound name back to
    the live callable via ``ToolGroup.get_tool`` — so the registry never owns
    callables, only the typed spec + the binding. The underlying ``ToolGroup`` is
    injected (the house GPU-free seam): tests pass a lightweight in-process group.
    """

    def __init__(self, tool_group: ToolGroup) -> None:
        """Wrap an existing ``ToolGroup`` (the house ``@tool`` decorator registry).

        ``tool_group`` is the already-constructed group whose ``@tool`` methods are
        the executable surface. The registry is empty until ``register`` /
        ``load_yaml`` populate it.
        """
        self._tool_group = tool_group
        # ToolSpec.id -> (ToolSpec, ToolGroup tool name)
        self._specs: dict[str, tuple[ToolSpec, str]] = {}

    def register(self, spec: ToolSpec, *, tool_name: str | None = None) -> None:
        """Register ``spec`` and bind it to a ``ToolGroup`` tool name.

        ``tool_name`` defaults to ``spec.id`` (the common 1:1 case). The bound name
        MUST already exist in the wrapped ``ToolGroup`` (a ``@tool`` method) — a
        dangling binding raises ``ToolRegistryError`` immediately (fail loud), so
        the registry can never resolve to a non-existent callable.
        """
        name = tool_name or spec.id
        if name not in self._tool_group.get_tool_names():
            raise ToolRegistryError(
                f"Tool name {name!r} (for ToolSpec id {spec.id!r}) is not registered "
                f"in ToolGroup {self._tool_group.get_name()!r}; "
                f"available: {sorted(self._tool_group.get_tool_names())}"
            )
        self._specs[spec.id] = (spec, name)
        logger.debug("ToolRegistry: registered ToolSpec %r -> tool %r", spec.id, name)

    def get(self, tool_id: str) -> tuple[ToolSpec, Callable]:
        """Return ``(ToolSpec, callable)`` for ``tool_id``.

        The callable is resolved live from the wrapped ``ToolGroup`` via
        ``get_tool``. An unknown ``tool_id`` raises a clear ``ToolRegistryError``
        (never returns ``None`` — a missing tool is a hard error).
        """
        entry = self._specs.get(tool_id)
        if entry is None:
            raise ToolRegistryError(
                f"No ToolSpec registered for id {tool_id!r}; "
                f"registered: {sorted(self._specs)}"
            )
        spec, tool_name = entry
        func = self._tool_group.get_tool(tool_name)
        if func is None:  # pragma: no cover — guarded at register() time, defensive
            raise ToolRegistryError(
                f"ToolGroup no longer exposes tool {tool_name!r} for id {tool_id!r}"
            )
        return spec, func

    def list_(self) -> list[ToolSpec]:
        """Return all registered ``ToolSpec``s (registration order preserved)."""
        return [spec for spec, _ in self._specs.values()]

    def load_yaml(self, path: pathlib.Path | str | None = None) -> None:
        """Populate the registry from a ``tools.yaml`` registration file.

        The YAML maps each ``ToolSpec.id`` to an existing ``ToolGroup`` tool name
        under a top-level ``alphaapollo.tools`` namespace (config-namespace
        isolation). Each entry is a ``ToolSpec`` field mapping plus an optional
        ``tool_name`` binding (defaults to the spec ``id``). Only ids whose bound
        tool exists in the wrapped ``ToolGroup`` are registered — others are
        skipped with a warning, so a config listing a not-yet-available tool (e.g.
        a ``lean4`` placeholder) never hard-fails the load.
        """
        cfg_path = pathlib.Path(path) if path is not None else DEFAULT_TOOLS_CONFIG
        try:
            raw = yaml.safe_load(cfg_path.read_text())
        except OSError as exc:
            raise ToolRegistryError(f"Cannot read tools config {cfg_path}") from exc
        except yaml.YAMLError as exc:
            raise ToolRegistryError(f"Cannot parse tools config {cfg_path}") from exc
        if not raw:
            raise ToolRegistryError(f"Empty/invalid tools config {cfg_path}")

        entries = self._extract_entries(raw, cfg_path)
        available = set(self._tool_group.get_tool_names())
        for entry in entries:
            spec_fields = dict(entry)
            tool_name = spec_fields.pop("tool_name", None) or spec_fields.get("id")
            spec = ToolSpec(**spec_fields)  # frozen contract: extra keys rejected here
            if tool_name not in available:
                logger.warning(
                    "ToolRegistry: skipping ToolSpec %r — bound tool %r not in ToolGroup %r",
                    spec.id,
                    tool_name,
                    self._tool_group.get_name(),
                )
                continue
            self.register(spec, tool_name=tool_name)

    @staticmethod
    def _extract_entries(raw: dict, cfg_path: pathlib.Path) -> list[dict]:
        """Pull the ``alphaapollo.tools`` list out of a parsed YAML mapping.

        Custom config lives under the ``alphaapollo.*`` namespace only (the
        config-namespace isolation invariant) — never at the top level next to a
        verl-owned node.
        """
        if not isinstance(raw, dict):
            raise ToolRegistryError(f"tools config {cfg_path} must be a YAML mapping")
        namespace = raw.get("alphaapollo")
        if not isinstance(namespace, dict) or "tools" not in namespace:
            raise ToolRegistryError(
                f"tools config {cfg_path} must define an 'alphaapollo.tools' list"
            )
        tools = namespace["tools"]
        if not isinstance(tools, list):
            raise ToolRegistryError(
                f"'alphaapollo.tools' in {cfg_path} must be a list of ToolSpec mappings"
            )

        seen: set[str] = set()
        entries: list[dict] = []
        for index, entry in enumerate(tools):
            if not isinstance(entry, dict):
                raise ToolRegistryError(
                    f"alphaapollo.tools[{index}] in {cfg_path} must be a ToolSpec mapping"
                )
            tool_id = entry.get("id")
            if not isinstance(tool_id, str) or not tool_id:
                raise ToolRegistryError(
                    f"alphaapollo.tools[{index}] in {cfg_path} must define a string id"
                )
            tool_name = entry.get("tool_name")
            if tool_name is not None and not isinstance(tool_name, str):
                raise ToolRegistryError(
                    f"alphaapollo.tools[{index}].tool_name in {cfg_path} must be a string"
                )
            if tool_id in seen:
                raise ToolRegistryError(
                    f"Duplicate ToolSpec id {tool_id!r} in tools config {cfg_path}"
                )
            seen.add(tool_id)
            entries.append(entry)
        return entries

    @classmethod
    def from_yaml(cls, tool_group: ToolGroup, path: pathlib.Path | str | None = None) -> ToolRegistry:
        """Build a registry over ``tool_group`` and load ``tools.yaml`` in one call."""
        registry = cls(tool_group)
        registry.load_yaml(path)
        return registry

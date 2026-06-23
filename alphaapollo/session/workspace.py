"""4-file Workspace generator: PROBLEM / TOOLS / AGENTS / SOUL (SESSION-03, D-12).

``generate_workspace(spec, *, tool_registry)`` builds the four standard files
into the frozen ``Workspace.files`` dict (§3.2) from a ``ProblemSpec`` and the
Phase-2 ``ToolRegistry`` — adding **ZERO fields** to any schema model (XCUT-03):

  - ``PROBLEM.md`` (functional / prompt-injected) — the problem statement plus a
    constraints bullet list and a success-criteria bullet list, drawn from
    ``spec``.
  - ``TOOLS.md`` (functional / prompt-injected) — the allowed-tools list rendered
    ONLY from ``tool_registry.list_()`` (each ``ToolSpec.id``, registration
    order), intersected with ``spec.allowed_tools`` when that is non-empty. No
    caller string ever reaches the list, so the workspace can never advertise a
    tool the registry does not back (T-03-02-01).
  - ``AGENTS.md`` (scaffold / system prompt) — a fixed default role/instructions
    template constant.
  - ``SOUL.md`` (scaffold / system prompt) — a fixed default system-persona
    template constant.

Generation is a PURE FUNCTION of ``(spec, registry)``: the AGENTS/SOUL templates
are module constants and the dynamic files are deterministic renders, so the same
inputs always yield byte-identical ``files`` (T-03-02-02) — the basis for the
snapshot/restore round-trip (SESSION-02, XCUT-04). ``Workspace.id`` is a stable
slug derived from the problem statement so the generated workspace is
reproducible. No verl import.
"""

from __future__ import annotations

import hashlib
import logging
import re

from alphaapollo.schema.models import ProblemSpec, Workspace

logger = logging.getLogger(__name__)

# Scaffold (system-prompt) templates — FIXED module constants so generation is
# deterministic (byte-identical across runs → snapshot/restore round-trips).
# Minimal MVP content (D-12 discretion); the researcher pins the final wording.
_AGENTS_MD = """\
# AGENTS

You are AlphaApollo's solver agent. Your job is to produce a *verifiable*
solution to the problem in PROBLEM.md — not a chat answer.

- Read PROBLEM.md (the problem, constraints, success criteria) and TOOLS.md (the
  tools you may invoke). Use ONLY the tools listed in TOOLS.md.
- Work toward a solution that the verifier can confirm. When you receive verifier
  feedback, target the exact reported defect; do not restate prior failed attempts.
- Be explicit and reproducible. Put the final answer in the form the success
  criteria require.
"""

_SOUL_MD = """\
# SOUL

AlphaApollo values verifiable truth over plausible prose.

- Prefer a checkable solution to a confident claim.
- Fail loud: surface uncertainty and errors rather than hiding them.
- Respect the budget: spend reasoning where it moves the solution forward.
"""

# The exact four standard file keys (D-12).
_STANDARD_KEYS: tuple[str, ...] = ("PROBLEM.md", "TOOLS.md", "AGENTS.md", "SOUL.md")


class WorkspaceError(Exception):
    """Raised on a malformed workspace-generation input (fail loud, not silent)."""


def _bullets(items: list[str]) -> str:
    """Render a deterministic markdown bullet list (empty → an explicit marker)."""
    if not items:
        return "- (none)"
    return "\n".join(f"- {item}" for item in items)


def _render_problem_md(spec: ProblemSpec) -> str:
    """Render PROBLEM.md from the spec (functional, prompt-injected).

    ``success_criteria`` is intentionally NOT rendered here: for AIME problems
    it encodes the gold answer (``final_answer == N``) and must never reach the
    policy model (GT-isolation, D-15/16/17a).  The verifier evaluates correctness
    independently; the model only needs the problem statement and constraints.
    """
    return (
        "# PROBLEM\n\n"
        f"{spec.problem_statement}\n\n"
        "## Constraints\n\n"
        f"{_bullets(list(spec.constraints))}\n"
    )


def _render_tools_md(spec: ProblemSpec, tool_registry: object) -> str:
    """Render TOOLS.md from ``tool_registry.list_()`` (D-12, T-03-02-01).

    The allow-list is sourced ONLY from the registry; when ``spec.allowed_tools``
    is non-empty it is intersected (registry order preserved) so the workspace
    advertises only tools that are BOTH registered AND permitted for this problem.
    """
    list_fn = getattr(tool_registry, "list_", None)
    if not callable(list_fn):
        raise WorkspaceError(
            "tool_registry must expose a callable list_() returning ToolSpecs; "
            f"got {type(tool_registry).__name__!r}"
        )
    registered_ids = [spec_.id for spec_ in list_fn()]
    allowed = set(spec.allowed_tools)
    if allowed:
        tool_ids = [tid for tid in registered_ids if tid in allowed]
    else:
        tool_ids = registered_ids
    return "# TOOLS\n\nAllowed tools (use ONLY these):\n\n" + _bullets(tool_ids) + "\n"


def _workspace_id(spec: ProblemSpec) -> str:
    """Derive a stable, reproducible workspace id from the problem statement."""
    slug = re.sub(r"[^a-z0-9]+", "-", spec.problem_statement.lower()).strip("-")
    slug = slug[:40] or "problem"
    digest = hashlib.sha256(spec.problem_statement.encode("utf-8")).hexdigest()[:8]
    return f"ws-{slug}-{digest}"


def generate_workspace(spec: ProblemSpec, *, tool_registry: object) -> Workspace:
    """Build the 4-file Workspace from ``spec`` + ``tool_registry`` (D-12).

    Returns a ``Workspace`` whose ``files`` dict has exactly the keys
    ``{PROBLEM.md, TOOLS.md, AGENTS.md, SOUL.md}``, generated deterministically so
    the same inputs round-trip byte-identically through snapshot/restore. Raises
    ``WorkspaceError`` if ``tool_registry`` lacks a callable ``list_()``.
    """
    files: dict[str, str] = {
        "PROBLEM.md": _render_problem_md(spec),
        "TOOLS.md": _render_tools_md(spec, tool_registry),
        "AGENTS.md": _AGENTS_MD,
        "SOUL.md": _SOUL_MD,
    }
    # Defensive invariant: exactly the four standard keys, nothing else.
    assert set(files) == set(_STANDARD_KEYS)  # noqa: S101 — internal generator guard
    logger.debug("generated workspace for problem %.40r", spec.problem_statement)
    return Workspace(id=_workspace_id(spec), files=files)

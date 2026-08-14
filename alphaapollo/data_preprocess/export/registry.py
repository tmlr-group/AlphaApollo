"""The single place an export target is registered.

Mirrors ``benchmarks.registry``: adding an output format is one entry here.

Targets declare their own options as dataclass fields, and ``target_options`` reports
them, so a caller never has to know that verl needs a prompt while another target needs
nothing at all. Hard-coding one target's options into the driver would make the registry
a lie.
"""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields, is_dataclass
from typing import Any

from alphaapollo.data_preprocess.benchmarks.aime.adapter import AimeAlphaApolloTarget
from alphaapollo.data_preprocess.export.base import ExportTarget
from alphaapollo.data_preprocess.export.learning.rl import VerlTarget
from alphaapollo.data_preprocess.export.learning.sft import SftTarget

__all__ = ["TARGETS", "TargetOption", "build_target", "list_targets", "target_options"]

TARGETS: dict[str, type[ExportTarget]] = {
    target.target_id: target for target in (VerlTarget, SftTarget, AimeAlphaApolloTarget)
}


@dataclass(frozen=True, slots=True)
class TargetOption:
    """One knob a target accepts, described well enough to render a CLI flag."""

    name: str
    required: bool
    default: Any = None


def _factory(target_id: str) -> type[ExportTarget]:
    try:
        return TARGETS[target_id]
    except KeyError:
        raise ValueError(
            f"unknown export target {target_id!r}; registered: {sorted(TARGETS)}"
        ) from None


def target_options(target_id: str) -> tuple[TargetOption, ...]:
    """The options a target accepts. Empty for a target that needs none."""

    factory = _factory(target_id)
    if not is_dataclass(factory):
        return ()
    return tuple(
        TargetOption(
            name=spec.name,
            required=spec.default is MISSING and spec.default_factory is MISSING,
            default=None if spec.default is MISSING else spec.default,
        )
        for spec in fields(factory)
    )


def build_target(target_id: str, **options: Any) -> ExportTarget:
    """Construct a registered target, rejecting options it does not declare."""

    factory = _factory(target_id)
    accepted = {spec.name for spec in target_options(target_id)}
    unexpected = sorted(set(options) - accepted)
    if unexpected:
        raise ValueError(
            f"export target {target_id!r} does not accept {unexpected}; "
            f"accepted options: {sorted(accepted)}"
        )
    return factory(**options)


def list_targets() -> tuple[str, ...]:
    return tuple(sorted(TARGETS))

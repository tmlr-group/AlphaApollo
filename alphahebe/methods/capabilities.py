"""Concrete capabilities declared by one installed optimizer adapter."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class OptimizerCapabilities:
    artifact_kinds: frozenset[str]
    media_types: frozenset[str]
    supports_multi_component: bool = False
    supports_multi_objective: bool = False
    accepts_diagnostic_feedback: bool = False

    def __post_init__(self) -> None:
        for name in ("artifact_kinds", "media_types"):
            values = getattr(self, name)
            if not isinstance(values, frozenset):
                raise TypeError(f"{name} must be a frozenset")
            if not values or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ValueError(f"{name} must contain non-empty strings")
        for name in (
            "supports_multi_component",
            "supports_multi_objective",
            "accepts_diagnostic_feedback",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")

    def require(self, *, artifact_kind: str, media_type: str) -> None:
        """Reject an unsupported pairing before optimizer import or execution."""

        if artifact_kind not in self.artifact_kinds:
            raise ValueError(f"optimizer does not support artifact kind {artifact_kind!r}")
        if media_type not in self.media_types:
            raise ValueError(f"optimizer does not support media type {media_type!r}")


__all__ = ["OptimizerCapabilities"]

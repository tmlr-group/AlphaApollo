"""Public schemas shared by Bio preparation and execution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, order=True)
class CandidateKey:
    """One public row in a frozen benchmark evaluation index."""

    pert: str
    pheno: str

    def __post_init__(self) -> None:
        for field_name in ("pert", "pheno"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

    def to_dict(self) -> dict[str, str]:
        return {"pert": self.pert, "pheno": self.pheno}


__all__ = ["CandidateKey"]

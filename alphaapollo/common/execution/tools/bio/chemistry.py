"""Strict RDKit evidence contracts for task-visible drug candidates."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)
_FINGERPRINT_BITS = 2048
_FINGERPRINT_RADIUS = 2
_SVG_EVENT_ATTRIBUTE = re.compile(r"\bon[a-z][a-z0-9:_-]*\s*=", re.IGNORECASE)
_UNSAFE_SVG_TOKENS = (
    "<script",
    "<foreignobject",
    "<iframe",
    "<object",
    "<embed",
    "<!doctype",
    "<!entity",
    "javascript:",
    "data:text/html",
    "href=",
    "url(",
)


class CompoundProfileInput(BaseModel):
    """Request descriptors for task-visible candidate IDs."""

    model_config = _STRICT

    candidate_ids: list[str] = Field(min_length=1, max_length=100)


class CompoundSimilarityInput(BaseModel):
    """Compare one task-visible candidate with a bounded task-visible set."""

    model_config = _STRICT

    query_candidate_id: str = Field(min_length=1)
    reference_candidate_ids: list[str] = Field(min_length=1, max_length=100)


class CompoundProfileRow(BaseModel):
    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    status: Literal["resolved", "missing_structure", "invalid_structure"]
    canonical_smiles: str | None = None
    molecular_formula: str | None = Field(default=None, min_length=1)
    structure_svg: str | None = Field(default=None, min_length=1, max_length=100_000)
    molecular_weight: float | None = Field(default=None, ge=0.0)
    logp: float | None = None
    tpsa: float | None = Field(default=None, ge=0.0)
    hydrogen_bond_donors: int | None = Field(default=None, ge=0)
    hydrogen_bond_acceptors: int | None = Field(default=None, ge=0)
    rotatable_bonds: int | None = Field(default=None, ge=0)
    ring_count: int | None = Field(default=None, ge=0)
    fraction_csp3: float | None = Field(default=None, ge=0.0, le=1.0)
    fingerprint_on_bits: int | None = Field(default=None, ge=0, le=_FINGERPRINT_BITS)

    @model_validator(mode="after")
    def resolved_rows_are_complete(self) -> CompoundProfileRow:
        values = (
            self.canonical_smiles,
            self.molecular_formula,
            self.structure_svg,
            self.molecular_weight,
            self.logp,
            self.tpsa,
            self.hydrogen_bond_donors,
            self.hydrogen_bond_acceptors,
            self.rotatable_bonds,
            self.ring_count,
            self.fraction_csp3,
            self.fingerprint_on_bits,
        )
        if (self.status == "resolved") != all(value is not None for value in values):
            raise ValueError("only resolved structures carry chemical descriptors")
        return self


class CompoundProfileResult(BaseModel):
    model_config = _STRICT

    rows: tuple[CompoundProfileRow, ...] = Field(min_length=1)
    catalog_revision: str = Field(min_length=1)
    rdkit_revision: str = Field(min_length=1)
    fingerprint: Literal["Morgan-radius-2-2048"] = "Morgan-radius-2-2048"

    @model_validator(mode="after")
    def rows_are_unique(self) -> CompoundProfileResult:
        ids = [row.candidate_id for row in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("compound profile rows must be unique")
        return self


class CompoundSimilarityRow(BaseModel):
    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    status: Literal["resolved", "missing_structure", "invalid_structure"]
    tanimoto_similarity: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def resolved_rows_have_similarity(self) -> CompoundSimilarityRow:
        if (self.status == "resolved") != (self.tanimoto_similarity is not None):
            raise ValueError("only resolved pairs carry a similarity")
        return self


class CompoundSimilarityResult(BaseModel):
    model_config = _STRICT

    query_candidate_id: str = Field(min_length=1)
    query_status: Literal["resolved", "missing_structure", "invalid_structure"]
    rows: tuple[CompoundSimilarityRow, ...] = Field(min_length=1)
    catalog_revision: str = Field(min_length=1)
    rdkit_revision: str = Field(min_length=1)
    fingerprint: Literal["Morgan-radius-2-2048"] = "Morgan-radius-2-2048"

    @model_validator(mode="after")
    def rows_are_unique(self) -> CompoundSimilarityResult:
        ids = [row.candidate_id for row in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("compound similarity rows must be unique")
        return self


@dataclass(frozen=True, slots=True)
class CompoundRecord:
    candidate_id: str
    canonical_smiles: str | None


class ChemistryCatalog:
    """Task-bound chemical structures with no measured-response labels."""

    def __init__(self, *, revision: str, records: Sequence[CompoundRecord]) -> None:
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("chemistry catalog revision must be non-empty")
        parsed = tuple(records)
        if not parsed or any(not isinstance(row, CompoundRecord) for row in parsed):
            raise ValueError("chemistry catalog requires CompoundRecord values")
        ids = [row.candidate_id for row in parsed]
        if any(not isinstance(value, str) or not value.strip() for value in ids) or len(ids) != len(
            set(ids)
        ):
            raise ValueError("chemistry catalog candidate IDs must be unique and non-empty")
        if any(
            row.canonical_smiles is not None
            and (not isinstance(row.canonical_smiles, str) or not row.canonical_smiles.strip())
            for row in parsed
        ):
            raise ValueError("canonical SMILES must be null or a non-empty string")
        self.revision = revision
        self._records = MappingProxyType({row.candidate_id: row for row in parsed})

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> ChemistryCatalog:
        if not isinstance(payload, Mapping) or set(payload) != {"revision", "records"}:
            raise ValueError("chemistry catalog payload has an invalid shape")
        raw_records = payload["records"]
        if not isinstance(raw_records, list):
            raise ValueError("chemistry catalog records must be a list")
        records: list[CompoundRecord] = []
        for raw in raw_records:
            if not isinstance(raw, Mapping) or set(raw) != {"candidate_id", "canonical_smiles"}:
                raise ValueError("chemistry catalog record has an invalid shape")
            candidate_id = raw["candidate_id"]
            smiles = raw["canonical_smiles"]
            if not isinstance(candidate_id, str) or not candidate_id.strip():
                raise ValueError("chemistry candidate ID must be non-empty")
            if smiles is not None and (not isinstance(smiles, str) or not smiles.strip()):
                raise ValueError("canonical_smiles must be null or a non-empty string")
            records.append(CompoundRecord(candidate_id, smiles))
        revision = payload["revision"]
        if not isinstance(revision, str):
            raise ValueError("chemistry catalog revision must be a string")
        return cls(revision=revision, records=records)

    def to_payload(self) -> dict[str, object]:
        return {
            "revision": self.revision,
            "records": [
                {
                    "candidate_id": row.candidate_id,
                    "canonical_smiles": row.canonical_smiles,
                }
                for row in self._records.values()
            ],
        }

    def profile(self, candidate_ids: Sequence[str]) -> dict[str, object]:
        ids = _candidate_ids(candidate_ids)
        molecules = self._molecules(ids)
        return CompoundProfileResult(
            rows=tuple(
                _profile_row(candidate_id, *molecules[candidate_id]) for candidate_id in ids
            ),
            catalog_revision=self.revision,
            rdkit_revision=_rdkit_revision(),
        ).model_dump(mode="json")

    def similarity(
        self, query_candidate_id: str, reference_candidate_ids: Sequence[str]
    ) -> dict[str, object]:
        if not isinstance(query_candidate_id, str) or not query_candidate_id.strip():
            raise ValueError("query_candidate_id must be non-empty")
        references = _candidate_ids(reference_candidate_ids)
        ids = tuple(dict.fromkeys((query_candidate_id, *references)))
        molecules = self._molecules(ids)
        query_status, query_molecule = molecules[query_candidate_id]
        rows = []
        for candidate_id in references:
            status, molecule = molecules[candidate_id]
            if query_status == "resolved" and status == "resolved":
                from rdkit import DataStructs

                similarity = float(
                    DataStructs.TanimotoSimilarity(
                        _fingerprint(query_molecule), _fingerprint(molecule)
                    )
                )
                row_status = "resolved"
            else:
                similarity = None
                row_status = status if query_status == "resolved" else query_status
            rows.append(
                CompoundSimilarityRow(
                    candidate_id=candidate_id,
                    status=row_status,
                    tanimoto_similarity=similarity,
                )
            )
        return CompoundSimilarityResult(
            query_candidate_id=query_candidate_id,
            query_status=query_status,
            rows=tuple(rows),
            catalog_revision=self.revision,
            rdkit_revision=_rdkit_revision(),
        ).model_dump(mode="json")

    def _molecules(self, candidate_ids: Sequence[str]) -> dict[str, tuple[str, object | None]]:
        unknown = [
            candidate_id for candidate_id in candidate_ids if candidate_id not in self._records
        ]
        if unknown:
            raise ValueError(f"candidate IDs are outside the task catalog: {unknown[:5]!r}")
        from rdkit import Chem

        result: dict[str, tuple[str, object | None]] = {}
        for candidate_id in candidate_ids:
            smiles = self._records[candidate_id].canonical_smiles
            if smiles is None:
                result[candidate_id] = ("missing_structure", None)
                continue
            molecule = Chem.MolFromSmiles(smiles)
            result[candidate_id] = (
                ("resolved", molecule) if molecule is not None else ("invalid_structure", None)
            )
        return result


def _candidate_ids(values: Sequence[str]) -> tuple[str, ...]:
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or not values
        or any(not isinstance(value, str) or not value.strip() for value in values)
    ):
        raise ValueError("candidate IDs must be a non-empty string sequence")
    parsed = tuple(values)
    if len(parsed) != len(set(parsed)):
        raise ValueError("candidate IDs must be unique")
    return parsed


def _fingerprint(molecule: object) -> object:
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=_FINGERPRINT_RADIUS, fpSize=_FINGERPRINT_BITS
    )
    return generator.GetFingerprint(molecule)


def _profile_row(candidate_id: str, status: str, molecule: object | None) -> CompoundProfileRow:
    if status != "resolved":
        return CompoundProfileRow(candidate_id=candidate_id, status=status)
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

    values = {
        "canonical_smiles": Chem.MolToSmiles(molecule, canonical=True),
        "molecular_formula": rdMolDescriptors.CalcMolFormula(molecule),
        "structure_svg": _structure_svg(molecule),
        "molecular_weight": float(Descriptors.MolWt(molecule)),
        "logp": float(Crippen.MolLogP(molecule)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(molecule)),
        "hydrogen_bond_donors": int(Lipinski.NumHDonors(molecule)),
        "hydrogen_bond_acceptors": int(Lipinski.NumHAcceptors(molecule)),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(molecule)),
        "ring_count": int(Lipinski.RingCount(molecule)),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(molecule)),
        "fingerprint_on_bits": int(_fingerprint(molecule).GetNumOnBits()),
    }
    if any(isinstance(value, float) and not math.isfinite(value) for value in values.values()):
        raise ValueError("RDKit produced a non-finite descriptor")
    return CompoundProfileRow(candidate_id=candidate_id, status="resolved", **values)


def _structure_svg(molecule: object) -> str:
    """Return a bounded RDKit 2D depiction with no external resources."""

    from rdkit.Chem import Draw, rdDepictor

    depicted = Draw.PrepareMolForDrawing(molecule)
    rdDepictor.Compute2DCoords(depicted)
    drawer = Draw.MolDraw2DSVG(420, 240)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(depicted)
    drawer.FinishDrawing()
    return validate_structure_svg(drawer.GetDrawingText().strip())


def validate_structure_svg(value: object) -> str:
    """Accept only bounded, self-contained SVG markup suitable for image rendering."""

    if not isinstance(value, str) or len(value.encode("utf-8")) > 100_000:
        raise ValueError("molecular structure is not a bounded SVG")
    lowered = value.lower()
    if (
        not value.startswith("<?xml")
        or "<svg" not in lowered
        or any(token in lowered for token in _UNSAFE_SVG_TOKENS)
        or _SVG_EVENT_ATTRIBUTE.search(value) is not None
    ):
        raise ValueError("molecular structure contains active or external SVG content")
    return value


def _rdkit_revision() -> str:
    import rdkit

    return str(rdkit.__version__)


__all__ = [
    "ChemistryCatalog",
    "CompoundProfileInput",
    "CompoundProfileResult",
    "CompoundRecord",
    "CompoundSimilarityInput",
    "CompoundSimilarityResult",
    "validate_structure_svg",
]

"""Lightweight spatial and multimodal omics artifact integration."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from .models import MultiOmicsArtifact, OmicsDataset, SpatialMetadata

__all__ = ["integrate_modalities"]


def _normalize_modality_name(name: object) -> str:
    normalized = str(name).strip()
    if not normalized:
        raise ValueError("modality names must be non-empty strings")
    return normalized


def _coerce_modalities(modalities: Mapping[str, OmicsDataset]) -> dict[str, OmicsDataset]:
    if not isinstance(modalities, Mapping) or not modalities:
        raise ValueError("modalities must be a non-empty mapping from name to OmicsDataset")
    coerced: dict[str, OmicsDataset] = {}
    for raw_name, dataset in modalities.items():
        name = _normalize_modality_name(raw_name)
        if name in coerced:
            raise ValueError(f"duplicate modality name after normalization: {name!r}")
        if not isinstance(dataset, OmicsDataset):
            raise TypeError(f"modality {name!r} must be an OmicsDataset")
        coerced[name] = dataset
    return dict(sorted(coerced.items(), key=lambda item: item[0]))


def _shared_observation_index(modalities: Mapping[str, OmicsDataset]) -> tuple[str, ...]:
    iterator = iter(modalities.values())
    first = next(iterator)
    shared = pd.Index(first.matrix.index.map(str))
    for dataset in iterator:
        shared = shared.intersection(pd.Index(dataset.matrix.index.map(str)), sort=False)
    if shared.empty:
        raise ValueError("modalities do not share any observation identifiers")
    return tuple(str(label) for label in shared)


def _align_dataset(dataset: OmicsDataset, shared_index: tuple[str, ...]) -> OmicsDataset:
    if tuple(dataset.matrix.index.map(str)) == shared_index:
        return dataset
    return OmicsDataset(
        matrix=dataset.matrix.reindex(shared_index),
        obs=dataset.obs.reindex(shared_index),
        var=dataset.var,
        modality=dataset.modality,
        source=dataset.source,
        normalized=dataset.normalized.reindex(shared_index) if dataset.normalized is not None else None,
        spatial=dataset.spatial,
        provenance=dataset.provenance,
        warnings=dataset.warnings + (f"aligned_to_shared_observations:n={len(shared_index)}",),
    )


def _combine_obs(modalities: Mapping[str, OmicsDataset], shared_index: tuple[str, ...]) -> pd.DataFrame:
    combined = pd.DataFrame(index=pd.Index(shared_index, name="observation_id"))
    for modality_name, dataset in modalities.items():
        obs = dataset.obs.reindex(shared_index).copy()
        for column in obs.columns:
            output_column = str(column)
            values = obs[column]
            if output_column in combined.columns:
                if combined[output_column].equals(values):
                    continue
                output_column = f"{modality_name}__{output_column}"
            combined[output_column] = values
    combined.index = combined.index.map(str)
    return combined


def _coerce_spatial_metadata(
    spatial: SpatialMetadata | pd.DataFrame | Mapping[str, Any] | None,
    shared_index: tuple[str, ...],
) -> SpatialMetadata | None:
    if spatial is None:
        return None
    if isinstance(spatial, SpatialMetadata):
        return SpatialMetadata(
            coordinates=spatial.coordinates.reindex(shared_index),
            coordinate_system=spatial.coordinate_system,
            spot_diameter=spatial.spot_diameter,
            image_uri=spatial.image_uri,
            provenance=spatial.provenance + (f"aligned_to_shared_observations:n={len(shared_index)}",),
        )
    if isinstance(spatial, pd.DataFrame):
        return SpatialMetadata(
            coordinates=spatial.copy().reindex(shared_index),
            provenance=(f"spatial_dataframe:aligned_to_shared_observations:n={len(shared_index)}",),
        )
    if isinstance(spatial, Mapping):
        coordinates = spatial.get("coordinates", pd.DataFrame())
        if not isinstance(coordinates, pd.DataFrame):
            coordinates = pd.DataFrame(coordinates)
        provenance = tuple(str(item) for item in spatial.get("provenance", ()))
        return SpatialMetadata(
            coordinates=coordinates.copy().reindex(shared_index),
            coordinate_system=str(spatial.get("coordinate_system", "unknown")),
            spot_diameter=float(spatial["spot_diameter"]) if spatial.get("spot_diameter") is not None else None,
            image_uri=str(spatial["image_uri"]) if spatial.get("image_uri") is not None else None,
            provenance=provenance + (f"spatial_mapping:aligned_to_shared_observations:n={len(shared_index)}",),
        )
    raise TypeError("spatial must be SpatialMetadata, pandas.DataFrame, mapping, or None")


def integrate_modalities(
    modalities: Mapping[str, OmicsDataset],
    spatial: SpatialMetadata | pd.DataFrame | Mapping[str, Any] | None = None,
) -> MultiOmicsArtifact:
    """Integrate modality datasets into a JSON-friendly multimodal artifact.

    The integration is deliberately lightweight: modality matrices remain separate,
    all datasets are aligned to the shared observation intersection, and optional
    spatial metadata is attached without importing MuData, Scanpy, or spatial
    packages. The returned :class:`MultiOmicsArtifact` preserves enough structured
    provenance for downstream agents to consume its ``to_dict()`` payload directly.
    """

    coerced = _coerce_modalities(modalities)
    shared_index = _shared_observation_index(coerced)
    aligned = {name: _align_dataset(dataset, shared_index) for name, dataset in coerced.items()}
    shared_obs = _combine_obs(aligned, shared_index)
    spatial_metadata = _coerce_spatial_metadata(spatial, shared_index)

    warnings: list[str] = []
    provenance: list[str] = []
    for name, dataset in aligned.items():
        warnings.extend(str(warning) for warning in dataset.warnings)
        provenance.extend(str(item) for item in dataset.provenance)
        provenance.append(f"modality:{name}:source={dataset.source or 'unknown'}")
    if spatial_metadata is not None:
        provenance.extend(str(item) for item in spatial_metadata.provenance)

    if any(len(dataset.matrix.index) != len(shared_index) for dataset in coerced.values()):
        warnings.append(f"modality_observations_intersected:n={len(shared_index)}")

    return MultiOmicsArtifact(
        modalities=aligned,
        shared_obs=shared_obs,
        spatial=spatial_metadata,
        parameters={
            "method": "shared_observation_intersection",
            "modality_count": len(aligned),
            "shared_observation_count": len(shared_index),
            "modality_names": tuple(aligned.keys()),
        },
        provenance=tuple(dict.fromkeys(provenance + ["integrate_modalities:shared_observation_intersection"])),
        warnings=tuple(dict.fromkeys(warnings)),
    )

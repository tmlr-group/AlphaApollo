"""Build a frozen ranking bundle from existing features and fitted readouts."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from alphadiana.data_preprocess.bio.perturbhd.contracts import (
    PerturbHDCandidateIndex,
    PerturbHDSplitManifest,
    load_contract,
)
from pydantic import AliasChoices, Field, StrictBool, model_validator

from examples.bio.pi_profile import load_pi_profile

from .config import (
    SPLITS,
    FrozenRankingConfig,
    MembershipSource,
    PinnedArtifact,
    Settings,
    Subset,
    add_subset_arguments,
    sha256,
    subset_from_args,
)
from .evidence import SOURCE_FIELDS, _ids, prepare

_DEFAULT_TEMPLATE = Path(__file__).resolve().parents[1] / "configs" / "frozen_ranking_k562.yaml"


class _FitInput(Settings):
    head: Path
    axes: Path


class _SplitInput(Settings):
    split_manifest: Path
    candidate_index: Path | None = None
    state: _FitInput
    database: _FitInput | None = None


class _BundleInputs(Settings):
    test_outcomes_read: StrictBool
    membership_source: MembershipSource = "official"
    state_features: Path
    database_features: Path | None = None
    splits: dict[str, _SplitInput]

    @model_validator(mode="after")
    def check_inputs(self) -> _BundleInputs:
        if self.test_outcomes_read:
            raise ValueError("source fits must declare that TEST outcomes were not read")
        if not self.splits or not set(self.splits) <= set(SPLITS):
            raise ValueError("source inputs must bind split-1, split-2 and split-3")
        return self


class _FitAxes(Settings):
    feature_ids: list[str] = Field(validation_alias=AliasChoices("feature_ids", "gene_ids"))
    phenotype_ids: list[str]
    train_ids: list[str]


@dataclass(frozen=True)
class _Features:
    genes: tuple[str, ...]
    feature_ids: tuple[str, ...]
    values: np.ndarray
    available: np.ndarray


@dataclass(frozen=True)
class _CandidateAxes:
    genes: tuple[str, ...]
    hallmarks: tuple[str, ...]
    train_ids: frozenset[str]


def _resolve(root: Path, path: Path) -> Path:
    return (root / path.expanduser()).resolve()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _pinned(path: Path) -> dict[str, str]:
    return PinnedArtifact(path=path.name, sha256=sha256(path)).model_dump()


def _load_features(path: Path) -> _Features:
    with np.load(path, allow_pickle=False) as archive:
        genes = _ids(archive["genes"].tolist(), f"{path} genes")
        feature_ids = _ids(archive["feature_ids"].tolist(), f"{path} feature_ids")
        values, available = archive["features"], archive["available"]
    if (
        values.shape != (len(genes), len(feature_ids))
        or values.dtype.kind not in "iuf"
        or available.shape != (len(genes),)
        or available.dtype.kind != "b"
    ):
        raise ValueError(f"{path} needs a numeric feature matrix and one boolean mask per gene")
    if not np.isfinite(values[available]).all():
        raise ValueError(f"{path} contains nonfinite available features")
    return _Features(genes, feature_ids, values, available)


def _load_fit_axes(path: Path) -> _FitAxes:
    axes = _FitAxes.model_validate_json(path.read_text(encoding="utf-8"))
    for field in ("feature_ids", "phenotype_ids", "train_ids"):
        _ids(getattr(axes, field), f"{path} {field}")
    return axes


def _candidate_axes(
    root: Path,
    binding: _SplitInput,
    state_axes: _FitAxes,
    membership_source: MembershipSource,
) -> _CandidateAxes:
    membership_path = _resolve(root, binding.split_manifest)
    membership = load_contract(membership_path, PerturbHDSplitManifest)
    if membership.evidence_source != membership_source:
        raise ValueError(f"{membership_path} must contain {membership_source} split membership")
    train_ids = frozenset(
        member.perturbation for member in membership.members if member.split == "train"
    )
    if binding.candidate_index is None:
        return _CandidateAxes(
            membership.test_perturbations, tuple(sorted(state_axes.phenotype_ids)), train_ids
        )

    index_path = _resolve(root, binding.candidate_index)
    index = load_contract(index_path, PerturbHDCandidateIndex)
    if index.unit_id != membership.unit_id:
        raise ValueError(f"{index_path} unit does not match the split manifest")
    genes = tuple(dict.fromkeys(row.pert for row in index.rows))
    hallmarks = tuple(sorted({row.pheno for row in index.rows}))
    if len(index.rows) != len(genes) * len(hallmarks):
        raise ValueError(f"{index_path} must cover every candidate/Hallmark pair")
    return _CandidateAxes(genes, hallmarks, train_ids)


def _build_bank(
    path: Path, features: dict[str, _Features], candidates: dict[str, _CandidateAxes]
) -> None:
    genes = tuple(
        dict.fromkeys(
            gene for rows in (*features.values(), *candidates.values()) for gene in rows.genes
        )
    )
    positions = {gene: i for i, gene in enumerate(genes)}
    arrays: dict[str, np.ndarray | tuple[str, ...]] = {"genes": genes}
    for source, data in features.items():
        feature_key, mask_key = SOURCE_FIELDS[source]
        destination = [positions[gene] for gene in data.genes]
        matrix = np.zeros((len(genes), len(data.feature_ids)), dtype=data.values.dtype)
        matrix[destination] = data.values
        mask = np.zeros(len(genes), dtype=bool)
        mask[destination] = data.available
        arrays.update(
            {feature_key: matrix, mask_key: mask, f"{source}_feature_ids": data.feature_ids}
        )
    np.savez(path, **arrays)


def _head_array(archive, field: str, shape: tuple[int, ...], path: Path) -> np.ndarray:
    array = archive[field]
    if array.shape != shape or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{path} needs a finite numeric {field} array of shape {shape}")
    return array


def _project_head(
    path: Path,
    source: str,
    fit_axes: _FitAxes,
    bank_features: tuple[str, ...],
    candidates: _CandidateAxes,
) -> dict[str, np.ndarray | tuple[str, ...]]:
    features, phenotypes, fit_ids = fit_axes.feature_ids, fit_axes.phenotype_ids, fit_axes.train_ids
    hallmarks = candidates.hallmarks
    if not set(features).issubset(bank_features):
        raise ValueError(f"{path} contains feature IDs missing from the {source} bank")
    if set(phenotypes) != set(hallmarks):
        raise ValueError(f"{path} phenotype IDs differ from the candidate index")
    if not candidates.train_ids.issuperset(fit_ids):
        raise ValueError(f"{path} contains fitted candidates outside official TRAIN")

    with np.load(path, allow_pickle=False) as archive:
        coefficients = _head_array(archive, "coefficients", (len(phenotypes), len(features)), path)
        intercept = _head_array(archive, "intercept", (len(phenotypes),), path)
        scaler_fields = {"x_mean", "x_scale"}.intersection(archive.files)
        if scaler_fields:
            if len(scaler_fields) != 2:
                raise ValueError(f"{path} needs both x_mean and x_scale to fold the fitted scaler")
            mean = _head_array(archive, "x_mean", (len(features),), path)
            scale = _head_array(archive, "x_scale", (len(features),), path)
            if (scale <= 0).any():
                raise ValueError(f"{path} x_scale must be positive")
            # Compose the fitted standardization and linear readout in raw feature space.
            coefficients = coefficients.astype(float) / scale
            intercept = intercept - coefficients @ mean

    bank_columns = {feature: i for i, feature in enumerate(bank_features)}
    target_rows = {phenotype: i for i, phenotype in enumerate(phenotypes)}
    rows = [target_rows[phenotype] for phenotype in hallmarks]
    columns = [bank_columns[feature] for feature in features]
    projected = np.zeros((len(hallmarks), len(bank_features)), dtype=coefficients.dtype)
    projected[:, columns] = coefficients[rows]
    return {
        f"{source}_feature_ids": bank_features,
        f"{source}_train_candidate_ids": tuple(fit_ids),
        f"{source}_coefficients": projected,
        f"{source}_intercept": intercept[rows],
    }


def _write_bundle(
    staging: Path, inputs: _BundleInputs, root: Path, template: Path, subset: Subset | None
) -> None:
    settings = yaml.safe_load(template.read_text(encoding="utf-8"))
    if set(settings["splits"]) != set(SPLITS):
        raise ValueError("launcher template must bind split-1, split-2 and split-3")
    selected = SPLITS if subset is None else subset.splits
    if subset is None and set(inputs.splits) != set(SPLITS):
        raise ValueError("source inputs must bind split-1, split-2 and split-3")
    if not set(selected) <= set(inputs.splits):
        raise ValueError(f"source inputs must bind the subset splits {', '.join(selected)}")
    if subset is not None:
        # A subset bundle binds only the selected splits, so it cannot pass for a full one.
        settings["splits"] = {split: settings["splits"][split] for split in selected}
        settings["subset"] = subset.model_dump(mode="json", exclude_none=True)
    features = {"state": _load_features(_resolve(root, inputs.state_features))}
    if inputs.database_features is not None:
        features["database"] = _load_features(_resolve(root, inputs.database_features))
    state_axes = {
        split: _load_fit_axes(_resolve(root, inputs.splits[split].state.axes)) for split in selected
    }
    candidates = {
        split: _candidate_axes(
            root, inputs.splits[split], state_axes[split], inputs.membership_source
        )
        for split in selected
    }
    settings["membership_source"] = inputs.membership_source
    source_bank = staging / "feature-bank.npz"
    _build_bank(source_bank, features, candidates)
    settings["evidence"] = _pinned(source_bank)
    manifest_splits = {}

    for split in selected:
        binding, axes = inputs.splits[split], candidates[split]
        number = int(split.rsplit("-", 1)[-1])
        split_settings = settings["splits"][split]
        mapper = staging / f"{split}-mapper.npz"
        arrays = {
            "hallmarks": axes.hallmarks,
            **_project_head(
                _resolve(root, binding.state.head),
                "state",
                state_axes[split],
                features["state"].feature_ids,
                axes,
            ),
        }
        if split_settings.get("database_weight", 0) and (
            binding.database is None or "database" not in features
        ):
            raise ValueError(
                f"{split} database weight requires database features and a fitted head"
            )
        if binding.database is not None:
            if "database" not in features:
                raise ValueError(f"{split} database head requires database features")
            arrays.update(
                _project_head(
                    _resolve(root, binding.database.head),
                    "database",
                    _load_fit_axes(_resolve(root, binding.database.axes)),
                    features["database"].feature_ids,
                    axes,
                )
            )
        np.savez(mapper, **arrays)
        split_settings["mapper"] = _pinned(mapper)
        index = staging / f"{split}-candidates.json"
        _write_json(
            index, {"split": number, "candidate_ids": axes.genes, "hallmarks": axes.hallmarks}
        )
        split_settings["candidate_index"] = _pinned(index)
        membership = staging / f"{split}-membership.json"
        shutil.copyfile(_resolve(root, binding.split_manifest), membership)
        manifest_splits[str(number)] = {
            "split": number,
            "heads_sha256": split_settings["mapper"]["sha256"],
            "split_manifest": _pinned(membership),
        }

    manifest = staging / "train-manifest.json"
    _write_json(
        manifest,
        {
            "schema_version": 2,
            "test_outcomes_read": inputs.test_outcomes_read,
            "source_sha256": settings["evidence"]["sha256"],
            "splits": manifest_splits,
        },
    )
    settings["training_manifest"] = _pinned(manifest)
    evaluation = settings.setdefault("evaluation", {})
    evaluation.update(effects=None, parquet_member=None)
    config = FrozenRankingConfig.model_validate(settings)
    profile = load_pi_profile(
        _resolve(template.parent, Path(config.runtime.pi_settings)),
        _resolve(template.parent, Path(config.runtime.pi_models)),
        config.runtime.model,
    )
    profile.stage(staging / "pi")
    settings["runtime"].update(pi_settings="pi/settings.json", pi_models="pi/models.json")
    prepare(config, staging)
    (staging / "frozen-ranking.yaml").write_text(
        yaml.safe_dump(settings, sort_keys=False), encoding="utf-8"
    )


def build_bundle(
    inputs_path: Path,
    output: Path,
    template: Path = _DEFAULT_TEMPLATE,
    subset: Subset | None = None,
) -> Path:
    inputs_path = inputs_path.expanduser().resolve()
    output = output.expanduser()
    template = template.expanduser().resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"bundle destination already exists: {output}")
    inputs = _BundleInputs.model_validate(yaml.safe_load(inputs_path.read_text(encoding="utf-8")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        _write_bundle(staging, inputs, inputs_path.parent, template, subset)
        staging.rename(output)
    return output / "frozen-ranking.yaml"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="YAML binding existing sources")
    parser.add_argument("--out", required=True, type=Path, help="new bundle directory")
    parser.add_argument("--template", default=_DEFAULT_TEMPLATE, type=Path, help="launcher YAML")
    add_subset_arguments(parser)
    args = parser.parse_args(argv)
    try:
        print(build_bundle(args.inputs, args.out, args.template, subset_from_args(args)))
    except (KeyError, OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()

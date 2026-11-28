"""Fit the selected K562 readouts from public TRAIN and assemble a prediction bundle."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from zipfile import BadZipFile, ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import yaml
from alphadiana.data_preprocess.bio.perturbhd.contracts import PerturbHDSplitManifest
from pydantic import Field, model_validator
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .build_bundle import (
    _DEFAULT_TEMPLATE,
    _Features,
    _load_features,
    _write_json,
    build_bundle,
)
from .config import SPLITS, Settings, Subset, add_subset_arguments, sha256, subset_from_args
from .public_inputs import load_k562_splits

_RECIPE = _DEFAULT_TEMPLATE.with_name("frozen_ranking_k562_fit.yaml")
_PUBLIC_REFERENCE = (
    Path(__file__).resolve().parents[3] / "docs/domains/bio/references/weighted-workflow.yaml"
)


class _Readout(Settings):
    target: Literal["effect", "upper_tail"]
    alpha: float = Field(gt=0)


class _Recipe(Settings):
    splits: dict[str, _Readout]

    @model_validator(mode="after")
    def check_splits(self) -> _Recipe:
        if set(self.splits) != set(SPLITS):
            raise ValueError("fit recipe must bind split-1, split-2 and split-3")
        return self


def _extract_member(archive: Path, binding: dict[str, str], output: Path) -> None:
    if sha256(archive) != binding["sha256"]:
        raise ValueError(f"archive differs from the pinned PerturbHD release: {archive}")
    with (
        ZipFile(archive) as source,
        source.open(binding["member"]) as member,
        output.open("xb") as file,
    ):
        shutil.copyfileobj(member, file)
    if sha256(output) != binding["member_sha256"]:
        raise ValueError("K562 Parquet bytes differ from the pinned PerturbHD release")


def _training_matrix(
    parquet: ds.Dataset,
    membership: PerturbHDSplitManifest,
    split: str,
    expected_per_split: dict[str, int],
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    assignments = parquet.to_table(columns=["pert", split])
    for partition in ("train", "val", "test"):
        released = set(
            assignments.filter(pc.equal(assignments[split], partition))["pert"].to_pylist()
        )
        declared = {
            member.perturbation for member in membership.members if member.split == partition
        }
        if released != declared or len(released) != expected_per_split[f"{partition}_genes"]:
            raise ValueError(f"{split} {partition} membership differs from pinned K562 data")

    # Arrow applies the split filter before converting any outcome values to pandas.
    training = parquet.to_table(
        columns=["pert", "pheno", "mean_diff"], filter=ds.field(split) == "train"
    ).to_pandas()
    matrix = training.pivot(index="pert", columns="pheno", values="mean_diff")
    # Parquet may encode genes and Hallmarks as categories in a different order.
    ordered = matrix.loc[sorted(matrix.index), sorted(matrix.columns)]
    expected_shape = expected_per_split["train_genes"], expected_per_split["hallmarks"]
    effects = ordered.to_numpy(dtype=np.float64)
    if effects.shape != expected_shape or not np.isfinite(effects).all():
        raise ValueError(f"{split} needs a finite TRAIN effect for every gene/Hallmark pair")
    return tuple(ordered.index), tuple(ordered.columns), effects


def _fit_head(
    features: _Features,
    train_ids: tuple[str, ...],
    hallmarks: tuple[str, ...],
    effects: np.ndarray,
    readout: _Readout,
    output: Path,
) -> tuple[dict[str, str], int]:
    positions = {
        gene: index for index, gene in enumerate(features.genes) if features.available[index]
    }
    rows = [index for index, gene in enumerate(train_ids) if gene in positions]
    fitted_ids = [train_ids[index] for index in rows]
    if len(fitted_ids) < 2:
        raise ValueError(f"{output.name} needs at least two TRAIN genes with available features")
    values = features.values[[positions[gene] for gene in fitted_ids]]
    targets = effects[rows]
    if readout.target == "upper_tail":
        percentile = rankdata(targets, axis=0, method="average") / len(targets)
        targets = np.square(np.maximum(percentile - 0.8, 0))

    scaler = StandardScaler().fit(values)
    model = Ridge(alpha=readout.alpha, solver="cholesky").fit(scaler.transform(values), targets)
    head_path = output.with_suffix(".npz")
    np.savez(
        head_path,
        coefficients=model.coef_,
        intercept=model.intercept_,
        x_mean=scaler.mean_,
        x_scale=scaler.scale_,
    )
    axes_path = output.with_suffix(".json")
    _write_json(
        axes_path,
        {"feature_ids": features.feature_ids, "phenotype_ids": hallmarks, "train_ids": fitted_ids},
    )
    return {"head": head_path.name, "axes": axes_path.name}, len(rows)


def fit_public_bundle(
    archive: Path,
    split_dir: Path,
    state_features: Path,
    database_features: Path | None,
    output: Path,
    recipe_path: Path = _RECIPE,
    subset: Subset | None = None,
) -> Path:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"bundle destination already exists: {output}")
    recipe = _Recipe.model_validate(yaml.safe_load(recipe_path.read_text(encoding="utf-8")))
    reference = yaml.safe_load(_PUBLIC_REFERENCE.read_text(encoding="utf-8"))["dataset"]
    launcher = yaml.safe_load(_DEFAULT_TEMPLATE.read_text(encoding="utf-8"))
    selected = SPLITS if subset is None else subset.splits
    weighted = [split for split in selected if launcher["splits"][split]["database_weight"]]
    if database_features is None and weighted:
        raise ValueError(f"{', '.join(weighted)} use database evidence; pass --database-features")
    state_features = state_features.resolve()
    features = {"state": _load_features(state_features)}
    source_hashes = {"state": sha256(state_features)}
    if database_features is not None:
        database_features = database_features.resolve()
        features["database"] = _load_features(database_features)
        source_hashes["database"] = sha256(database_features)
    memberships = load_k562_splits(split_dir, selected)
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary)
        member = staging / "k562-effects.parquet"
        _extract_member(archive, reference["archive"], member)
        parquet = ds.dataset(member, format="parquet")
        splits: dict[str, dict[str, str | dict[str, str]]] = {}
        fits = {}
        phenotype_axis = None
        for split, membership in memberships.items():
            path = (split_dir / f"{membership.unit_id}.json").resolve()
            train_ids, hallmarks, effects = _training_matrix(
                parquet, membership, split, reference["expected_per_split"]
            )
            if phenotype_axis is not None and phenotype_axis != hallmarks:
                raise ValueError(f"{split} TRAIN Hallmark axis differs from the other splits")
            phenotype_axis = hallmarks
            splits[split] = {"split_manifest": str(path)}
            counts = {}
            for source in features:
                if source == "database" and not launcher["splits"][split]["database_weight"]:
                    continue
                head, count = _fit_head(
                    features[source],
                    train_ids,
                    hallmarks,
                    effects,
                    recipe.splits[split],
                    staging / f"{split}-{source}",
                )
                splits[split][source] = head
                counts[source] = count
            fits[split] = {
                **recipe.splits[split].model_dump(),
                "fit_rows": counts,
                "split_manifest_digest": membership.digest,
            }

        inputs_path = staging / "sources.yaml"
        inputs_path.write_text(
            yaml.safe_dump(
                {
                    "test_outcomes_read": False,
                    "membership_source": "artifact-derived",
                    "state_features": str(state_features),
                    "database_features": database_features and str(database_features),
                    "splits": splits,
                }
            ),
            encoding="utf-8",
        )
        bundle = build_bundle(inputs_path, staging / "bundle", subset=subset).parent
        _write_json(
            bundle / "refit-provenance.json",
            {
                "origin": "public-input-refit",
                "test_outcomes_read": False,
                "archive_sha256": reference["archive"]["sha256"],
                "member_sha256": reference["archive"]["member_sha256"],
                "feature_sha256": source_hashes,
                "splits": fits,
            },
        )
        bundle.rename(output)
    return output / "frozen-ranking.yaml"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="pinned PerturbHD archive")
    parser.add_argument(
        "--split-dir", required=True, type=Path, help="directory of imported split manifests"
    )
    parser.add_argument("--state-features", required=True, type=Path, help="STATE feature NPZ")
    parser.add_argument(
        "--database-features",
        type=Path,
        help="database NPZ; required unless every selected split has database_weight 0",
    )
    parser.add_argument("--out", required=True, type=Path, help="new bundle directory")
    parser.add_argument("--recipe", type=Path, default=_RECIPE, help="target and alpha per split")
    add_subset_arguments(parser)
    args = parser.parse_args(argv)
    try:
        print(
            fit_public_bundle(
                args.archive,
                args.split_dir,
                args.state_features,
                args.database_features,
                args.out,
                args.recipe,
                subset_from_args(args),
            )
        )
    except (KeyError, OSError, ValueError, yaml.YAMLError, BadZipFile) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()

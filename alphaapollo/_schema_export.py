"""Verify base JSON schemas, with explicit optional integration profiles."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from alphacore.artifacts.schemas import SCHEMA_MODELS as ARTIFACT_MODELS
from alphacore.execution.tools.schemas import SCHEMA_MODELS as TOOL_MODELS
from pydantic import BaseModel

from alphaapollo.records.trajectory.schemas import SCHEMA_MODELS as TRAJECTORY_MODELS


@dataclass(frozen=True, slots=True)
class SchemaOwner:
    package: str
    models: dict[str, type[BaseModel]]
    legacy_resource_package: str | None = None


# Historical Core wheels predate their canonical packaged schema resources.
# Retain only these two named compatibility locations during provider rollout.
SCHEMA_OWNERS = (
    SchemaOwner("alphacore.artifacts", ARTIFACT_MODELS, "alphaapollo.common.artifacts"),
    SchemaOwner("alphacore.execution.tools", TOOL_MODELS, "alphaapollo.common.execution.tools"),
    SchemaOwner("alphaapollo.records.trajectory", TRAJECTORY_MODELS),
)
_OPTIONAL_EXTRAS = {"diana": "evaluation", "hebe": "learning"}


def schema_owners(*, integrations: Sequence[str] = ()) -> tuple[SchemaOwner, ...]:
    """Select explicit schema profiles without importing unselected providers."""
    owners = list(SCHEMA_OWNERS)
    for integration in dict.fromkeys(integrations):
        if integration not in _OPTIONAL_EXTRAS:
            raise ValueError(f"unknown schema integration: {integration!r}")
        try:
            module = importlib.import_module(f"alphaapollo.integrations.{integration}.schemas")
            owners.extend(module.schema_owners())
        except ModuleNotFoundError as error:
            if error.name != f"alpha{integration}":
                raise
            raise ImportError(
                f"Schema integration {integration!r} requires alphaapollo"
                f"[{_OPTIONAL_EXTRAS[integration]}] from the validated package combination."
            ) from error
    return tuple(owners)


def _package_schema_directory(package: str) -> Path:
    module = importlib.import_module(package)
    module_path = getattr(module, "__file__", None)
    if module_path is None:
        raise RuntimeError(f"package {package} has no filesystem location")
    return Path(module_path).with_name("json")


def schema_resource_directory(owner: SchemaOwner) -> Path:
    """Prefer canonical resources; only an absent directory permits old Core."""
    directory = _package_schema_directory(owner.package)
    if not directory.exists() and owner.legacy_resource_package is not None:
        return _package_schema_directory(owner.legacy_resource_package)
    return directory


def _snapshot_dir(owner: SchemaOwner) -> Path:
    """Retain the old private helper for callers during staged migration."""
    return schema_resource_directory(owner)


def rendered_schemas(*, integrations: Sequence[str] = ()) -> dict[tuple[str, str], str]:
    return {
        (owner.package, f"{name}.json"): (
            json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"
        )
        for owner in schema_owners(integrations=integrations)
        for name, model in owner.models.items()
    }


def write_snapshots(*, integrations: Sequence[str] = ()) -> None:
    rendered = rendered_schemas(integrations=integrations)
    for owner in schema_owners(integrations=integrations):
        directory = schema_resource_directory(owner)
        directory.mkdir(parents=True, exist_ok=True)
        expected = {filename for package, filename in rendered if package == owner.package}
        for stale in directory.glob("*.json"):
            if stale.name not in expected:
                stale.unlink()
        for filename in sorted(expected):
            directory.joinpath(filename).write_text(
                rendered[(owner.package, filename)], encoding="utf-8"
            )


def check_snapshots(*, integrations: Sequence[str] = ()) -> list[str]:
    owners = {owner.package: owner for owner in schema_owners(integrations=integrations)}
    mismatches: list[str] = []
    for (package, filename), expected in rendered_schemas(integrations=integrations).items():
        path = schema_resource_directory(owners[package]) / filename
        try:
            actual = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mismatches.append(f"{package}:{filename}")
            continue
        if actual != json.loads(expected):
            mismatches.append(f"{package}:{filename}")
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--integration",
        choices=sorted(_OPTIONAL_EXTRAS),
        action="append",
        default=[],
        help="also verify or generate the selected optional provider's schemas",
    )
    args = parser.parse_args()
    if args.write:
        write_snapshots(integrations=args.integration)
        return 0
    mismatches = check_snapshots(integrations=args.integration)
    if mismatches:
        parser.error(
            "JSON Schema snapshots are missing or stale: "
            + ", ".join(mismatches)
            + "; run python -m alphaapollo._schema_export --write with the same integration flags"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SCHEMA_OWNERS",
    "SchemaOwner",
    "check_snapshots",
    "main",
    "rendered_schemas",
    "schema_owners",
    "schema_resource_directory",
    "write_snapshots",
]

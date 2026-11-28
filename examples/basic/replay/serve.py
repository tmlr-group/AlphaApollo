"""Serve the bundled AlphaApollo BIO and MATH demos, plus VLA when its bundle is present.

Run from the repository root with ``python examples/basic/replay/serve.py``. Optional paths let
reviewers substitute newer recorded bundles without changing the UI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from examples.basic.replay.ui.app import serve  # noqa: E402

DEMO_ROOT = Path(__file__).resolve().parent
BUNDLES = DEMO_ROOT / "bundles"
INDEX = BUNDLES / "index.json"


def bundled_math_runs(index_path: Path = INDEX) -> tuple[Path, ...]:
    """Resolve the ordered MATH replay list from the bundle registry."""

    raw = json.loads(index_path.read_text(encoding="utf-8"))
    try:
        math = raw["domains"]["math"]
        root_name = math["root"]
        records = math["runs"]
        default_run = math["default_run"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid MATH bundle registry: {index_path}") from exc
    if not isinstance(root_name, str) or not isinstance(records, list) or not records:
        raise ValueError(f"invalid MATH bundle registry: {index_path}")

    bundle_root = index_path.parent.resolve()
    math_root = (bundle_root / root_name).resolve()
    if not math_root.is_relative_to(bundle_root):
        raise ValueError(f"MATH bundle root leaves the bundle directory: {root_name}")

    by_id: dict[str, Path] = {}
    ordered_ids: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"invalid MATH run entry in {index_path}")
        run_id = record.get("id")
        relative = record.get("path")
        if not isinstance(run_id, str) or not run_id or not isinstance(relative, str):
            raise ValueError(f"invalid MATH run entry in {index_path}")
        if run_id in by_id:
            raise ValueError(f"duplicate MATH run id {run_id!r} in {index_path}")
        path = (math_root / relative).resolve()
        if not path.is_relative_to(math_root):
            raise ValueError(f"MATH replay leaves its bundle root: {relative}")
        if Path(relative).parts[0] != run_id:
            raise ValueError(f"MATH run {run_id!r} must own its fixture directory")
        if not path.is_file():
            raise ValueError(f"no MATH replay at {path}")
        by_id[run_id] = path
        ordered_ids.append(run_id)
    if default_run not in by_id:
        raise ValueError(f"unknown default MATH run {default_run!r} in {index_path}")
    ordered_ids.remove(default_run)
    return tuple(by_id[run_id] for run_id in (default_run, *ordered_ids))


def bundled_vla_bundle(index_path: Path = INDEX) -> Path | None:
    """Resolve the registered VLA bundle, or None when it is not checked out.

    VLA is optional: a registry entry whose root has no ``manifest.json`` is skipped so
    distributions that omit the VLA fixture still serve BIO and MATH.
    """

    raw = json.loads(index_path.read_text(encoding="utf-8"))
    domains = raw.get("domains") if isinstance(raw, dict) else None
    if not isinstance(domains, dict):
        raise ValueError(f"invalid bundle registry: {index_path}")
    vla = domains.get("vla")
    if vla is None:
        return None
    root_name = vla.get("root") if isinstance(vla, dict) else None
    if not isinstance(root_name, str) or not root_name:
        raise ValueError(f"invalid VLA bundle registry: {index_path}")
    bundle_root = index_path.parent.resolve()
    vla_root = (bundle_root / root_name).resolve()
    if not vla_root.is_relative_to(bundle_root):
        raise ValueError(f"VLA bundle root leaves the bundle directory: {root_name}")
    return vla_root if (vla_root / "manifest.json").is_file() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bio-runs", type=Path, default=BUNDLES / "bio")
    parser.add_argument(
        "--vla-bundle",
        type=Path,
        help="VLA bundle to show; defaults to the registered bundle, hidden when absent",
    )
    parser.add_argument(
        "--math-data",
        type=Path,
        help="open one compatible MATH replay instead of the registered task bundle",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()

    if not args.bio_runs.is_dir():
        raise SystemExit(f"no BIO demo runs at {args.bio_runs}")
    if args.vla_bundle is not None and not (args.vla_bundle / "manifest.json").is_file():
        raise SystemExit(f"no VLA demo manifest at {args.vla_bundle}")
    if args.math_data is not None and not args.math_data.is_file():
        raise SystemExit(f"no MATH replay at {args.math_data}")
    try:
        math_runs = None if args.math_data is not None else bundled_math_runs()
        vla_bundle = args.vla_bundle if args.vla_bundle is not None else bundled_vla_bundle()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from exc
    serve(
        args.bio_runs,
        host=args.host,
        port=args.port,
        vla_bundle=vla_bundle,
        math_data=args.math_data,
        math_runs=math_runs,
    )


if __name__ == "__main__":
    main()

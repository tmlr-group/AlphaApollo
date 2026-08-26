"""Prepare canonical LIBERO task metadata from AlphaApollo's pinned checkout.

The formal source is ``third_party/libero`` at the revision recorded by the
repository gitlink. Preparation reads the official ``get_benchmark_dict()`` API
and emits one row per Task and Initial State. It does not read Demonstration
trajectories or start a Simulator.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

from alphaapollo.data_preprocess.core import (
    BuildRequest,
    ExistingPolicy,
    OutputFormat,
    PreparedDataset,
    prepare_dataset,
)
from alphaapollo.data_preprocess.io import default_root
from alphaapollo.data_preprocess.robotics._prepare_libero.checkout import benchmark_api
from alphaapollo.data_preprocess.robotics._prepare_libero.provenance import (
    PINNED_LIBERO_REVISION,
    require_pinned_source,
)
from alphaapollo.data_preprocess.robotics._prepare_libero.rows import (
    DEFAULT_SPLIT,
    LIBERO_SUITES,
    canonical_normalizer,
    canonical_rows,
    nonempty_string,
    nonnegative_integer,
    suite_name,
)

__all__ = ["LIBERO_SUITES", "PINNED_LIBERO_REVISION", "prepare"]

BUILDER_NAME = "libero"
BUILDER_VERSION = "8"


def prepare(
    *,
    suite: str,
    environment_version: str,
    task_order_index: int = 0,
    dataset_name: str | None = None,
    output_root: Path | None = None,
    dataset_version: str = "v1",
    split: str | None = None,
    output_format: OutputFormat | str = OutputFormat.PARQUET,
    if_exists: ExistingPolicy | str = ExistingPolicy.REUSE,
    dataset_license: str = "unverified",
    original_content_owner: str = "unverified",
    original_content_license: str = "unverified",
) -> PreparedDataset:
    """Prepare official Task × Initial State rows from the pinned submodule.

    ``environment_version`` records the runtime compatibility label carried by
    the prepared task. It does not select LIBERO source files; formal evaluation
    profiles and runtime preflight remain responsible for enforcing that label.
    """

    normalized_suite = suite_name(suite)
    environment_version = nonempty_string(
        environment_version,
        field="environment_version",
    )
    task_order_index = nonnegative_integer(task_order_index, field="task_order_index")
    split_name = (
        DEFAULT_SPLIT[normalized_suite] if split is None else nonempty_string(split, field="split")
    )
    dataset_license = nonempty_string(dataset_license, field="dataset_license")
    original_content_owner = nonempty_string(
        original_content_owner,
        field="original_content_owner",
    )
    original_content_license = nonempty_string(
        original_content_license,
        field="original_content_license",
    )

    source_root, source_revision = require_pinned_source()
    source_id = dataset_name or normalized_suite
    source_name = (
        "libero://pinned/"
        f"{quote(source_revision, safe='')}/"
        f"{quote(normalized_suite, safe='')}/"
        f"{task_order_index}"
    )
    request = BuildRequest(
        dataset_name=source_id,
        dataset_version=dataset_version,
        data_source=source_name,
        revision=source_revision,
        splits=(split_name,),
        output_root=output_root or default_root(),
        output_format=OutputFormat(output_format),
        if_exists=ExistingPolicy(if_exists),
    )

    with benchmark_api(source_root) as get_benchmark_dict:
        rows = canonical_rows(
            get_benchmark_dict,
            suite=normalized_suite,
            task_order_index=task_order_index,
        )

    return prepare_dataset(
        request,
        canonical_normalizer(
            suite=normalized_suite,
            environment_version=environment_version,
            source_revision=source_revision,
            dataset_license=dataset_license,
            original_content_owner=original_content_owner,
            original_content_license=original_content_license,
        ),
        builder_name=BUILDER_NAME,
        builder_version=BUILDER_VERSION,
        build_options={
            "source_mode": "pinned-submodule",
            "suite": normalized_suite,
            "task_order_index": task_order_index,
            "environment_version": environment_version,
            "source_revision": source_revision,
            "dataset_license": dataset_license,
            "original_content_owner": original_content_owner,
            "original_content_license": original_content_license,
        },
        source_rows={split_name: rows},
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=LIBERO_SUITES)
    parser.add_argument(
        "--environment-version",
        required=True,
        help=(
            "Runtime compatibility label recorded in prepared tasks; the evaluation "
            "profile remains authoritative at execution time."
        ),
    )
    parser.add_argument(
        "--dataset-name",
        help="Prepared Dataset name; defaults to the selected LIBERO suite.",
    )
    parser.add_argument("--dataset-version", default="v1")
    parser.add_argument(
        "--task-order-index",
        type=int,
        default=0,
        help="Official LIBERO task-order index; defaults to 0.",
    )
    parser.add_argument(
        "--splits",
        help="Prepared split name; defaults to train for libero_90 and test otherwise.",
    )
    parser.add_argument("--output-root", type=Path, default=default_root())
    parser.add_argument(
        "--format", choices=[item.value for item in OutputFormat], default="parquet"
    )
    parser.add_argument(
        "--if-exists", choices=[item.value for item in ExistingPolicy], default="reuse"
    )
    parser.add_argument("--dataset-license", default="unverified")
    parser.add_argument("--original-content-owner", default="unverified")
    parser.add_argument("--original-content-license", default="unverified")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    splits = (
        None
        if args.splits is None
        else tuple(split.strip() for split in args.splits.split(",") if split.strip())
    )
    if args.splits is not None and len(splits or ()) != 1:
        parser.error("LIBERO preparation accepts exactly one --splits value")
    prepared = prepare(
        suite=args.suite,
        environment_version=args.environment_version,
        task_order_index=args.task_order_index,
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
        split=(splits or (None,))[0],
        output_root=args.output_root,
        output_format=args.format,
        if_exists=args.if_exists,
        dataset_license=args.dataset_license,
        original_content_owner=args.original_content_owner,
        original_content_license=args.original_content_license,
    )
    print(prepared.root)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the module CLI
    raise SystemExit(main())

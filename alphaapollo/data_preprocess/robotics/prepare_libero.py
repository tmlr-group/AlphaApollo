"""Prepare LIBERO task metadata with AlphaApollo's shared dataset contracts.

The input is a metadata-only JSON, JSONL, Parquet, or Hugging Face dataset. One
row describes one LIBERO task and names its demonstration asset; this preparer
does not read HDF5 trajectories, import LIBERO, or start a simulator. ``core.py``
and ``io.py`` remain the owners of identity, validation, public/private
separation, manifests, integrity checks, and atomic writes.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.data_preprocess.core import (
    BuildRequest,
    ExistingPolicy,
    NormalizeContext,
    OutputFormat,
    PreparedDataset,
    PreparedExample,
    prepare_dataset,
    raw_digest,
    task_uid,
)
from alphaapollo.data_preprocess.io import default_root, resolve_hub_revision

__all__ = ["LIBERO_SUITES", "prepare"]


BUILDER_NAME = "libero"
BUILDER_VERSION = "2"
LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_90",
    "libero_10",
)

_DEFAULT_SPLIT = {
    "libero_spatial": "test",
    "libero_object": "test",
    "libero_goal": "test",
    "libero_90": "train",
    "libero_10": "test",
}
_INSTRUCTION_KEYS = (
    "language",
    "task_language",
    "instruction",
    "language_instruction",
    "problem",
    "question",
    "prompt",
)
_ID_KEYS = ("task_id", "task_uid", "id", "source_record_id")
_SUITE_KEYS = ("suite", "benchmark_suite", "category")
_DEMONSTRATION_ID_KEYS = ("demonstration_id", "demo_id", "episode_id")
_DEMONSTRATION_PATH_KEYS = ("demonstration_path", "demo_path")
_TASK_NAME_KEYS = ("task_name", "name")
_PROBLEM_FOLDER_KEYS = ("problem_folder",)
_BDDL_KEYS = ("bddl_file", "bddl_file_name")
_INIT_STATES_KEYS = ("init_states_file", "initial_states_file")
_PROVENANCE_KEYS = frozenset(
    {
        "source_uri",
        "source_revision",
        "dataset_license",
        "original_content_owner",
        "original_content_license",
    }
)


def _first_present(
    raw: Mapping[str, Any],
    names: Sequence[str],
    label: str,
) -> tuple[str, Any]:
    for name in names:
        if name in raw and raw[name] is not None:
            return name, raw[name]
    raise ValueError(f"LIBERO row is missing {label}; tried {list(names)}")


def _optional_present(
    raw: Mapping[str, Any],
    names: Sequence[str],
) -> tuple[str | None, Any | None]:
    for name in names:
        if name in raw and raw[name] is not None:
            return name, raw[name]
    return None, None


def _nonempty_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"LIBERO {field} must be a non-empty string")
    return value.strip()


def _nonnegative_integer(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"LIBERO {field} must be a non-negative integer")
    if isinstance(value, int):
        converted = value
    elif isinstance(value, str) and value.strip().isdigit():
        converted = int(value.strip())
    else:
        raise ValueError(f"LIBERO {field} must be a non-negative integer")
    if converted < 0:
        raise ValueError(f"LIBERO {field} must be a non-negative integer")
    return converted


def _suite_name(value: Any) -> str:
    suite = _nonempty_string(value, field="suite")
    if suite not in LIBERO_SUITES:
        raise ValueError(
            f"unsupported LIBERO suite {suite!r}; expected one of {list(LIBERO_SUITES)}"
        )
    return suite


def _row_suite(raw: Mapping[str, Any], configured_suite: str) -> tuple[str, str | None]:
    source_key, value = _optional_present(raw, _SUITE_KEYS)
    if source_key is None:
        return configured_suite, None
    row_suite = _suite_name(value)
    if row_suite != configured_suite:
        raise ValueError(
            f"LIBERO row suite {row_suite!r} does not match configured suite {configured_suite!r}"
        )
    return row_suite, source_key


def _source_record_id(
    raw: Mapping[str, Any],
    *,
    suite: str,
    task_order_index: int,
    task_index: int,
    task_name: str,
) -> tuple[str, str]:
    source_key, value = _optional_present(raw, _ID_KEYS)
    if source_key is not None:
        if (
            isinstance(value, bool)
            or isinstance(value, Mapping | Sequence)
            and not isinstance(value, str | bytes)
        ):
            raise ValueError("LIBERO task id must be a string or scalar")
        record_id = str(value).strip()
        if not record_id:
            raise ValueError("LIBERO task id must be non-empty")
        return record_id, source_key
    return f"{suite}:{task_order_index}:{task_index}:{task_name}", "derived"


def _row_provenance(
    raw: Mapping[str, Any],
    *,
    default_uri: str,
    default_revision: str,
) -> tuple[str, str]:
    raw_uri = raw.get("source_uri")
    raw_revision = raw.get("source_revision")
    source_uri = default_uri if raw_uri is None else _nonempty_string(raw_uri, field="source_uri")
    source_revision = (
        default_revision
        if raw_revision is None
        else _nonempty_string(raw_revision, field="source_revision")
    )
    return source_uri, source_revision


def _normalizer(
    *,
    suite: str,
    source_uri: str,
    source_revision: str,
    dataset_license: str,
    original_content_owner: str,
    original_content_license: str,
):
    def normalize(raw: Mapping[str, Any], context: NormalizeContext) -> PreparedExample:
        row_suite, suite_key = _row_suite(raw, suite)
        instruction_key, instruction_value = _first_present(
            raw, _INSTRUCTION_KEYS, "task instruction"
        )
        task_name_key, task_name_value = _first_present(raw, _TASK_NAME_KEYS, "task name")
        demo_path_key, demo_path_value = _first_present(
            raw, _DEMONSTRATION_PATH_KEYS, "demonstration path"
        )
        problem_folder_key, problem_folder_value = _first_present(
            raw, _PROBLEM_FOLDER_KEYS, "problem folder"
        )
        bddl_key, bddl_value = _first_present(raw, _BDDL_KEYS, "BDDL file")
        init_states_key, init_states_value = _first_present(
            raw, _INIT_STATES_KEYS, "initial-states file"
        )

        instruction = _nonempty_string(instruction_value, field="task instruction")
        task_name = _nonempty_string(task_name_value, field="task name")
        demonstration_path = _nonempty_string(demo_path_value, field="demonstration path")
        problem_folder = _nonempty_string(problem_folder_value, field="problem folder")
        bddl_file = _nonempty_string(bddl_value, field="BDDL file")
        init_states_file = _nonempty_string(init_states_value, field="initial-states file")
        environment_version = _nonempty_string(
            raw.get("environment_version"),
            field="environment_version",
        )
        task_order_index = _nonnegative_integer(
            raw.get("task_order_index", 0), field="task_order_index"
        )
        task_index = _nonnegative_integer(raw.get("task_index"), field="task_index")
        initial_state_index = _nonnegative_integer(
            raw.get("initial_state_index", 0), field="initial_state_index"
        )
        record_id, id_key = _source_record_id(
            raw,
            suite=row_suite,
            task_order_index=task_order_index,
            task_index=task_index,
            task_name=task_name,
        )
        demo_id_key, demo_id_value = _optional_present(raw, _DEMONSTRATION_ID_KEYS)
        demonstration_id = (
            demonstration_path
            if demo_id_key is None
            else _nonempty_string(demo_id_value, field="demonstration id")
        )
        row_source_uri, row_source_revision = _row_provenance(
            raw,
            default_uri=source_uri,
            default_revision=source_revision,
        )

        consumed_keys = {
            instruction_key,
            task_name_key,
            demo_path_key,
            problem_folder_key,
            bddl_key,
            init_states_key,
            "task_order_index",
            "task_index",
            "initial_state_index",
            "environment_version",
            *_PROVENANCE_KEYS,
        }
        if suite_key is not None:
            consumed_keys.add(suite_key)
        if id_key != "derived":
            consumed_keys.add(id_key)
        if demo_id_key is not None:
            consumed_keys.add(demo_id_key)
        source_metadata = {key: value for key, value in raw.items() if key not in consumed_keys}
        backend_metadata = {
            "suite": row_suite,
            "task_order_index": task_order_index,
            "task_index": task_index,
            "task_name": task_name,
            "problem_folder": problem_folder,
            "bddl_file": bddl_file,
            "init_states_file": init_states_file,
            "demonstration_id": demonstration_id,
            "demonstration_path": demonstration_path,
            "initial_state_index": initial_state_index,
        }

        return PreparedExample(
            task_uid=task_uid(context.source_id, record_id),
            source_id=context.source_id,
            source_record_id=record_id,
            source_order=context.source_order,
            split=context.split,
            group_id=row_suite,
            statement=instruction,
            domain="robotics",
            answer="environment",
            answer_type="none",
            env_payload={
                "benchmark": "libero",
                "environment_version": environment_version,
                **backend_metadata,
            },
            extra={
                "benchmark": "libero",
                "environment_version": environment_version,
                **backend_metadata,
                "source_instruction_key": instruction_key,
                "source_id_key": id_key,
                "source_suite_key": suite_key or "configured",
                "source_demo_id_key": demo_id_key or demo_path_key,
                "source_fields": sorted(raw),
                "source_metadata": source_metadata,
            },
            grader_id="environment_success",
            source_uri=row_source_uri,
            source_revision=row_source_revision,
            dataset_license=dataset_license,
            original_content_owner=original_content_owner,
            original_content_license=original_content_license,
            raw_digest=raw_digest(raw),
            builder_version=context.builder_version,
        )

    return normalize


def prepare(
    *,
    data_source: str,
    suite: str,
    dataset_name: str | None = None,
    output_root: Path | None = None,
    dataset_version: str = "v1",
    revision: str | None = None,
    splits: Sequence[str] | None = None,
    output_format: OutputFormat | str = OutputFormat.PARQUET,
    if_exists: ExistingPolicy | str = ExistingPolicy.REUSE,
    dataset_license: str = "CC-BY-4.0",
    original_content_owner: str = "Lifelong Robot Learning",
    original_content_license: str = "CC-BY-4.0",
) -> PreparedDataset:
    """Prepare one LIBERO suite without importing or mutating the simulator."""

    normalized_suite = _suite_name(suite)
    split_names = tuple(splits) if splits is not None else (_DEFAULT_SPLIT[normalized_suite],)
    local_source = Path(data_source).expanduser().exists()
    if revision is not None and local_source:
        raise ValueError(
            f"revision {revision!r} was given for the local source {data_source!r}; a local "
            "file has no Hub commit and is fingerprinted by its content, so recording the "
            "revision would claim provenance the build does not have"
        )
    request = BuildRequest(
        dataset_name=dataset_name or normalized_suite,
        dataset_version=dataset_version,
        data_source=data_source,
        revision=revision,
        splits=split_names,
        output_root=output_root or default_root(),
        output_format=OutputFormat(output_format),
        if_exists=ExistingPolicy(if_exists),
    )
    if revision is None and not local_source:
        revision = resolve_hub_revision(data_source)
        request = replace(request, revision=revision)
    source_uri = (
        Path(data_source).expanduser().resolve().as_uri()
        if local_source
        else f"https://huggingface.co/datasets/{data_source}"
    )

    return prepare_dataset(
        request,
        _normalizer(
            suite=normalized_suite,
            source_uri=source_uri,
            source_revision=revision or "local",
            dataset_license=dataset_license,
            original_content_owner=original_content_owner,
            original_content_license=original_content_license,
        ),
        builder_name=BUILDER_NAME,
        builder_version=BUILDER_VERSION,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-source",
        required=True,
        help="Hub repo id or local metadata-only .parquet/.jsonl/.json source.",
    )
    parser.add_argument("--suite", required=True, choices=LIBERO_SUITES)
    parser.add_argument(
        "--dataset-name",
        help="Prepared dataset name; defaults to the selected LIBERO suite.",
    )
    parser.add_argument("--dataset-version", default="v1")
    parser.add_argument("--revision", help="Pin a Hub commit; refused for local sources.")
    parser.add_argument(
        "--splits",
        help="Comma-separated source splits. Defaults to train for libero_90 and test otherwise.",
    )
    parser.add_argument("--output-root", type=Path, default=default_root())
    parser.add_argument(
        "--format", choices=[item.value for item in OutputFormat], default="parquet"
    )
    parser.add_argument(
        "--if-exists", choices=[item.value for item in ExistingPolicy], default="reuse"
    )
    parser.add_argument("--dataset-license", default="CC-BY-4.0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    splits = (
        None
        if args.splits is None
        else tuple(split.strip() for split in args.splits.split(",") if split.strip())
    )
    prepared = prepare(
        data_source=args.data_source,
        suite=args.suite,
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
        revision=args.revision,
        splits=splits,
        output_root=args.output_root,
        output_format=args.format,
        if_exists=args.if_exists,
        dataset_license=args.dataset_license,
    )
    print(prepared.root)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the module CLI
    raise SystemExit(main())

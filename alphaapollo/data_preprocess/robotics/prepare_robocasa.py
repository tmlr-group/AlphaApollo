# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare the vendored RoboCasa365 task-suite snapshot.

RoboCasa tasks are not Q&A records: correctness is decided by the
simulator's success predicate, not by comparing an answer string. The row
records the contract's environment-grading shape — ``answer="environment"``
with ``answer_type="none"`` — while the real payload, one pinned
``(task_name, layout_id, style_id, obj_instance_split)`` scenario, travels
in ``env_payload``, the reserved private channel for in-loop environment
reward. ``grader_id`` is ``environment_success``: the environment, not a
text scorer, decides the outcome.

The private payload follows the shared robotics envelope contract:
``benchmark`` and ``environment_version`` are explicit named fields (they
feed ``RobotTask.benchmark`` / ``RobotTask.environment_version`` in the
integration layer), and everything else in the payload is backend task
metadata. ``obj_instance_split`` pins the official object pool
(``"pretrain"`` for the leaderboard-matched setting, ``"target"`` for the
disjoint diagnostic split); the scenario's ``simulator_seed`` rides under
that name so the evaluator-owned seed rule consumes it, and the official
per-task horizon from the upstream ``dataset_registry`` rides as
``max_episode_steps`` so both evaluation entry points use the task's own
policy budget. The environment version is a *required* build-time input,
not provenance: it names the robocasa/robosuite checkout that sampled the
scenes, which is exactly what decides the instructions' wording — a dataset
prepared against one checkout will not validate on another (#256 review).

The snapshot is regenerated deterministically from the installed
RoboCasa365 runtime (``generate_robocasa_snapshot``) under the ENPIRE
(arXiv 2606.19980) task-stable-seed protocol from generator seed 42; each
row's instruction is recorded from that scenario's own ``ep_meta`` lang, so
it embeds the sampled object names. A prepared dataset covers the selected
``--suite`` (``atomic_seen``, ``composite_seen``, or ``composite_unseen``),
or all three with ``--suite all``, of the official ``target50`` task set.

The snapshot is an AlphaApollo-derived task-suite manifest, not the official
RoboCasa demonstration datasets (LeRobot trajectory data for VLA training,
out of scope); its provenance — protocol, seed, upstream pins, horizon
sourcing — is recorded beside it in ``snapshots/*.meta.json`` and the
regeneration procedure lives in ``UPSTREAM.md`` beside this module.
Preparation requires that sidecar and refuses to publish an identity whose
robocasa or robosuite commit disagrees with the checkouts the snapshot
actually measured, so data generated on an arbitrary runtime cannot pass as
the official one (PR #434 review).
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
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
from alphaapollo.data_preprocess.io import default_root

__all__ = ["SNAPSHOT_PATH", "SUITES", "prepare"]

BUILDER_NAME = "robocasa"
BUILDER_VERSION = "4"
# Version 2 pins global numpy before both scene builds. Unversioned snapshots
# used the old construction protocol and must be regenerated, not relabeled.
SNAPSHOT_PROTOCOL_VERSION = 2
# The vendored snapshot ships as package data beside this module; io.py
# fingerprints a local path by content, which is exactly the provenance a
# machine-generated snapshot has (no Hub commit to name). The committed file
# is the full default sweep (target50, generator seed 42); regenerate it with
# generate_robocasa_snapshot before the first build (see UPSTREAM.md).
SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshots" / "robocasa365_target50.jsonl"
SUITES = frozenset({"atomic_seen", "composite_seen", "composite_unseen"})
_OBJECT_INSTANCE_SPLITS = frozenset({"pretrain", "target"})
_MAPPED_FIELDS = frozenset(
    {
        "id",
        "suite",
        "instruction",
        "horizon",
        "task_name",
        "layout_id",
        "style_id",
        "obj_instance_split",
        "simulator_seed",
    }
)


def _integer_field(raw: Mapping[str, Any], field: str, record_id: str, *, minimum: int) -> int:
    """Validate one integer row field, refusing silent truncation."""

    if field not in raw:
        raise ValueError(f"RoboCasa row {record_id!r} is missing {field}")
    value = raw[field]
    if isinstance(value, bool):
        # int(True) == 1 would silently pass validation (same stance
        # prepare_aime takes on boolean answers).
        raise ValueError(f"RoboCasa row {record_id!r} has a boolean {field}")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"RoboCasa row {record_id!r} has a non-integer {field}: {value!r}")
    number = int(value)
    if number < minimum:
        raise ValueError(
            f"RoboCasa row {record_id!r} has {field}={number}; RoboCasa expects >= {minimum}"
        )
    return number


def _snapshot_path(data_source: str | None) -> Path:
    return Path(data_source).expanduser().resolve() if data_source is not None else SNAPSHOT_PATH


_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def _measured_commit(pin: object, package: str, sidecar: Path) -> str:
    """The full commit SHA the sidecar recorded for one upstream checkout.

    The generator writes ``version+sha`` compounds; only a full 40-character
    sha identifies a checkout unambiguously, so short and unresolved pins are
    refused rather than compared loosely (PR #434 review).
    """

    segments = (
        [part for part in pin.split("+") if _COMMIT_SHA.fullmatch(part)]
        if isinstance(pin, str)
        else []
    )
    if len(segments) != 1:
        raise ValueError(
            f"RoboCasa snapshot sidecar {sidecar} does not record a full "
            f"40-character commit SHA for {package}: {pin!r}; regenerate the "
            "snapshot with generate_robocasa_snapshot so the measured "
            "checkout is recorded"
        )
    return segments[0]


def _validate_snapshot_protocol_version(meta: Mapping[str, Any], sidecar: Path) -> None:
    """Refuse incompatible scene-generation semantics at every snapshot reader."""

    protocol = meta.get("protocol")
    version = protocol.get("version") if isinstance(protocol, Mapping) else None
    if type(version) is not int or version != SNAPSHOT_PROTOCOL_VERSION:
        raise ValueError(
            f"RoboCasa snapshot sidecar {sidecar} has unsupported protocol.version "
            f"{version!r}; expected {SNAPSHOT_PROTOCOL_VERSION}; regenerate the snapshot "
            "with generate_robocasa_snapshot in a clean sweep directory, then run --check"
        )


def _validate_snapshot_provenance(
    snapshot: Path, *, environment_version: str, source_revision: str
) -> int:
    """Bind the stamped identity to the checkout the snapshot measured.

    The generator records the robocasa and robosuite checkouts it actually
    imported in the ``.meta.json`` sidecar beside the rows. Without this
    cross-check the preparer would stamp any caller-claimed identity onto
    rows generated by an arbitrary runtime, and that claim is what the later
    ``benchmark_revision`` comparison trusts (PR #434 review).
    """

    sidecar = snapshot.with_suffix(".meta.json")
    if not sidecar.exists():
        raise FileNotFoundError(
            f"RoboCasa snapshot sidecar is missing beside {snapshot}; the rows and "
            "their sidecar are regenerated together by generate_robocasa_snapshot"
        )
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"RoboCasa snapshot sidecar is not valid JSON: {sidecar}: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"RoboCasa snapshot sidecar must contain a JSON object: {sidecar}")
    _validate_snapshot_protocol_version(meta, sidecar)
    pins = meta.get("upstream_pins")
    if not isinstance(pins, Mapping) or {"robocasa", "robosuite"} - pins.keys():
        raise ValueError(
            f"RoboCasa snapshot sidecar {sidecar} must record upstream_pins for "
            "robocasa and robosuite"
        )
    measured = {
        name: _measured_commit(pins[name], name, sidecar) for name in ("robocasa", "robosuite")
    }

    if _COMMIT_SHA.fullmatch(source_revision) is None:
        raise ValueError(
            "RoboCasa source_revision must be the full 40-character commit SHA of "
            f"the pinned robocasa checkout, got {source_revision!r}"
        )
    if source_revision != measured["robocasa"]:
        raise ValueError(
            f"RoboCasa source_revision {source_revision!r} disagrees with the "
            f"snapshot sidecar's measured robocasa commit {measured['robocasa']!r} "
            f"({sidecar}); the rows were not generated on the requested checkout"
        )
    components = environment_version.split("+")
    labels = ("robocasa-", "robosuite-")
    claimed: dict[str, str] = {}
    if len(components) != len(labels) or any(
        not component.startswith(label) or _COMMIT_SHA.fullmatch(component[len(label) :]) is None
        for component, label in zip(components, labels, strict=True)
    ):
        raise ValueError(
            "RoboCasa environment_version must name both checkouts as "
            f"'robocasa-<40-character sha>+robosuite-<40-character sha>', got "
            f"{environment_version!r}"
        )
    for component, label in zip(components, labels, strict=True):
        claimed[label.removesuffix("-")] = component[len(label) :]
    for package, sha in claimed.items():
        if sha != measured[package]:
            raise ValueError(
                f"RoboCasa environment_version claims {package} commit {sha!r}, "
                f"the snapshot sidecar measured {measured[package]!r} ({sidecar}); "
                "the rows were not generated on the requested checkout"
            )
    protocol = meta.get("protocol")
    if not isinstance(protocol, Mapping):
        raise ValueError("RoboCasa snapshot sidecar must record its generator protocol")
    return _integer_field(protocol, "generator_seed", "snapshot protocol", minimum=0)


def _snapshot_rows(path: Path, suite: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"RoboCasa snapshot not found: {path}. Regenerate it with "
            "`python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot` "
            "inside the robocasa robotics runtime (see "
            "alphaapollo/data_preprocess/robotics/UPSTREAM.md), or pass --data-source."
        )
    text = path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"RoboCasa snapshot is empty: {path}")
    selected = rows if suite == "all" else [row for row in rows if row.get("suite") == suite]
    if not selected:
        raise ValueError(
            f"RoboCasa snapshot {path} carries no rows for suite {suite!r}; available suites: "
            f"{sorted(set(str(row.get('suite')) for row in rows))}"
        )
    return selected


def prepare(
    *,
    environment_version: str,
    suite: str,
    source_revision: str,
    dataset_license: str = "unverified",
    original_content_owner: str = "unverified",
    original_content_license: str = "unverified",
    dataset_name: str | None = None,
    data_source: str | None = None,
    output_root: Path | None = None,
    dataset_version: str = "v1",
    splits: Sequence[str] = ("train",),
    output_format: OutputFormat | str = OutputFormat.PARQUET,
    if_exists: ExistingPolicy | str = ExistingPolicy.REUSE,
) -> PreparedDataset:
    """Prepare RoboCasa task-suite rows for one ``target50`` suite.

    ``environment_version`` is required and names the robocasa+robosuite
    checkout that generated the rows, as
    ``robocasa-<40-character sha>+robosuite-<40-character sha>`` (both SHAs
    full-length, cross-checked against the snapshot sidecar); the backend
    refuses a scene whose sampled instruction differs from the prepared one,
    so a wrong version here fails closed at integration time.

    ``source_revision`` names the pinned robocasa commit (full 40-character
    SHA) the snapshot was generated on; the evaluation planner matches it
    against the Profile's ``benchmark_revision``, and it participates in the
    build id so a REUSE cannot return a dataset recorded under another
    revision. Both identities are cross-checked against the ``.meta.json``
    sidecar's measured robocasa/robosuite commits: a snapshot generated on
    another checkout is refused here, not discovered at evaluation time.

    ``suite`` selects one suite of the official ``target50`` task set:
    ``atomic_seen`` (18 tasks), ``composite_seen`` (16), or
    ``composite_unseen`` (16). ``data_source`` overrides the vendored
    snapshot with a local jsonl path (regenerated via
    ``generate_robocasa_snapshot``); a local file has no Hub commit, so its
    content fingerprint is the provenance.

    ``environment_version`` participates in the ``build_id`` via
    ``build_options``, so reuse under a different version is refused by the
    shared pipeline's own spec check, and a ``refresh`` rebuild gets its own
    id instead of overwriting the first dataset's identity.
    """
    environment_version = environment_version.strip()
    if not environment_version:
        raise ValueError("environment_version must be a non-empty string")
    suite = suite.strip()
    if suite not in SUITES | {"all"}:
        raise ValueError(f"RoboCasa suite must be one of {sorted(SUITES | {'all'})}, got {suite!r}")
    source_revision = source_revision.strip()
    if not source_revision:
        raise ValueError("RoboCasa source_revision must be a non-empty string")
    if len(set(splits)) > 1:
        # The committed snapshot serves one split per build, like prepare_libero;
        # refusing here beats a late build-id mismatch inside prepare_dataset.
        raise ValueError("RoboCasa prepares exactly one split per build, got {splits!r}")

    source_path = _snapshot_path(data_source)
    # Fail fast on a missing/empty snapshot or wrong suite before the build
    # machinery runs. The suite's rows then enter the shared pipeline as
    # generated records (``source_rows``): the one committed snapshot serves
    # every suite, and each build's identity is fingerprinted from its own
    # rows instead of the whole multi-suite file.
    suite_rows = _snapshot_rows(source_path, suite)
    generator_seed = _validate_snapshot_provenance(
        source_path, environment_version=environment_version, source_revision=source_revision
    )
    # The generator traverses sorted task names. Assign category indexes before
    # filtering coverage so scenario selection never renumbers statistical Tasks.
    task_indexes = {
        (suite_name, name): index
        for suite_name in SUITES
        for index, name in enumerate(
            sorted(
                {
                    str(row.get("task_name", "")).strip()
                    for row in suite_rows
                    if row.get("suite") == suite_name
                }
            )
        )
    }
    request = BuildRequest(
        dataset_name=dataset_name or f"robocasa365_{suite}",
        dataset_version=dataset_version,
        data_source=f"robocasa://snapshot/{source_path.name}/{suite}",
        revision=None,
        splits=tuple(splits),
        output_root=output_root or default_root(),
        output_format=OutputFormat(output_format),
        if_exists=ExistingPolicy(if_exists),
    )

    def normalize(raw: Mapping[str, Any], context: NormalizeContext) -> PreparedExample:
        for field in ("id", "instruction", "task_name"):
            if field not in raw:
                raise ValueError(f"RoboCasa row is missing {field}")
        record_id = str(raw["id"]).strip()
        statement = str(raw["instruction"]).strip()
        if not record_id or not statement:
            raise ValueError("RoboCasa row needs a non-empty id and instruction")
        if not isinstance(raw["task_name"], str):
            raise ValueError(f"RoboCasa row {record_id!r} has a non-string task_name")
        task_name = raw["task_name"].strip()
        if not task_name:
            raise ValueError(f"RoboCasa row {record_id!r} has an empty task_name")
        row_suite = str(raw.get("suite", "")).strip()
        if row_suite not in SUITES or (suite != "all" and row_suite != suite):
            raise ValueError(
                f"RoboCasa row {record_id!r} belongs to suite {raw.get('suite')!r}, "
                f"not the requested {suite!r}"
            )
        obj_instance_split = raw.get("obj_instance_split")
        if obj_instance_split not in _OBJECT_INSTANCE_SPLITS:
            raise ValueError(
                f"RoboCasa row {record_id!r} needs obj_instance_split "
                f"{'pretrain'!r} or {'target'!r}, got {obj_instance_split!r}"
            )
        prefix = f"{task_name}-"
        suffix = record_id.removeprefix(prefix)
        if not record_id.startswith(prefix) or not suffix.isascii() or not suffix.isdigit():
            raise ValueError(f"RoboCasa row id must be '{task_name}-<scenario index>'")
        scenario_index = int(suffix)
        if record_id != f"{task_name}-{scenario_index:03d}":
            raise ValueError(f"RoboCasa row id is not canonical: {record_id!r}")
        env_payload: dict[str, Any] = {
            "benchmark": "robocasa",
            "environment_version": environment_version,
            "source_revision": source_revision,
            "suite": row_suite,
            "task_name": task_name,
            "task_order_index": 0,
            "task_index": task_indexes[row_suite, task_name],
            "scenario_index": scenario_index,
            "scenario_generator_seed": generator_seed,
            "obj_instance_split": str(obj_instance_split),
        }
        for field in ("layout_id", "style_id"):
            # RoboCasa resolves layout/style ids through its registry; id 0
            # fails there with a cryptic KeyError, so refuse it here.
            env_payload[field] = _integer_field(raw, field, record_id, minimum=1)
        # The scenario seed keeps its evaluator-owned name so the shared
        # binding rule (task_payload.simulator_seed) consumes it; the
        # official step budget reaches RobotEnvironment as max_episode_steps.
        env_payload["simulator_seed"] = _integer_field(raw, "simulator_seed", record_id, minimum=0)
        env_payload["max_episode_steps"] = _integer_field(raw, "horizon", record_id, minimum=1)
        # Mapped fields never duplicate into extra — env_payload is the single
        # owner of the scenario; extra only records how the source row looked.
        extra = {
            "source_suite_key": "suite",
            "source_fields": sorted(raw),
        }
        return PreparedExample(
            task_uid=task_uid(context.source_id, record_id),
            source_id=context.source_id,
            source_record_id=record_id,
            source_order=context.source_order,
            split=context.split,
            group_id=row_suite,
            statement=statement,
            domain="robotics",
            answer="environment",
            answer_type="none",
            env_payload=env_payload,
            extra=extra,
            grader_id="environment_success",
            source_uri=source_path.as_uri(),
            source_revision="local",
            dataset_license=dataset_license,
            original_content_owner=original_content_owner,
            original_content_license=original_content_license,
            raw_digest=raw_digest(raw),
            builder_version=context.builder_version,
        )

    return prepare_dataset(
        request,
        normalize,
        builder_name=BUILDER_NAME,
        builder_version=BUILDER_VERSION,
        source_rows={splits[0] if splits else "train": suite_rows},
        # The version is normalizer input, so it rides in build_options: the
        # build id separates two checkouts and core's own reuse check refuses
        # a mismatch (the #256 follow-up).
        build_options={
            "environment_version": environment_version,
            "suite": suite,
            # source_revision changes every row; without it in the build id a
            # REUSE would silently return a dataset recorded under another
            # revision (the sibling contract, prepare_libero).
            "source_revision": source_revision,
            "scenario_generator_seed": generator_seed,
            "snapshot_protocol_version": SNAPSHOT_PROTOCOL_VERSION,
        },
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-source",
        help=f"Local jsonl snapshot path. Omitted, the vendored {SNAPSHOT_PATH.name} is used.",
    )
    parser.add_argument(
        "--environment-version",
        required=True,
        help="The robocasa+robosuite checkout that generated the rows, as "
        "robocasa-<40-character sha>+robosuite-<40-character sha>; recorded in every "
        "private row and cross-checked against the snapshot sidecar's measured pins.",
    )
    parser.add_argument(
        "--suite",
        required=True,
        choices=sorted(SUITES | {"all"}),
        help="One suite, or all suites for the canonical target50 evaluation.",
    )
    parser.add_argument(
        "--source-revision",
        required=True,
        help="Full 40-character commit SHA of the pinned robocasa checkout; must "
        "match the Profile's benchmark_revision and the snapshot sidecar's "
        "measured pin.",
    )
    parser.add_argument(
        "--dataset-license",
        default="unverified",
        help="License of the generated manifest; unverified unless evidence is recorded.",
    )
    parser.add_argument(
        "--original-content-owner",
        default="unverified",
        help="Owner of the upstream content the manifest derives from.",
    )
    parser.add_argument(
        "--original-content-license",
        default="unverified",
        help="License of the upstream content the manifest derives from.",
    )
    parser.add_argument("--output-root", type=Path, default=default_root())
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-version", default="v1")
    parser.add_argument("--splits", default="train")
    parser.add_argument(
        "--format", choices=[item.value for item in OutputFormat], default="parquet"
    )
    parser.add_argument(
        "--if-exists", choices=[item.value for item in ExistingPolicy], default="reuse"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    prepared = prepare(
        environment_version=args.environment_version,
        suite=args.suite,
        source_revision=args.source_revision,
        dataset_license=args.dataset_license,
        original_content_owner=args.original_content_owner,
        original_content_license=args.original_content_license,
        dataset_name=args.dataset_name,
        data_source=args.data_source,
        output_root=args.output_root,
        dataset_version=args.dataset_version,
        splits=tuple(split.strip() for split in args.splits.split(",") if split.strip()),
        output_format=args.format,
        if_exists=args.if_exists,
    )
    print(prepared.root)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the module CLI
    raise SystemExit(main())

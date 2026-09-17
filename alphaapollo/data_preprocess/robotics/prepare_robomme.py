# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.
"""Prepare all fixed RoboMME public-test identities from verified official metadata.

The official records specify seeds and difficulty, not the sampled instruction.
The placeholder below is a declaration of late binding, never a policy prompt:
the backend records the actual public task_goal at reset and the controller
uses that instruction for both Direct and Agent. No simulator is imported here.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.backends.robomme import REVISION, SUITES
from alphaapollo.common.execution.robotics.sources import source as _source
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

INSTRUCTION = "Use the official public instruction and conditioning history supplied at reset."


def load(source: Path) -> list[dict[str, Any]]:
    """Verify the actual checkout and reject incomplete or ambiguous test records."""
    source = source.resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if revision != REVISION or dirty:
        raise ValueError(f"RoboMME preparation requires clean official source at {REVISION}")
    rows = []
    for suite, tasks in SUITES.items():
        for task_index, task in enumerate(tasks):
            path = source / "src/robomme/env_metadata/test" / f"record_dataset_{task}_metadata.json"
            raw = path.read_bytes()
            # Git's exact tracked blob also excludes sparse, replaced or missing
            # files; version labels alone do not validate the metadata read here.
            expected = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(source),
                    "show",
                    f"{REVISION}:{path.relative_to(source).as_posix()}",
                ]
            )
            if raw != expected:
                raise ValueError(f"official metadata content mismatch: {task}")
            payload = json.loads(raw)
            records = payload.get("records")
            if (
                payload.get("env_id") != task
                or payload.get("record_count") != 50
                or not isinstance(records, list)
                or len(records) != 50
            ):
                raise ValueError(f"{task}: expected exactly 50 official test records")
            seen = set()
            for record in records:
                index, seed, difficulty = (
                    record.get("episode"),
                    record.get("seed"),
                    record.get("difficulty"),
                )
                if (
                    record.get("task") != task
                    or type(index) is not int
                    or not 0 <= index < 50
                    or index in seen
                ):
                    raise ValueError(f"{task}: duplicate or invalid test episode")
                if (
                    type(seed) is not int
                    or seed < 0
                    or difficulty not in {"easy", "medium", "hard"}
                ):
                    raise ValueError(f"{task}/{index}: missing or invalid seed/difficulty")
                seen.add(index)
                rows.append(
                    dict(
                        suite=suite,
                        task_index=task_index,
                        task_name=task,
                        episode_idx=index,
                        episode_seed=seed,
                        difficulty=difficulty,
                    )
                )
    return sorted(
        rows,
        key=lambda row: (tuple(SUITES).index(row["suite"]), row["task_index"], row["episode_idx"]),
    )


def prepare(
    *,
    source: Path,
    output_root: Path | None = None,
    output_format: OutputFormat | str = OutputFormat.PARQUET,
    if_exists: ExistingPolicy | str = ExistingPolicy.REUSE,
) -> PreparedDataset:
    rows = load(source)
    request = BuildRequest(
        dataset_name="robomme_public_test",
        dataset_version="v1",
        data_source=f"robomme://official-test/{REVISION}",
        revision=None,
        splits=("test",),
        output_root=output_root or default_root(),
        output_format=OutputFormat(output_format),
        if_exists=ExistingPolicy(if_exists),
    )

    def normalize(raw: Mapping[str, Any], context: NormalizeContext) -> PreparedExample:
        identifier = f"{raw['task_name']}:test:{raw['episode_idx']:02d}"
        payload = dict(
            raw,
            benchmark="robomme",
            environment_version=f"robomme-{REVISION}",
            source_revision=REVISION,
            split="test",
            initial_state_index=raw["episode_idx"],
            task_order_index=0,
        )
        return PreparedExample(
            task_uid=task_uid(context.source_id, identifier),
            source_id=context.source_id,
            source_record_id=identifier,
            source_order=context.source_order,
            split=context.split,
            group_id=raw["suite"],
            statement=INSTRUCTION,
            domain="robotics",
            answer="environment",
            answer_type="none",
            env_payload=payload,
            extra={"instruction_source": "official task_goal[0] at reset"},
            grader_id="environment_success",
            source_uri=f"https://github.com/RoboMME/robomme_benchmark/tree/{REVISION}/src/robomme/env_metadata/test",
            source_revision=REVISION,
            dataset_license="unverified",
            original_content_owner="RoboMME",
            original_content_license="unverified",
            raw_digest=raw_digest(raw),
            builder_version=context.builder_version,
        )

    return prepare_dataset(
        request,
        normalize,
        builder_name="robomme",
        builder_version="1",
        source_rows={"test": rows},
        build_options={
            "source_revision": REVISION,
            "protocol": "robomme-official-mme-vla-test-v1",
            "instruction_source": "reset.task_goal[0]",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=_source("robomme_benchmark"),
    )
    parser.add_argument("--split", choices=("test",), default="test")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--format", choices=("parquet", "jsonl"), default="parquet")
    args = parser.parse_args()
    result = prepare(source=args.source, output_root=args.output_root, output_format=args.format)
    print(result)


if __name__ == "__main__":
    main()

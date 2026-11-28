"""Explicit, content-bound offline SFT projection of Apollo text trajectories.

Authorization is a caller-owned declaration, not inferred from possession of a
trajectory. Native token capture must match the selected records and bound model; missing
log probabilities do not become on-policy learning evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from alphacore.storage import read_bytes, sync_directory


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def _read(path):
    path = Path(path).absolute()
    return read_bytes(path.parent, path.name, limit=16 * 1024 * 1024)


_AUTHORIZATION_FIELDS = frozenset(
    {
        "schema",
        "authority",
        "source_sha256",
        "capture_sha256",
        "permitted_use",
        "task_ids",
        "policy",
        "labels",
        "label_provenance",
        "purpose",
    }
)


def _validate_permit_header(permit):
    if (
        set(permit) != _AUTHORIZATION_FIELDS
        or permit["schema"] != "alphaapollo.sft-export-authorization.v1"
    ):
        raise ValueError("unsupported explicit export authorization")
    if permit["permitted_use"] != ["offline-sft"]:
        raise ValueError("authorization must explicitly permit only offline-sft")
    for name in ("authority", "label_provenance", "purpose"):
        if not isinstance(permit[name], str) or not permit[name].strip():
            raise ValueError(f"authorization requires {name}")


def _validate_export_authorization(permit, *, content, capture_bytes, checkpoint):
    if canonical(permit["policy"]) != canonical(asdict(checkpoint.policy)):
        raise ValueError("authorization policy differs from the actual checkpoint")
    if permit["source_sha256"] != sha256(content):
        raise ValueError("authorized trajectory bytes changed")
    if permit["capture_sha256"] != sha256(capture_bytes):
        raise ValueError("authorized native capture bytes changed")
    selected = permit["task_ids"]
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(i, str) or not i for i in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("authorization requires unique nonempty task IDs")
    if set(permit["labels"]) != set(selected) or any(
        not isinstance(label, str) or not label for label in permit["labels"].values()
    ):
        raise ValueError("every authorized task requires its explicit training label")
    return selected


def _load_authorized_inputs(content, capture_bytes, *, selected, checkpoint):
    captured = json.loads(capture_bytes)
    if set(captured) != {"policy", "seed", "temperature", "calls"} or canonical(
        captured["policy"]
    ) != canonical(asdict(checkpoint.policy)):
        raise ValueError("native capture policy differs from checkpoint")
    records = [json.loads(line) for line in content.splitlines() if line.strip()]
    ids = [row["task_id"] for row in records]
    if len(ids) != len(set(ids)) or not set(selected).issubset(ids):
        raise ValueError("missing or duplicate source trajectory")
    return captured, {row["task_id"]: row for row in records}


def _project_authorized_row(
    task_id,
    row,
    *,
    captured,
    used_calls,
    checkpoint,
    tokenizer,
    label,
):
    from alphadiana.benchmarks.base import BenchmarkTask
    from alphadiana.harness.base import AgentResponse
    from alphadiana.scorer.exact_match import ExactMatchScorer

    if row.get("agent_trajectory_schema_version") != 1 or row.get("output_truncated") is not False:
        raise ValueError("unsupported or truncated trajectory")
    if row.get("termination_reason") != "final" or len(row.get("turns", [])) != 1:
        raise ValueError("export requires one complete final text turn")
    turn = row["turns"][0]
    request, response = turn["generation_request"], turn["generation_response"]
    if request.get("model") != checkpoint.policy.weights_digest:
        raise ValueError("source model differs from the authorized checkpoint")
    messages = request["messages"]
    if (
        not messages
        or any(
            set(m) != {"role", "content"}
            or m["role"] not in {"system", "user"}
            or not isinstance(m["content"], str)
            for m in messages
        )
        or request.get("tools")
        or response.get("tool_calls")
    ):
        raise ValueError("only plain text input without tools may be exported")
    answer = response.get("content")
    if response.get("finish_reason") != "stop" or not isinstance(answer, str) or not answer.strip():
        raise ValueError("source has no complete answer")
    if row.get("final_text") != answer:
        raise ValueError("source final answer disagrees with the generation response")
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if hasattr(prompt_ids, "keys"):
        prompt_ids = prompt_ids["input_ids"]
    matches = [
        (i, call)
        for i, call in enumerate(captured["calls"])
        if canonical(call["request"]["messages"]) == canonical(messages)
        and call["request"]["model"] == checkpoint.policy.weights_digest
    ]
    if len(matches) != 1 or matches[0][0] in used_calls:
        raise ValueError("native capture is missing, ambiguous, or reused")
    index, native = matches[0]
    used_calls.add(index)
    capture_row = {
        key: native_value
        for key, native_value in native.items()
        if key in {"prompt_ids", "response_ids", "answer"}
    }
    answer_ids = native["response_ids"]
    if (
        list(prompt_ids) != native["prompt_ids"]
        or native["answer"] != answer
        or tokenizer.decode(answer_ids, skip_special_tokens=True) != answer
    ):
        raise ValueError("native token capture disagrees with Apollo or tokenizer")
    if request["sampling"]["temperature"] != captured["temperature"]:
        raise ValueError("native sampling temperature differs from Apollo request")
    correct = (
        ExactMatchScorer()
        .score(
            BenchmarkTask(task_id, "authorized training projection", label),
            AgentResponse(answer=answer),
        )
        .correct
    )
    return (task_id, tuple(prompt_ids), tuple(answer_ids), correct), capture_row


def _write_sft_export_bundle(*, output, permit_bytes, capture_projection, payload, manifest):
    output = Path(output)
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    created = []
    try:
        for name, data in (
            ("authorization.json", permit_bytes),
            ("capture.json", capture_projection),
            ("batch.json", payload),
            ("manifest.json", canonical(manifest)),
        ):
            path = output / name
            with path.open("xb") as stream:
                created.append(path)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            path.chmod(0o400)
        sync_directory(output)
        sync_directory(output.parent)
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        output.rmdir()
        raise


def export_authorized_sft(*, trajectories, capture, authorization, checkpoint, output):
    """Export a complete explicitly selected population, with no campaign creation.

    ``authorization`` binds the exact original JSONL, selected task IDs, checkpoint,
    independently supplied labels, and permitted use. Only user/system messages
    and one completed plain assistant response are supported. Other fields,
    including runtime metadata and observations, never enter the training rows.
    """
    from alphahebe.optimization.lifecycle.contracts.sampling import (
        SamplingPlan,
        TokenTurn,
        TrainingBatch,
        TrainingSample,
    )
    from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection

    content, permit_bytes = _read(trajectories), _read(authorization)
    capture_bytes = _read(capture)
    permit = json.loads(permit_bytes)
    _validate_permit_header(permit)
    # Reject invalid content bindings before accessing checkpoint resources.
    selected = _validate_export_authorization(
        permit,
        content=content,
        capture_bytes=capture_bytes,
        checkpoint=checkpoint,
    )
    captured, by_id = _load_authorized_inputs(
        content,
        capture_bytes,
        selected=selected,
        checkpoint=checkpoint,
    )
    baseline = checkpoint.verify()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        baseline, local_files_only=True, trust_remote_code=False
    )
    projected = []
    used_calls = set()
    selected_capture = []
    for task_id in selected:
        projected_row, capture_row = _project_authorized_row(
            task_id,
            by_id[task_id],
            captured=captured,
            used_calls=used_calls,
            checkpoint=checkpoint,
            tokenizer=tokenizer,
            label=permit["labels"][task_id],
        )
        projected.append(projected_row)
        selected_capture.append(capture_row)

    plan = SamplingPlan(
        "authorized-offline-sft",
        checkpoint.policy,
        tuple(selected),
        1,
        max(len(row[2]) for row in projected),
        captured["temperature"],
        captured["seed"],
    )
    samples = tuple(
        TrainingSample(
            plan.round_id,
            task,
            0,
            checkpoint.policy,
            (TokenTurn(prompt, answer, (1,) * len(answer)),),
            float(correct),
            correct,
        )
        for task, prompt, answer, correct in projected
    )
    scoring = {
        "rule": "alphadiana.exact_match",
        "labels": permit["labels"],
        "provenance": permit["label_provenance"],
    }
    batch = SFTDataset(
        TrainingBatch(plan, samples), SFTSelection("all_valid"), sha256(canonical(scoring))
    )
    payload = canonical(batch.to_dict())
    capture_projection = canonical(
        {
            "policy": captured["policy"],
            "seed": captured["seed"],
            "temperature": captured["temperature"],
            "calls": selected_capture,
        }
    )
    manifest = {
        "schema": "alphaapollo.sft-export.v1",
        "authorization_sha256": sha256(permit_bytes),
        "source_sha256": sha256(content),
        "source_capture_sha256": sha256(capture_bytes),
        "capture_sha256": sha256(capture_projection),
        "batch_sha256": sha256(payload),
        "permitted_use": permit["permitted_use"],
        "task_ids": selected,
        "tokenization": "verified native capture; no behavior log probabilities",
        "policy": permit["policy"],
        "scoring": scoring,
    }
    _write_sft_export_bundle(
        output=output,
        permit_bytes=permit_bytes,
        capture_projection=capture_projection,
        payload=payload,
        manifest=manifest,
    )
    return manifest


def read_authorized_sft(directory, *, manifest_sha256):
    """Verify the immutable export immediately before its permitted consumer."""
    from alphahebe.optimization.methods.model.sft.selection import SFTDataset

    directory = Path(directory)
    manifest_bytes = _read(directory / "manifest.json")
    if sha256(manifest_bytes) != manifest_sha256:
        raise ValueError("export manifest changed")
    manifest = json.loads(manifest_bytes)
    if manifest["schema"] != "alphaapollo.sft-export.v1" or manifest["permitted_use"] != [
        "offline-sft"
    ]:
        raise ValueError("export does not authorize offline SFT")
    permit_bytes = _read(directory / "authorization.json")
    batch_bytes = _read(directory / "batch.json")
    if sha256(_read(directory / "capture.json")) != manifest["capture_sha256"]:
        raise ValueError("native capture changed")
    if (
        sha256(permit_bytes) != manifest["authorization_sha256"]
        or sha256(batch_bytes) != manifest["batch_sha256"]
    ):
        raise ValueError("export authorization or batch changed")
    dataset = SFTDataset.from_dict(json.loads(batch_bytes))
    permit = json.loads(permit_bytes)
    expected_scoring = {
        "rule": "alphadiana.exact_match",
        "labels": permit["labels"],
        "provenance": permit["label_provenance"],
    }
    if (
        canonical(expected_scoring) != canonical(manifest["scoring"])
        or dataset.scoring_digest != sha256(canonical(expected_scoring))
        or dataset.selection.policy != "all_valid"
    ):
        raise ValueError("training scoring projection differs from authorization")
    projection = json.loads(_read(directory / "capture.json"))
    if set(manifest) != {
        "schema",
        "authorization_sha256",
        "source_sha256",
        "source_capture_sha256",
        "capture_sha256",
        "batch_sha256",
        "permitted_use",
        "task_ids",
        "tokenization",
        "policy",
        "scoring",
    }:
        raise ValueError("unsupported export manifest fields")
    if (
        permit["schema"] != "alphaapollo.sft-export-authorization.v1"
        or permit["permitted_use"] != manifest["permitted_use"]
        or permit["source_sha256"] != manifest["source_sha256"]
        or permit["capture_sha256"] != manifest["source_capture_sha256"]
        or permit["task_ids"] != manifest["task_ids"]
        or canonical(permit["policy"]) != canonical(manifest["policy"])
        or list(dataset.source.plan.task_ids) != manifest["task_ids"]
        or canonical(asdict(dataset.source.plan.policy)) != canonical(manifest["policy"])
    ):
        raise ValueError("export projection disagrees with its authorization")
    if (
        set(projection) != {"policy", "seed", "temperature", "calls"}
        or canonical(projection["policy"]) != canonical(manifest["policy"])
        or projection["seed"] != dataset.source.plan.seed
        or projection["temperature"] != dataset.source.plan.temperature
        or len(projection["calls"]) != len(dataset.source.samples)
    ):
        raise ValueError("native projection disagrees with dataset")
    for call, sample in zip(projection["calls"], dataset.source.samples, strict=True):
        if (
            set(call) != {"prompt_ids", "response_ids", "answer"}
            or len(sample.turns) != 1
            or call["prompt_ids"] != list(sample.turns[0].prompt_token_ids)
            or call["response_ids"] != list(sample.turns[0].response_token_ids)
        ):
            raise ValueError("native projection tokens disagree with dataset")
    return manifest

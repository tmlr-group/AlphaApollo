"""Prepare public FlashInfer inputs and a native, bounded feedback Workflow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from alphaapollo.domains.software.flashinfer import load_tasks
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config


def prepare(config_path, output):
    source = Path(config_path).resolve()
    raw = compose_config_mapping(source)
    if set(raw["verifiers"]) != {"benchmark"}:
        raise ValueError("FlashInfer recipe requires one benchmark verifier")
    verifier = raw["verifiers"]["benchmark"]
    if verifier["type"] != "custom" or verifier["options"]["name"] != "software.flashinfer_bench":
        raise ValueError("recipe must use the official FlashInfer verifier")
    options = verifier["options"]["config"]
    budget = options["revision_budget"]
    if type(budget) is not int or budget < 0:
        raise ValueError("revision_budget must be a nonnegative integer")
    runtime = raw["runtimes"]["solver"]
    if runtime["type"] != "external" or runtime["options"].get("candidate_file") != "main.py":
        raise ValueError("FlashInfer requires external frozen main.py submission")
    if raw["environment"]["type"] != "none":
        raise ValueError("FlashInfer candidate files require environment.type none")
    # Keep the example's transition budget and verifier budget one authority.
    edges = raw["workflow"]["transitions"]
    revision_edges = [edge for edge in edges if edge["target"] == "revise"]
    if len(revision_edges) != 1 or revision_edges[0].get("max_iterations") != budget:
        raise ValueError("workflow revision edge must match revision_budget")
    if budget == 0:
        raw["workflow"]["steps"] = [s for s in raw["workflow"]["steps"] if s["id"] != "revise"]
        raw["workflow"]["transitions"] = [
            e for e in edges if "revise" not in (e["source"], e["target"])
        ]
    config = parse_run_config(raw, base_dir=source.parent)
    if config.execution.samples != 1 or config.execution.resume:
        raise ValueError("FlashInfer iteration requires samples=1 and resume=false")
    for name in ("dataset_root", "manifest_path"):
        path = Path(options["data"][name]).expanduser()
        options["data"][name] = str((source.parent / path).resolve())
    tasks = load_tasks(options["data"])
    if not tasks:
        raise ValueError("FlashInfer preparation requires at least one task")
    # The existing repeated-run entry point gives each task its own Workflow.
    # An explicit limit selects that path even with one sample and no post-scorer.
    raw["execution"]["limit"] = len(tasks)
    output = Path(output).resolve()
    # Refuse reuse: failures and partially prepared directories remain inspectable.
    output.mkdir(parents=True, exist_ok=False)
    content = "".join(
        json.dumps({"id": t.task_id, "problem": t.problem}, ensure_ascii=False) + "\n"
        for t in tasks
    )
    data = output / "tasks.jsonl"
    data.write_text(content, encoding="utf-8")
    options.update(
        prepared_inputs=str(data),
        prepared_sha256=hashlib.sha256(content.encode()).hexdigest(),
        evidence_directory=str(output / "verifier"),
    )
    raw["dataset"] = {"path": str(data), "format": "jsonl", "id_key": "id", "input_key": "problem"}
    raw["output"] = {"directory": str(output / "runs"), "format": "jsonl"}
    runtime["options"]["workspace_root"] = str(output / "workspaces")
    # Pi audit events are retained independently of the workspace candidate.
    if runtime["options"]["agent"] == "pi":
        audit = output / "pi-audit"
        audit.mkdir(mode=0o700)
        runtime["options"].setdefault("session", {})["audit_directory"] = str(audit)
    parse_run_config(raw, base_dir=output)
    destination = output / "run.yaml"
    destination.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return destination

"""Select an ordinary Workflow through a finite Jev menu, validate it, and optionally run it."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import yaml

from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.config import ConfigError, RunConfig, parse_run_config
from alphaapollo.workflows.data import load_prepared_inputs
from alphaapollo.workflows.local import validate_local_workflow
from alphaapollo.workflows.run import run_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config
from alphaapollo.workflows.setup.verifier import resolve_benchmark_paths

_DRIVER = Path(__file__).with_name("decision_assets") / "driver.cjs"


def _advance(manifest, task, log, *, response=None):
    payload = dict(manifest=manifest, task=task, log=log)
    if response is not None:
        payload["response"] = response
    result = subprocess.run(
        ["node", str(_DRIVER)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise ConfigError(result.stderr.strip())
    return json.loads(result.stdout)


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _anchor_manifest_paths(raw_config: dict, base_dir: Path) -> None:
    """Preserve recipe-relative paths when writing the selected YAML beside its evidence."""
    for key in ("path", "task_payload_path"):
        value = raw_config["dataset"].get(key)
        if value:
            raw_config["dataset"][key] = str((base_dir / value).resolve())
    if (raw_config.get("scoring") or {}).get("dataset_root"):
        value = raw_config["scoring"]["dataset_root"]
        raw_config["scoring"]["dataset_root"] = str((base_dir / value).resolve())
    memory = raw_config.get("memory")
    if memory and memory.get("adapter") == "math":
        options = memory["options"]
        options["initial_program_path"] = str(
            (base_dir / options["initial_program_path"]).resolve()
        )
    for verifier in raw_config["verifiers"].values():
        if verifier["type"] == "custom":
            options = verifier["options"]
            resolve_benchmark_paths(options["name"], options.get("config", {}), base_dir)


def _policy_input(config: RunConfig, task: dict) -> WorkflowInput:
    if "id" not in task:
        identity = hashlib.sha256(task["problem"].encode()).hexdigest()[:24]
        return WorkflowInput(identity, task["problem"])
    if config.dataset.task_payload_path is not None:
        raise ConfigError(
            "Prepared task binding requires a public dataset without task_payload_path"
        )
    for row in load_prepared_inputs(config):
        if row.input_id == task["id"]:
            if row.problem != task["problem"]:
                raise ConfigError("Supplied problem differs from the prepared task with this id")
            return row
    raise ConfigError(f"Task id {task['id']!r} is absent from the prepared dataset")


def decide(
    manifest_path: str | Path,
    task: dict,
    directory: str | Path,
    *,
    endpoint: str,
    api_key: str | None = None,
    timeout: float = 120,
    execute: bool = False,
    protocol: str = "systemone",
):
    """Choose a graph through an explicit transport. A new directory owns one task.

    Every request and raw response is preserved before it is interpreted.
    Incomplete calls and rejected responses stop the run without automatic retry.
    The manifest owns the finite menu, model and deployed policy resources.
    """
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
    ):
        raise ValueError("endpoint must be an HTTP(S) URL without embedded credentials")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if protocol not in {"systemone", "openai"}:
        raise ValueError("protocol must be systemone or openai")
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    pending = _advance(manifest, task, None)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    _save(directory / "manifest.json", manifest)
    _save(directory / "task.json", task)
    log = None
    calls = []
    stage = "decision"
    try:
        while "request" in pending:
            index = len(calls)
            request = pending["request"]
            _save(directory / f"request-{index:03d}.json", request)
            wire_request = request
            if protocol == "openai":
                from alphaapollo.workflows.decision_transport import openai_request

                wire_request = openai_request(request)
                _save(directory / f"wire-request-{index:03d}.json", wire_request)
            _save(
                directory / "status.json", dict(stage=stage, state="request_pending", index=index)
            )
            http_request = Request(
                endpoint,
                data=json.dumps(wire_request).encode(),
                headers={"Content-Type": "application/json"},
            )
            if api_key:
                http_request.add_unredirected_header("Authorization", f"Bearer {api_key}")
            started = time.monotonic()
            with urlopen(http_request, timeout=timeout) as connection:
                raw = connection.read()
            elapsed = time.monotonic() - started
            (directory / f"response-{index:03d}.json").write_bytes(raw)
            response = json.loads(raw)
            calls.append(
                dict(
                    index=index,
                    seconds=elapsed,
                    usage=response.get("usage") if isinstance(response, dict) else None,
                )
            )
            _save(directory / "calls.json", calls)
            if protocol == "openai":
                from alphaapollo.workflows.decision_transport import openai_response

                response = openai_response(request, response)
                _save(directory / f"normalized-response-{index:03d}.json", response)
            log = _advance(manifest, task, log, response=response)["log"]
            _save(directory / "decisions.json", log)
            pending = _advance(manifest, task, log)
        stage = "validation"
        raw_config = pending["config"]
        _anchor_manifest_paths(raw_config, manifest_path.parent)
        raw_config["output"]["directory"] = str(directory / "policy")
        run_yaml = yaml.safe_dump(raw_config, sort_keys=False).encode("utf-8")
        (directory / "run.yaml").write_bytes(run_yaml)
        _save(directory / "trace.json", pending["trace"])
        config = parse_run_config(raw_config, base_dir=manifest_path.parent)
        if config.execution.samples != 1 or config.scoring is not None:
            raise ConfigError("A decision run accepts one supplied task and no private scoring")
        validate_composition_config(config)
        validate_local_workflow(config, input_count=1)
        policy_input = _policy_input(config, task) if execute else None
        receipt = {
            "calls": len(calls),
            "run_yaml_sha256": hashlib.sha256(run_yaml).hexdigest(),
            "protocol": protocol,
        }
        if "id" in task:
            receipt["task_id"] = task["id"]
        _save(directory / "status.json", dict(stage=stage, state="validated", **receipt))
        if policy_input is not None:
            stage = "policy"
            _save(directory / "status.json", dict(stage=stage, state="running", **receipt))
            results = run_workflow(config, inputs=[policy_input])
            if len(results) != 1 or results[0].status != "completed":
                raise RuntimeError("Policy did not complete the supplied task")
            _save(directory / "status.json", dict(stage=stage, state="completed", **receipt))
        return config
    except Exception as exc:
        _save(
            directory / "status.json", dict(stage=stage, state="failed", error=type(exc).__name__)
        )
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--task",
        type=Path,
        required=True,
        help="JSON containing problem and an optional dataset id",
    )
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--endpoint", required=True, help="Full URL for the selected protocol")
    parser.add_argument("--api-key-env", default="JEV_API_KEY")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--protocol", choices=("systemone", "openai"), default="systemone")
    args = parser.parse_args(argv)
    decide(
        args.manifest,
        json.loads(args.task.read_text()),
        args.output,
        endpoint=args.endpoint,
        api_key=os.environ.get(args.api_key_env),
        timeout=args.timeout,
        execute=args.execute,
        protocol=args.protocol,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

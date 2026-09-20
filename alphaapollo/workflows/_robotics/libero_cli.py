# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Adapt the source-checkout LIBERO launcher to the existing Workflow CLI.

The shell supplies its checkout explicitly and executes this file directly.
Keep imports standard-library-only: help and dry-run must work without loading
Workflow, model, simulator, or configuration dependencies. RunConfig parsing,
resource validation, and evaluation remain owned by the normal Workflow CLI.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType

_HELP = r"""Usage: run_libero.sh [options]

Run the Agentic (default) or Direct LIBERO OpenPI evaluation leaf.

Options:
  --driver agent|direct     Which shipped leaf to run (default: agent)
  --agent-runtime alphaapollo|codex|pi
                            Agent loop implementation (default: alphaapollo).
                            Valid only with --driver agent.
  --task TASK_ID            Restrict the run to one coverage task, formed as
                            <suite>:<task_index>:<task_name>. Repeatable. The
                            suites are derived from the ids, since a task
                            outside the leaf's coverage suites is rejected.
  --suite SUITE             Restrict the run to a suite. Repeatable. Overrides
                            the suites derived from --task.
  --tools ID[,ID...]        Tools granted to the native AlphaApollo Agent.
                            vla_act and finish are mandatory and added if
                            omitted. Granting segment or detect_objects also
                            requires --perception-endpoint.
  --perception-endpoint URL MCP endpoint of a perception service, e.g. the SAM3
                            server on http://127.0.0.1:8003/mcp. Requires
                            --perception-model.
  --perception-provider ID  Operator's public name for that service, recorded
                            in the method identity (default: sam3)
  --perception-model MODEL  Public model identity recorded in the method
                            identity. Required with --perception-endpoint.
  --dataset-format parquet|jsonl
                            Prepared build format (default: parquet). Use jsonl
                            only for an evaluator environment without pyarrow;
                            the prepared build must have been written that way.
  --record-dir PATH         Record every simulator step under PATH
  --openpi local|remote     Managed (this checkout launches OpenPI) or external
                            (connect to a server you already run). Default:
                            local
  --openpi-host HOST        External OpenPI host (default: 127.0.0.1)
  --openpi-port PORT        External OpenPI port (default: 8000)
  --dry-run                 Print the composed command without running it
  -h, --help                Show this help

Required environment (all deployments):
  ALPHAAPOLLO_LIBERO_DATASET        Prepared build directory containing manifest.json
  ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT Artifact store for this run
  ALPHAAPOLLO_ROBOTICS_RUN_DIR      Output directory; must not already exist
  ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY
                                    Public checkpoint label. For --openpi remote
                                    it must equal the --checkpoint-identity the
                                    running server was started with; the client
                                    compares the two exactly.

Required for --openpi local:
  ALPHAAPOLLO_OPENPI_CHECKPOINT     Checkpoint path or URI for the managed launch

Required for --driver agent --agent-runtime alphaapollo:
  ALPHAAPOLLO_AGENT_BASE_URL        OpenAI-compatible endpoint
  ALPHAAPOLLO_AGENT_MODEL           Model name
  ALPHAAPOLLO_AGENT_API_KEY         Optional; read from the environment so the
                                    value never appears in argv or `ps`

Required for --agent-runtime codex or pi:
  ALPHAAPOLLO_AGENT_MODEL           Model; authentication uses the installed CLI
  ALPHAAPOLLO_PI_PROVIDER           Pi provider (Pi only)

Examples:
  # Agentic, one task, against a server this checkout launches
  ALPHAAPOLLO_LIBERO_DATASET=/data/prepared/libero_spatial/v1 \
  ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/data/run/artifacts \
  ALPHAAPOLLO_ROBOTICS_RUN_DIR=/data/run/agentic \
  ALPHAAPOLLO_OPENPI_CHECKPOINT=gs://openpi-assets/checkpoints/pi05_libero \
  ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY=openpi-assets/pi05_libero \
  ALPHAAPOLLO_AGENT_BASE_URL=http://127.0.0.1:8001/v1 \
  ALPHAAPOLLO_AGENT_MODEL=served-model \
    ./examples/robotics/run_libero.sh \
      --task libero_spatial:3:pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate

  # Direct, against an OpenPI server already listening on 127.0.0.1:8000
  ./examples/robotics/run_libero.sh --driver direct --openpi remote

  # Pi, explicit model/provider, with only vla_act and finish
  ALPHAAPOLLO_AGENT_MODEL=gpt-5.5 ALPHAAPOLLO_PI_PROVIDER=openai-codex \
    ./examples/robotics/run_libero.sh --driver agent --agent-runtime pi
"""


class _LauncherError(ValueError):
    """An invalid launcher input, reported with the established CLI exit code."""


@dataclass(slots=True)
class _Options:
    driver: str = "agent"
    agent_runtime: str = "alphaapollo"
    dataset_format: str = "parquet"
    record_dir: str = ""
    openpi: str = "local"
    openpi_host: str = "127.0.0.1"
    openpi_port: str = "8000"
    dry_run: bool = False
    tasks: list[str] = field(default_factory=list)
    suites: list[str] = field(default_factory=list)
    tools: str | None = None
    perception_endpoint: str | None = None
    perception_provider: str | None = None
    perception_model: str | None = None


def _parse_arguments(arguments: Sequence[str]) -> _Options | None:
    options = _Options()
    value_options = {
        "--driver",
        "--agent-runtime",
        "--task",
        "--suite",
        "--tools",
        "--perception-endpoint",
        "--perception-provider",
        "--perception-model",
        "--dataset-format",
        "--record-dir",
        "--openpi",
        "--openpi-host",
        "--openpi-port",
    }
    strict_attached_values = {
        "--tools",
        "--perception-endpoint",
        "--perception-provider",
        "--perception-model",
    }
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        index += 1
        if argument in {"-h", "--help"}:
            print(_HELP, end="")
            return None
        if argument == "--dry-run":
            options.dry_run = True
            continue
        name, attached, value = argument.partition("=")
        if name not in value_options:
            raise _LauncherError(f"unknown option '{argument}'; run with --help")
        if not attached:
            value = arguments[index] if index < len(arguments) else ""
            index += 1
        if (not attached or name in strict_attached_values) and (
            not value or value.startswith("-")
        ):
            raise _LauncherError(f"{name} requires a value")
        if name == "--task":
            options.tasks.append(value)
        elif name == "--suite":
            options.suites.append(value)
        else:
            setattr(options, name[2:].replace("-", "_"), value)
    return options


def _select_leaf(options: _Options, checkout: Path) -> Path:
    for name, choices in (
        ("driver", ("agent", "direct")),
        ("agent_runtime", ("alphaapollo", "codex", "pi")),
        ("dataset_format", ("parquet", "jsonl")),
        ("openpi", ("local", "remote")),
    ):
        value = getattr(options, name)
        if value not in choices:
            choices_text = " or ".join(repr(choice) for choice in choices)
            raise _LauncherError(
                f"--{name.replace('_', '-')} must be {choices_text}, got '{value}'"
            )
        if name == "agent_runtime" and options.driver != "agent" and value != "alphaapollo":
            raise _LauncherError("--agent-runtime is valid only with --driver agent")
    if options.driver == "direct":
        suffix = "direct"
    elif options.agent_runtime == "alphaapollo":
        suffix = "agentic"
    else:
        suffix = f"{options.agent_runtime}_agentic"
    leaf = checkout / "examples/robotics/configs/runs" / f"libero_openpi_pi05_{suffix}.yaml"
    if not leaf.is_file():
        raise _LauncherError(f"missing run leaf {leaf}; run from an AlphaApollo checkout")
    return leaf


def _require_environment(name: str, reason: str = "") -> str:
    value = os.environ.get(name, "")
    if not value:
        raise _LauncherError(f"{name} is required{reason}")
    return value


def _validate_inputs(options: _Options) -> list[str]:
    for name in (
        "ALPHAAPOLLO_LIBERO_DATASET",
        "ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT",
        "ALPHAAPOLLO_ROBOTICS_RUN_DIR",
        "ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY",
    ):
        _require_environment(name)
    if options.openpi == "local":
        _require_environment("ALPHAAPOLLO_OPENPI_CHECKPOINT", " for --openpi local")
    tool_options = (
        options.tools,
        options.perception_endpoint,
        options.perception_provider,
        options.perception_model,
    )
    if options.driver == "agent" and options.agent_runtime == "alphaapollo":
        _require_environment("ALPHAAPOLLO_AGENT_BASE_URL", " for --driver agent")
        _require_environment("ALPHAAPOLLO_AGENT_MODEL", " for --driver agent")
    elif any(value is not None for value in tool_options):
        if options.driver == "agent":
            raise _LauncherError(
                "--tools and --perception-* are fixed for external agent runtime recipes"
            )
        raise _LauncherError(
            "--tools and --perception-* apply only to --driver agent; Direct grants no tools"
        )
    if options.driver == "agent" and options.agent_runtime != "alphaapollo":
        _require_environment("ALPHAAPOLLO_AGENT_MODEL", " for external agents")
        if options.agent_runtime == "pi":
            _require_environment("ALPHAAPOLLO_PI_PROVIDER", " for --agent-runtime pi")
        if not options.dry_run and shutil.which(options.agent_runtime) is None:
            raise _LauncherError(
                f"{options.agent_runtime} is required for --agent-runtime {options.agent_runtime}"
            )

    tool_ids = []
    if options.tools:
        tool_ids = list(
            dict.fromkeys(
                tool for value in options.tools.split(",") if (tool := value.replace(" ", ""))
            )
        )
        # This is the existing LIBERO convenience recipe, not a Workflow grant default.
        for required in ("vla_act", "finish"):
            if required not in tool_ids:
                tool_ids.append(required)
    wants_perception = bool({"segment", "detect_objects"}.intersection(tool_ids))
    if options.perception_provider is not None and options.perception_endpoint is None:
        raise _LauncherError("--perception-provider requires --perception-endpoint")
    if options.perception_model is not None and options.perception_endpoint is None:
        raise _LauncherError("--perception-model requires --perception-endpoint")
    if options.perception_endpoint is not None and options.perception_model is None:
        raise _LauncherError("--perception-endpoint requires --perception-model")
    if wants_perception and not options.perception_endpoint:
        raise _LauncherError("granting segment/detect_objects requires --perception-endpoint")
    if options.perception_endpoint and not wants_perception:
        raise _LauncherError(
            "--perception-endpoint was given but no perception tool is granted; "
            "add segment or detect_objects to --tools"
        )
    # Preserve the launcher's accepted inputs while changing its serializer.
    for value in tool_options[1:]:
        if value is not None and ('"' in value or "\\" in value):
            raise _LauncherError("perception values must not contain quotes or backslashes")

    dataset = os.environ["ALPHAAPOLLO_LIBERO_DATASET"]
    if not (Path(dataset) / "manifest.json").is_file():
        raise _LauncherError(
            "ALPHAAPOLLO_LIBERO_DATASET must name the build directory containing "
            f"manifest.json, not the output root: {dataset}"
        )
    if not all(
        (Path(dataset) / half / f"test.{options.dataset_format}").is_file()
        for half in ("public", "private")
    ):
        raise _LauncherError(
            f"prepared build has no .{options.dataset_format} rows; "
            f"prepare with --format {options.dataset_format} or pass --dataset-format"
        )
    run_dir = os.environ["ALPHAAPOLLO_ROBOTICS_RUN_DIR"]
    if Path(run_dir).exists():
        raise _LauncherError(
            "ALPHAAPOLLO_ROBOTICS_RUN_DIR already exists; real runs require "
            f"a fresh directory: {run_dir}"
        )
    return tool_ids


def _overrides(options: _Options, tool_ids: list[str]) -> list[str]:
    values: list[tuple[str, object]] = []
    if options.dataset_format != "parquet":
        dataset = os.environ["ALPHAAPOLLO_LIBERO_DATASET"]
        values.extend(
            (
                ("dataset.format", options.dataset_format),
                ("dataset.path", f"{dataset}/public/test.{options.dataset_format}"),
                ("dataset.task_payload_path", f"{dataset}/private/test.{options.dataset_format}"),
            )
        )
    if options.tasks:
        values.append(("execution.coverage.tasks", options.tasks))
    suites = list(options.suites)
    if options.tasks and not suites:
        for task in options.tasks:
            suite, separator, _rest = task.partition(":")
            if not separator:
                raise _LauncherError(
                    f"--task must be <suite>:<task_index>:<task_name>, got '{task}'"
                )
            if suite not in suites:
                suites.append(suite)
    if suites:
        values.append(("execution.coverage.suites", suites))
    if options.record_dir:
        values.append(("environment.options.backend.options.record_dir", options.record_dir))
    if tool_ids:
        values.append(("runtimes.robot_agent.options.tools", tool_ids))
    if options.perception_endpoint:
        # The optional parent mapping must be set whole, not by missing nested paths.
        values.append(
            (
                "driver.options.perception",
                {
                    "type": "mcp",
                    "options": {
                        "endpoint": options.perception_endpoint,
                        "provider": options.perception_provider or "sam3",
                        "model": options.perception_model,
                    },
                },
            )
        )
    return [part for key, value in values for part in ("--set", f"{key}={json.dumps(value)}")]


def _remote_leaf(options: _Options, leaf: Path) -> str:
    # JSON is valid YAML, avoiding a second YAML serializer and preserving scalar types.
    # Port stays a number for the existing strict deployment validator.
    try:
        port: object = json.loads(options.openpi_port)
    except ValueError:
        port = options.openpi_port
    return (
        json.dumps(
            {
                "defaults": [
                    leaf.stem,
                    {"override deployment/openpi@deployment": "remote"},
                    "_self_",
                ],
                "deployment": {
                    "options": {
                        "host": options.openpi_host,
                        "port": port,
                        "expected": {
                            "checkpoint_identity": os.environ[
                                "ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY"
                            ]
                        },
                    }
                },
            },
            indent=2,
        )
        + "\n"
    )


def _run_workflow(command: list[str], checkout: Path) -> int:
    # Only the launcher receives terminal signals; forwarding then reaches the
    # Workflow and its children once, without interrupting their cleanup twice.
    with subprocess.Popen(command, cwd=checkout, start_new_session=True) as process:

        def forward_signal(signum: int, _frame: FrameType | None) -> None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass  # The Workflow exited before the signal was sent.

        previous = {
            signum: signal.signal(signum, forward_signal)
            for signum in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            status = process.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    return status if status >= 0 else 128 - status


def _exit_on_signal(signum: int, _frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def main(arguments: Sequence[str], *, checkout: Path) -> int:
    previous_termination = signal.signal(signal.SIGTERM, _exit_on_signal)
    try:
        with ExitStack() as cleanup:
            options = _parse_arguments(arguments)
            if options is None:
                return 0
            leaf = _select_leaf(options, checkout)
            tool_ids = _validate_inputs(options)
            overrides = _overrides(options, tool_ids)
            config = leaf
            if options.openpi == "remote":
                if options.dry_run:
                    config = (
                        leaf.parent
                        / f".run_libero_{options.driver}_{options.agent_runtime}_external.yaml"
                    )
                else:
                    # Hydra resolves the selected sibling leaf from this same directory.
                    stream = cleanup.enter_context(
                        tempfile.NamedTemporaryFile(
                            mode="w",
                            encoding="utf-8",
                            dir=leaf.parent,
                            prefix=f".run_libero_{options.driver}_{options.agent_runtime}_",
                            suffix="_external.yaml",
                        )
                    )
                    config = Path(stream.name)
                    stream.write(_remote_leaf(options, leaf))
                    stream.flush()
            command = [
                "python",
                "-m",
                "alphaapollo.workflows.main",
                "--config",
                str(config),
                *overrides,
            ]
            if options.dry_run:
                if options.openpi == "remote":
                    print(
                        f"# --openpi remote generates this leaf from {leaf.name} at run time,",
                        file=sys.stderr,
                    )
                    print(
                        "# selecting the external deployment and pinning host/port/identity.",
                        file=sys.stderr,
                    )
                print(shlex.join(command))
                return 0
            print(
                f"run_libero.sh: driver={options.driver} agent_runtime={options.agent_runtime} "
                f"openpi={options.openpi} dataset={options.dataset_format}",
                flush=True,
            )
            print(
                f"run_libero.sh: output -> {os.environ['ALPHAAPOLLO_ROBOTICS_RUN_DIR']}", flush=True
            )
            return _run_workflow(command, checkout)
    except (_LauncherError, OSError) as exc:
        print(f"run_libero.sh: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous_termination)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[2:], checkout=Path(sys.argv[1])))

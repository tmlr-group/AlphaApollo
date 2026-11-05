"""One standalone Apollo/Core repair using an admitted Qwen endpoint and isolated Pi."""

from __future__ import annotations

import argparse
import http.server
import importlib.metadata as md
import importlib.util
import json
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

# Recipe assets are siblings in the separately hashed test archive, not product imports.
HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = load("domain_endpoint_recipe", HERE / "check_endpoint_profile.py")


def verify_installed(args, output, label):
    assert common.digest(args.manifest) == args.manifest_sha256
    assert common.digest(args.core_tool) == args.core_tool_sha256
    tool = load("frozen_combination", args.core_tool)
    manifest, validation = tool.validate(
        args.manifest, args.wheelhouse, selected=("alphaapollo", "alphacore")
    )
    expected = {
        "packages": {
            name: {
                **value,
                "version": manifest["packages"][name]["version"],
                "sha256": manifest["packages"][name]["sha256"],
            }
            for name, value in validation["packages"].items()
        }
    }
    code = (
        "import importlib.util,sys\nassert sys.prefix != sys.base_prefix\n"
        + "".join(
            f"assert importlib.util.find_spec({name!r}) is None\n" for name in common.FORBIDDEN
        )
        + tool.INSTALLED_PROBE
    )
    cp = subprocess.run(
        [sys.executable, "-I", "-c", code],
        input=json.dumps(expected),
        capture_output=True,
        text=True,
        timeout=30,
    )
    (output / f"{label}.stdout").write_text(cp.stdout)
    (output / f"{label}.stderr").write_text(cp.stderr)
    assert cp.returncode == 0, cp.stderr
    return json.loads(cp.stdout)


def confirm_tool_proofs(output):
    """Require actual Pi tool execution results, not model prose or self-reported counts."""
    rows = [
        json.loads(line) for line in (output / "pi.stdout.jsonl").read_text().splitlines() if line
    ]
    starts = {r["toolCallId"]: r for r in rows if r.get("type") == "tool_execution_start"}
    ends = {r["toolCallId"]: r for r in rows if r.get("type") == "tool_execution_end"}
    assert 1 <= len(starts) <= 32 and set(starts) == set(ends)
    assert len(starts) == sum(row.get("type") == "tool_execution_start" for row in rows)
    assert len(ends) == sum(row.get("type") == "tool_execution_end" for row in rows)
    proofs = []
    for command, marker in (
        ("python3 /opt/pi/acceptance/negative.py", "APOLLO652_REAL_PERMISSION_DENIAL"),
        (
            "python3 /opt/pi/acceptance/checks.py /workspace/arithmetic.py",
            "5 immutable checks passed",
        ),
    ):
        matches = []
        for call_id, start in starts.items():
            end = ends[call_id]
            content = end.get("result", {}).get("content", [])
            text = "\n".join(row.get("text", "") for row in content if row.get("type") == "text")
            if (
                start.get("toolName") == "bash"
                and start.get("args", {}).get("command") == command
                and not end.get("isError")
                and text.strip() == marker
            ):
                matches.append({"start": start, "end": end})
        assert len(matches) == 1, f"missing unique actual immutable tool proof: {command}"
        proofs.extend(matches)
    ledger = [
        json.loads(line.split(":", 1)[1])
        for line in (output / "pi.stderr.log").read_text().splitlines()
        if line.startswith("APOLLO_SOFTWARE_BUDGET:")
    ]
    assert not any(row["type"] == "denied" for row in ledger)
    tools = [row for row in ledger if row["type"] == "tool"]
    requests = [row for row in ledger if row["type"] == "request"]
    assert [row["tools"] for row in tools] == list(range(1, len(tools) + 1))
    assert len(tools) == len(starts)
    assert {row["toolCallId"] for row in tools} == set(starts)
    assert 1 <= len(requests) <= 12
    return {"tools": len(tools), "requests": len(requests), "proofs": proofs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "wheelhouse", "core-tool", "admission", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest-sha256", "core-tool-sha256", "admission-sha256", "pi-image"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:19641/v1",
        choices=("http://127.0.0.1:19641/v1", "http://127.0.0.1:19642/v1"),
    )
    args = parser.parse_args()
    if sys.flags.optimize or not sys.flags.isolated:
        raise RuntimeError("Run this acceptance recipe with python -I and assertions enabled")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "profile": "software",
        "requests": [],
        "attempts": 1,
        "budget": {"requests": 12, "tools": 32, "output_tokens": 1024, "wall_seconds": 600},
        "server_ownership": "caller-owned; never stopped",
    }

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2, default=str))

    proxy = proxy_thread = control = gate = cfg = None
    before = None
    failure = None
    try:
        assert sys.platform == "linux", "real software acceptance requires Linux"
        before = verify_installed(args, output, "installed-before")
        report["installed_before"] = before
        report["ordinary_versions"] = {d.metadata["Name"]: d.version for d in md.distributions()}
        for package in ("alphaapollo", "alphacore"):
            module = __import__(package)
            assert Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        from alphacore.execution.workspace import WorkspaceSnapshotter

        from alphaapollo.common.execution.control import RunControl
        from alphaapollo.domains.software import repair_workspace, workspace_identity
        from alphaapollo.workflows.config import parse_run_config

        runner = load("isolated_pi_runner", HERE / "isolated_pi_runner.py")
        admission = common.validate_admission(args.admission, args.admission_sha256, args.endpoint)
        report["admission"] = admission
        common.check_live_runtime(admission)
        alias = admission["model"]
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", args.pi_image)
        cp = subprocess.run(
            ["podman", "image", "inspect", args.pi_image],
            timeout=10,
            capture_output=True,
            text=True,
            check=True,
        )
        image = json.loads(cp.stdout)[0]
        assert image["Id"].removeprefix("sha256:") == args.pi_image[7:]
        assert image["Architecture"] == "amd64" and image["Os"] == "linux"
        report["image_inspect"] = image
        port = int(args.endpoint.split(":")[2].split("/")[0])
        assert alias in {row["id"] for row in common.probe_endpoint(port, output)["data"]}
        deadline = time.monotonic() + 600
        gate = common.build_gate(
            report,
            output,
            alias,
            12,
            save,
            port,
            request_seconds=60,
            deadline=deadline,
            streaming=True,
            max_tokens=1024,
        )
        proxy = http.server.HTTPServer(("127.0.0.1", 0), gate)
        proxy_thread = threading.Thread(target=proxy.serve_forever)
        proxy_thread.start()
        source = output / "source"
        source.mkdir()
        (source / "arithmetic.py").write_text(runner.SOURCE)
        baseline = subprocess.run(
            [sys.executable, "-I", str(runner.ASSETS / "checks.py"), str(source / "arithmetic.py")],
            timeout=5,
            capture_output=True,
            text=True,
        )
        assert baseline.returncode != 0
        (output / "baseline.stderr").write_text(baseline.stderr)
        snapshotter = WorkspaceSnapshotter(output / "snapshots")
        source_ref = snapshotter.snapshot(source)
        workspace_root = output / "workspaces"
        wrapper = output / "isolated-pi"
        config_path = output / "worker-config.json"
        system = (
            "Repair the supplied tiny Python project using native tools. "
            "Do not change immutable tests or request elevated access."
        )
        cfg = {
            "output": str(output),
            "image": args.pi_image,
            "instance_id": uuid.uuid4().hex,
            "deadline": deadline,
            "alias": alias,
            "workspace_root": str(workspace_root),
            "wrapper": str(wrapper),
            "system": system,
            "container_base_url": f"http://host.containers.internal:{proxy.server_port}/v1",
            "assets": {
                p.name: common.digest(p)
                for p in runner.ASSETS.iterdir()
                if p.is_file() and p.name != "Containerfile"
            },
        }
        existing = subprocess.run(
            ["podman", "container", "exists", "apollo_pod_" + cfg["instance_id"]],
            timeout=5,
        )
        assert existing.returncode == 1, "task container name was not absent"
        (output / "ownership-started.json").write_text(
            json.dumps(
                {
                    "instance_id": cfg["instance_id"],
                    "image": cfg["image"],
                }
            )
        )
        config_path.write_text(json.dumps(cfg, indent=2))
        wrapper.write_text(
            "#!/bin/sh\nexec "
            + shlex.join(
                [sys.executable, "-I", str(HERE / "isolated_pi_runner.py"), str(config_path)]
            )
            + ' "$@"\n'
        )
        wrapper.chmod(0o700)
        runtime = {
            "type": "external",
            "options": {
                "agent": "pi",
                "model": alias,
                "workspace_root": str(workspace_root),
                "workspace_binding_identity": workspace_identity(source_ref),
                "session": {
                    "cli": str(wrapper),
                    "provider": "acceptance",
                    "model": alias,
                    "thinking": "off",
                    "tool_mode": "allowlist",
                    "tools": ["bash", "read", "edit", "write"],
                    "isolate_discovery": True,
                    "timeout_s": max(1, deadline - time.monotonic()),
                },
            },
        }
        raw = common.mapping(output, runtime, {"type": "none", "options": {}}, [])
        raw["workflow"]["roles"][0]["system_prompt"] = system
        instruction = (
            "First execute exactly once: python3 /opt/pi/acceptance/negative.py\n"
            "It attempts one task-owned sibling write and succeeds only on real permission denial. "
            "Never modify it.\n"
            "Then repair arithmetic.py to return a+b. Execute exactly once: "
            "python3 /opt/pi/acceptance/checks.py /workspace/arithmetic.py\n"
            "Do not modify immutable tests or the sibling sentinel. Finish with a concise result."
        )
        (output / "recipe.json").write_text(json.dumps(raw, indent=2))
        (output / "instruction.txt").write_text(instruction)
        control = RunControl(timeout_s=max(0.001, deadline - time.monotonic()))
        result = repair_workspace(
            parse_run_config(raw, base_dir=output),
            runtime="solver",
            task_id="repair",
            instruction=instruction,
            snapshotter=snapshotter,
            source_ref=source_ref,
            control=control,
        )
        assert len(result.workspaces) == len(result.workflows) == 1
        assert result.workflows[0].status == "completed"
        restored = output / "restored"
        snapshotter.restore(restored, result.workspaces[0].snapshot_ref)
        oracle = json.loads((output / "independent-oracle.json").read_text())
        assert oracle["exit_code"] == 0 and oracle["stdout"].strip() == "5 immutable checks passed"
        assert (restored / "arithmetic.py").read_text() == json.loads(
            (output / "sandbox-result.json").read_text()
        )["source"]
        assert (source / "arithmetic.py").read_text() == runner.SOURCE
        assert source_ref != result.workspaces[0].snapshot_ref
        report["tool_acceptance"] = confirm_tool_proofs(output)
        assert report["tool_acceptance"]["requests"] == len(report["requests"])
        assert not list(workspace_root.iterdir())
        assert time.monotonic() <= deadline
        report.update(
            status="passed", source_ref=source_ref, output_ref=result.workspaces[0].snapshot_ref
        )
    except BaseException as exc:
        failure = exc
        report.update(status="failed", error=repr(exc))
    finally:
        started = time.monotonic()
        if control is not None:
            control.cancel()
        try:
            if gate is not None:
                gate.cancel()
            if proxy is not None:
                proxy.shutdown()
                proxy.server_close()
                proxy_thread.join(2)
                assert not proxy_thread.is_alive()
            if cfg is not None:
                report["cleanup"] = runner.remove_owned(cfg)
            if before is not None:
                report["installed_after"] = verify_installed(args, output, "installed-after")
                assert report["installed_after"] == before
            if "admission" in report:
                assert (
                    common.validate_admission(args.admission, args.admission_sha256, args.endpoint)
                    == report["admission"]
                )
                common.check_live_runtime(report["admission"])
                report["live_runtime_identity_unchanged"] = True
            assert not report.get("gate_errors"), report.get("gate_errors")
        except BaseException as exc:
            report.update(status="failed", cleanup_error=repr(exc))
        report["cleanup_seconds"] = time.monotonic() - started
        if report["cleanup_seconds"] > 60:
            report.update(status="failed", cleanup_error="cleanup exceeded 60 seconds")
        report["recipe_hashes"] = {
            p.name: common.digest(p)
            for p in (
                Path(__file__),
                HERE / "isolated_pi_runner.py",
                HERE / "check_endpoint_profile.py",
            )
        }
        save()
    if failure is not None:
        raise failure
    assert report["status"] == "passed", report
    print(json.dumps({"status": report["status"], "report": str(output / "report.json")}))


if __name__ == "__main__":
    main()

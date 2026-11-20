"""Task-scoped NCU MCP tools; an operator-owned launcher controls GPU execution."""

import argparse
import hashlib
import json
import subprocess
import uuid
from pathlib import Path


class Profiler:
    def __init__(self, root, launcher, *, workspace=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.launcher = tuple(launcher)
        if not self.launcher or not all(isinstance(x, str) and x for x in self.launcher):
            raise ValueError("An explicit bounded GPU launcher argv is required")

    def profile(self, harness_source, question, kernel_name=None):
        if (
            not isinstance(harness_source, str)
            or not 0 < len(harness_source.encode()) <= 1024 * 1024
        ):
            raise ValueError("Provide a standalone Python harness up to 1 MiB")
        if not isinstance(question, str) or not 0 < len(question) <= 4096:
            raise ValueError("A bounded profiling question is required")
        if kernel_name is not None and (
            not isinstance(kernel_name, str) or not 0 < len(kernel_name) <= 256
        ):
            raise ValueError("kernel_name must be a bounded NCU kernel filter")
        candidate_sha256 = None
        if self.workspace is not None:
            from candidate_snapshot import package

            harness_source, candidate_sha256 = package(harness_source, self.workspace)
        run_id = uuid.uuid4().hex
        run = self.root / run_id
        run.mkdir(mode=0o700)
        (run / "harness.py").write_text(harness_source)
        request = {
            "id": run_id,
            "question": question,
            "sha256": hashlib.sha256(harness_source.encode()).hexdigest(),
        }
        if candidate_sha256 is not None:
            request["candidate_sha256"] = candidate_sha256
        if kernel_name is not None:
            request["kernel_name"] = kernel_name
        (run / "request.json").write_text(json.dumps(request))
        # The launcher must fence the GPU, sandbox the untrusted harness, and bound
        # its process tree. It receives only this run path, never model arguments.
        with (run / "launcher.log").open("xb") as log:
            result = subprocess.run([*self.launcher, str(run)], stdout=log, stderr=log, check=False)
        output = run / "result.json"
        if not output.is_file():
            record = {
                "status": "infrastructure_error",
                "exit_code": result.returncode,
                "reason": "Profiler launcher produced no result",
            }
            output.write_text(json.dumps(record))
        return self.report(run_id)

    def report(self, run_id):
        if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
            raise ValueError("Invalid run id")
        run = self.root / run_id
        result = json.loads((run / "result.json").read_text())
        # Raw reports remain operator evidence; expose only the bounded summary.
        summary = run / "summary.txt"
        return {
            "id": run_id,
            "result": result,
            "summary": summary.read_text()[:24000] if summary.is_file() else "",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    profiler = Profiler(
        config["report_root"], config["launcher"],
        workspace=Path.cwd() if config.get("snapshot_candidate", False) else None,
    )
    serve(profiler)


def serve(profiler):
    """The newline-delimited stdio MCP transport used by Apollo's Pi extension."""
    import sys

    catalog = [
        {
            "name": "ncu_profile",
            "description": "Profile a standalone Python harness. "
            "Diagnostic only, not official scoring. GPU/permission failures remain explicit."
            + (" Current main.py is snapshotted automatically; use import main. "
               "Do not import absolute workspace paths or embed candidate code."
               if profiler.workspace is not None else ""),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "harness_source": {"type": "string"},
                    "question": {"type": "string"},
                    "kernel_name": {
                        "type": "string",
                        "description": "Optional NCU kernel-name filter, e.g. regex:my_kernel",
                    },
                },
                "required": ["harness_source", "question"],
                "additionalProperties": False,
            },
        },
        {
            "name": "ncu_report",
            "description": "Read a retained NCU result and summary.",
            "inputSchema": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    ]
    for line in sys.stdin:
        request = json.loads(line)
        if "id" not in request:
            continue
        method = request.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "flashinfer-ncu", "version": "1.0.0"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": catalog}
        elif method == "tools/call":
            try:
                params = request["params"]
                functions = {"ncu_profile": profiler.profile, "ncu_report": profiler.report}
                answer = functions[params["name"]](**params.get("arguments", {}))
                result = {
                    "content": [{"type": "text", "text": json.dumps(answer)}],
                    "isError": False,
                }
            except Exception as exc:
                result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        else:
            print(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "error": {"code": -32601, "message": "Method not found"},
                    }
                ),
                flush=True,
            )
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)


if __name__ == "__main__":
    main()

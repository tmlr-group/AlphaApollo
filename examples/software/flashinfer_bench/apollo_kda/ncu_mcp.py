"""Task-scoped NCU MCP tools; an operator-owned launcher controls GPU execution."""

import argparse
import hashlib
import json
import subprocess
import uuid
from pathlib import Path


class Profiler:
    def __init__(self, root, launcher, *, workspace=None, deduplicate=False):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.deduplicate = deduplicate
        self.completed = {}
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
        fingerprint = hashlib.sha256(json.dumps([harness_source, kernel_name]).encode()).hexdigest()
        if self.deduplicate and fingerprint in self.completed:
            answer = self.report(self.completed[fingerprint])
            answer["reused"] = True
            return answer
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
        answer = self.report(run_id)
        if (
            self.deduplicate
            and "report_import_error" not in answer["result"]
            and answer["result"].get("status")
            in {
                "complete",
                "execution_error",
                "missing_report",
            }
        ):
            self.completed[fingerprint] = run_id
        return answer

    def report(self, run_id, offset=0, limit=12000):
        if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
            raise ValueError("Invalid run id")
        run = self.root / run_id
        result = json.loads((run / "result.json").read_text())
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative character offset")
        if type(limit) is not int or not 1 <= limit <= 24000:
            raise ValueError("limit must be between 1 and 24000 characters")
        full = run / "report.txt"
        report = full if full.is_file() else run / "summary.txt"
        # Page bounded chunks without reading an entire long report into memory.
        text = ""
        more = False
        if report.is_file():
            with report.open() as stream:
                remaining = offset
                while remaining:
                    chunk = stream.read(min(remaining, 65536))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                text = stream.read(limit)
                more = bool(stream.read(1))
        return {
            "id": run_id,
            "result": result,
            "summary": text,
            "offset": offset,
            "next_offset": offset + len(text) if more else None,
            "full_report_available": full.is_file(),
            "guidance": "Read next_offset to continue; repeating a page reveals no new text.",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    profiler = Profiler(
        config["report_root"],
        config["launcher"],
        workspace=Path.cwd() if config.get("snapshot_candidate", False) else None,
        deduplicate=config.get("deduplicate_profiles", False),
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
            + (
                " Current main.py is snapshotted automatically; use import main. "
                "Do not import absolute workspace paths or embed candidate code."
                if profiler.workspace is not None
                else ""
            ),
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
            "description": "Read retained NCU text by character offset. Follow next_offset "
            "until null for the full report. Repeating the same page adds no information.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 24000},
                },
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

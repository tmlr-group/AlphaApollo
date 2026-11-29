"""Task-scoped NCU MCP tools; an operator-owned launcher controls GPU execution."""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import argparse
import fnmatch
import hashlib
import json
import subprocess
import uuid
from collections.abc import Sequence
from pathlib import Path


class Profiler:
    def __init__(self, root, launcher, *, workspace=None):
        if (
            not isinstance(launcher, Sequence)
            or isinstance(launcher, (str, bytes))
            or not launcher
            or not all(isinstance(x, str) and x for x in launcher)
        ):
            raise ValueError("An explicit bounded GPU launcher argv is required")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.workspace = Path(workspace).resolve() if workspace is not None else None
        self.launcher = tuple(launcher)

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
            from flashinfer_bench.tools.ncu.candidate_snapshot import package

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

    def report(self, run_id, action=None, metric=None):
        if (
            not isinstance(run_id, str)
            or len(run_id) != 32
            or any(c not in "0123456789abcdef" for c in run_id)
        ):
            raise ValueError("Invalid run id")
        if action is not None and (type(action) is not int or action < 0):
            raise ValueError("action must be a nonnegative action index")
        if metric is not None and (not isinstance(metric, str) or not 0 < len(metric) <= 256):
            raise ValueError("metric must be a metric name or glob of up to 256 characters")
        if metric is not None and action is None:
            raise ValueError(
                "metric requires action. Call ncu_report with run_id only to list kernel launches, "
                "then pass a zero-based action index from that overview with metric."
            )
        run = self.root / run_id
        result = json.loads((run / "result.json").read_text())
        answer = {"id": run_id, "result": result}
        log = run / "summary.txt"
        if log.exists():
            with log.open(encoding="utf-8", errors="replace") as stream:
                answer["harness_log"] = stream.read(24000)
        path = run / "analysis.json"
        if not path.exists():
            answer["analysis_available"] = False
            return answer
        data = json.loads(path.read_text())
        answer.update(
            analysis_available=True, parser=data["parser"], action_count=len(data["actions"])
        )
        actions = data["actions"]
        if action is None:
            answer["actions"] = [
                {
                    "index": a["index"],
                    "name": a["name"],
                    "metrics": {
                        n: a["metrics"].get(n)
                        for n in (
                            "gpu__time_duration.sum",
                            "launch__grid_size",
                            "launch__block_size",
                            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
                            "dram__bytes_read.sum.per_second",
                        )
                    },
                }
                for a in actions
            ]
        else:
            if action >= len(actions):
                raise ValueError("Unknown action index")
            selected = actions[action]
            if metric is None:
                names = data["key_metric_names"]
                metrics = {n: selected["metrics"].get(n) for n in names}
            else:
                metrics = {
                    n: v for n, v in selected["metrics"].items() if fnmatch.fnmatchcase(n, metric)
                }
            answer["action"] = {
                "index": action,
                "name": selected["name"],
                "metrics": metrics,
                "rules": selected["rules"],
                "rule_error": selected.get("rule_error"),
            }
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    profiler = Profiler(
        config["report_root"],
        config["launcher"],
        workspace=Path.cwd() if config.get("snapshot_candidate", False) else None,
    )
    serve(profiler)


def _send_error(identifier, code, message):
    print(
        json.dumps(
            {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}
        ),
        flush=True,
    )


def serve(profiler):
    """The newline-delimited stdio MCP transport used by Apollo's Pi extension."""
    import sys

    catalog = [
        {
            "name": "ncu_profile",
            "description": "Run a standalone Python harness with Nsight Compute."
            + (
                " Current main.py is available through import main."
                if profiler.workspace is not None
                else ""
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "harness_source": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Standalone Python harness, at most 1 MiB of UTF-8 bytes. "
                        "When snapshotting main.py, the combined encoded package must also fit.",
                    },
                    "question": {"type": "string", "minLength": 1, "maxLength": 4096},
                    "kernel_name": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 256,
                        "description": "Optional NCU kernel-name filter, e.g. regex:my_kernel",
                    },
                },
                "required": ["harness_source", "question"],
                "additionalProperties": False,
            },
        },
        {
            "name": "ncu_report",
            "description": "Query metrics parsed by the NVIDIA ncu_report Python API. "
            "Call with run_id only for a kernel launch overview, then select a zero-based action "
            "index for upstream key metrics and rules. An optional metric name or glob selects "
            "other collected metrics; metric requires action.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "run_id": {
                        "type": "string",
                        "minLength": 32,
                        "maxLength": 32,
                        "pattern": "^[0-9a-f]{32}$",
                        "description": "The id returned by ncu_profile.",
                    },
                    "action": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Zero-based action index from the kernel launch overview. "
                        "Required when metric is supplied; omit both for an overview.",
                    },
                    "metric": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 256,
                        "description": "Metric name or glob, e.g. dram__*; requires action. "
                        "Omit to retrieve the selected action's key metrics and rules.",
                    },
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    ]
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            # Keep stdout protocol-only and avoid echoing arbitrary request contents.
            _send_error(None, -32700, "Parse error")
            continue
        if (
            not isinstance(request, dict)
            or request.get("jsonrpc") != "2.0"
            or not isinstance(request.get("method"), str)
        ):
            _send_error(None, -32600, "Invalid Request")
            continue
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
            _send_error(request["id"], -32601, "Method not found")
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)


if __name__ == "__main__":
    main()

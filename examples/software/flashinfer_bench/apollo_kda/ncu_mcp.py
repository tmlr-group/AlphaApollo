"""Task-scoped NCU MCP tools; an operator-owned launcher controls GPU execution."""

import argparse
import hashlib
import json
import subprocess
import uuid
from pathlib import Path


class Profiler:
    def __init__(self, root, launcher):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.launcher = tuple(launcher)
        if not self.launcher or not all(isinstance(x, str) and x for x in self.launcher):
            raise ValueError("An explicit bounded GPU launcher argv is required")

    def profile(self, harness_source, question):
        if (
            not isinstance(harness_source, str)
            or not 0 < len(harness_source.encode()) <= 1024 * 1024
        ):
            raise ValueError("Provide a standalone Python harness up to 1 MiB")
        if not isinstance(question, str) or not 0 < len(question) <= 4096:
            raise ValueError("A bounded profiling question is required")
        run_id = uuid.uuid4().hex
        run = self.root / run_id
        run.mkdir(mode=0o700)
        (run / "harness.py").write_text(harness_source)
        request = {
            "id": run_id,
            "question": question,
            "sha256": hashlib.sha256(harness_source.encode()).hexdigest(),
        }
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
    profiler = Profiler(config["report_root"], config["launcher"])
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("flashinfer-ncu")

    @server.tool()
    def ncu_profile(harness_source: str, question: str) -> dict:
        """Profile a standalone Python harness; state shapes and question explicitly.

        This is diagnostic profiling, NOT official correctness or speed scoring.
        GPU availability/permissions may fail; inspect the returned status.
        """
        return profiler.profile(harness_source, question)

    @server.tool()
    def ncu_report(run_id: str) -> dict:
        """Read a retained profiling result and bounded NCU summary."""
        return profiler.report(run_id)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()

"""Operator-configured sandbox/lease adapter, never a model-selected shell command."""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import argparse
import json
import subprocess
from pathlib import Path

from flashinfer_bench.tools.ncu.bounded import run


def log_summary(path):
    """Scan permission failures across the full log while retaining only its tail."""
    tail = ""
    permission_denied = False
    with path.open(errors="replace") as stream:
        while chunk := stream.read(64 * 1024):
            # The retained suffix also detects an error marker across read boundaries.
            window = tail + chunk
            permission_denied |= "ERR_NVGPUCTRPERM" in window
            tail = window[-24000:]
    return tail, permission_denied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config["report_root"]).resolve()
    folder = args.run_directory.resolve()
    if folder.parent != root or not (folder / "request.json").is_file():
        raise ValueError("Run must be a direct child of the configured report root")
    check_argv = config["lease_check"]

    def lease_check():
        return (
            subprocess.run(
                check_argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15
            ).returncode
            == 0
        )

    try:
        if not lease_check():
            result = {"status": "gpu_unavailable", "reason": "No verified exclusive GPU lease"}
        else:
            command = [part.replace("{run}", str(folder)) for part in config["sandbox_argv"]]
            with (folder / "ncu.log").open("xb") as log:
                result = run(
                    command,
                    log,
                    memory_bytes=config["memory_bytes"],
                    timeout_seconds=config["timeout_seconds"],
                    check=lease_check,
                )
            summary, permission_denied = log_summary(folder / "ncu.log")
            if permission_denied:
                result["status"] = "profiling_permission_denied"
            if result["status"] == "complete" and not (folder / "report.ncu-rep").is_file():
                result["status"] = "missing_report"
            (folder / "summary.txt").write_text(summary)
            report = folder / "report.ncu-rep"
            if report.is_file():
                # A failed parser can leave partial JSON. Publish only a complete
                # object from a successful process; retain failed output as evidence.
                pending = folder / "analysis.pending.json"
                try:
                    argv = [
                        part.replace("{report}", str(report)).replace("{output}", str(pending))
                        for part in config["report_analysis_argv"]
                    ]
                    with (folder / "report-analysis.log").open("w") as log:
                        parsed = subprocess.run(
                            argv,
                            stdout=log,
                            stderr=log,
                            check=False,
                            timeout=config["timeout_seconds"],
                        )
                    if parsed.returncode or not pending.is_file():
                        result["report_analysis_error"] = parsed.returncode or "missing analysis"
                    else:
                        if not isinstance(json.loads(pending.read_text()), dict):
                            raise ValueError("Report analysis must be a JSON object")
                        pending.replace(folder / "analysis.json")
                except Exception as exc:
                    result["report_analysis_error"] = f"{type(exc).__name__}: {exc}"

    except Exception as exc:
        result = {"status": "infrastructure_error", "reason": str(exc)}
    (folder / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

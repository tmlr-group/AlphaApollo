"""Operator-configured sandbox/lease adapter, never a model-selected shell command."""

import argparse
import json
import subprocess
from pathlib import Path

from bounded import run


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
            text = (folder / "ncu.log").read_text(errors="replace")
            if "ERR_NVGPUCTRPERM" in text:
                result["status"] = "profiling_permission_denied"
            if result["status"] == "complete" and not (folder / "report.ncu-rep").is_file():
                result["status"] = "missing_report"
            (folder / "summary.txt").write_text(text[-24000:])
            report = folder / "report.ncu-rep"
            if report.is_file():
                importer = config.get(
                    "report_import_argv", ["ncu", "--import", "{report}", "--page", "details"]
                )
                argv = [part.replace("{report}", str(report)) for part in importer]
                with (
                    (folder / "report.txt.tmp").open("w") as output,
                    (folder / "report-import.log").open("w") as error,
                ):
                    imported = subprocess.run(
                        argv,
                        stdout=output,
                        stderr=error,
                        check=False,
                        timeout=config["timeout_seconds"],
                    )
                if imported.returncode == 0:
                    with (folder / "report.txt.tmp").open("a") as output:
                        output.write("\n\n=== Harness and profiler log ===\n" + text)
                    (folder / "report.txt.tmp").replace(folder / "report.txt")
                else:
                    result["report_import_error"] = imported.returncode
            else:
                # Complete diagnostic log, including failures and no-match runs.
                (folder / "report.txt").write_text(text)
    except Exception as exc:
        result = {"status": "infrastructure_error", "reason": str(exc)}
    (folder / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

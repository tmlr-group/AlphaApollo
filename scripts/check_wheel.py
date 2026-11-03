"""Build and validate a wheel in a new environment outside source checkouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="also use the loopback model server")
    parser.add_argument("--constraints", type=Path, help="optional previously frozen dependencies")
    parser.add_argument("--artifact-path", type=Path)
    parser.add_argument("--server-manifest", type=Path)
    parser.add_argument(
        "--web",
        action="store_true",
        help="also validate packaged workbench and a base-only install",
    )
    args = parser.parse_args()
    if args.live and any(
        path is None or not path.is_file() for path in (args.artifact_path, args.server_manifest)
    ):
        parser.error("--live requires --artifact-path and --server-manifest files")
    directory = Path(tempfile.mkdtemp(prefix="apollo-wheel-")).resolve()
    print(f"Wheel evidence and disposable environment: {directory}", flush=True)
    env = {
        key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}
    }
    if (
        subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"], cwd=directory, capture_output=True
        ).returncode
        == 0
    ):
        raise RuntimeError("temporary directory is in a checkout; choose TMPDIR outside checkouts")

    def run(command: list[str], cwd: Path = directory) -> None:
        print("+ " + " ".join(command), flush=True)
        subprocess.run(command, cwd=cwd, env=env, check=True)

    run([sys.executable, "-m", "build", "--wheel", "--outdir", str(directory / "wheel")], ROOT)
    wheels = list((directory / "wheel").glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("expected exactly one built wheel")
    wheel = wheels[0]
    record = {
        "wheel": wheel.name,
        "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "source_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        "live_requested": args.live,
        "checks_passed": False,
    }
    manifest = directory / "wheel-manifest.json"
    manifest.write_text(json.dumps(record, indent=2))
    run([sys.executable, "-m", "venv", str(directory / "venv")])
    py = str(directory / "venv" / "bin" / "python")
    constraints = ["-c", str(args.constraints.resolve())] if args.constraints else []
    extra = "web" if args.web else "api"
    run([py, "-I", "-m", "pip", "install", *constraints, f"{wheel}[{extra}]"])
    run([py, "-I", "-m", "pip", "check"])
    run([py, "-I", "-m", "alphaapollo.workflows.main", "--help"])
    shutil.copy2(ROOT / "scripts/check_package.py", directory / "check_package.py")
    shutil.copy2(ROOT / "examples/local_inference/workflow.yaml", directory / "workflow.yaml")
    run([py, "-I", "check_package.py", "--recipe", "workflow.yaml", "--output", "offline"])
    if args.web:
        shutil.copy2(ROOT / "scripts/check_workbench.py", directory / "check_workbench.py")
        run([py, "-I", "check_workbench.py", "--output", "workbench-smoke"])
        run([sys.executable, "-m", "venv", str(directory / "base-venv")])
        base_py = str(directory / "base-venv" / "bin" / "python")
        run([base_py, "-I", "-m", "pip", "install", *constraints, str(wheel)])
        run([base_py, "-I", "-m", "pip", "check"])
        run(
            [
                base_py,
                "-I",
                "-c",
                "import importlib.util, alphaapollo, alphaapollo.workflows; "
                "assert importlib.util.find_spec('openai') is None; "
                "assert importlib.util.find_spec('torch') is None; "
                "assert importlib.util.find_spec('alphahebe') is None; "
                "assert importlib.util.find_spec('alphadiana') is None; "
                "import alphaapollo.execution; "
                "print('Base-only imports passed without inference/GUI dependencies')",
            ]
        )
        run([base_py, "-I", "-m", "alphaapollo.workflows.main", "--help"])
        run([base_py, "-I", "-m", "alphaapollo.workbench", "--help"])
        record["base_isolation_passed"] = True
        record["workbench_smoke_passed"] = True
    if args.live:
        shutil.copy2(args.server_manifest, directory / "server-manifest.json")
        # Local smoke cannot inherit a proxy that sends loopback traffic elsewhere.
        for key in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            env.pop(key, None)
        run(
            [
                py,
                "-I",
                "check_package.py",
                "--recipe",
                "workflow.yaml",
                "--output",
                "live",
                "--live",
                "--artifact-path",
                str(args.artifact_path.resolve()),
                "--server-manifest",
                str(directory / "server-manifest.json"),
            ]
        )
    record["checks_passed"] = True
    manifest.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

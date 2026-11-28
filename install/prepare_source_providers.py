"""Validate explicitly selected candidate provider wheels for a source checkout.

This does not approve a combination or use the approved-artifact fetcher. The
unselected Apollo entry is an immutable placeholder, not this checkout's build.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVIDERS = "alphacore,alphacore-cli,alphacore-gui,alphadiana,alphahebe"


def regular_bytes(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular file: {path}")
    return path.read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(wheelhouse, validator, output):
    manifest_path = ROOT / "artifacts/source-provider-candidate.json"
    registry_path = ROOT / "artifacts/source-provider-candidate.registry.json"
    raw = regular_bytes(manifest_path)
    manifest = json.loads(raw)
    registry = json.loads(regular_bytes(registry_path))
    source = regular_bytes(validator)
    if manifest["status"] != "candidate":
        raise ValueError("Source preparation requires its explicit candidate selection")
    if sha(raw) != registry["manifest_sha256"] or sha(source) != registry["validator_sha256"]:
        raise ValueError("Candidate manifest or canonical validator hash mismatch")
    output = output.absolute()
    wheelhouse = wheelhouse.absolute()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Output must be a new directory beneath an existing parent")
    if not wheelhouse.is_dir() or wheelhouse.is_symlink():
        raise ValueError("Wheelhouse must be a real directory")
    # The canonical exporter resolves paths, including macOS /tmp aliases.
    output = output.parent.resolve() / output.name
    wheelhouse = wheelhouse.resolve()
    with tempfile.TemporaryDirectory(prefix="apollo-source-providers-", dir=output.parent) as tmp:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        tool = staged / "package_combination.py"
        tool.write_bytes(source)
        selection = staged / "manifest.json"
        selection.write_bytes(raw)
        wheels = staged / "wheels"
        wheels.mkdir()
        for name in PROVIDERS.split(","):
            filename = manifest["packages"][name]["wheel_filename"]
            if Path(filename).name != filename:
                raise ValueError("Wheel filename must be a basename")
            (wheels / filename).write_bytes(regular_bytes(wheelhouse / filename))
        commands = []
        for operation, extra in (
            ("validate", ["--report", str(staged / "validation.json")]),
            ("export", ["--output", str(staged / "all-constraints.txt")]),
        ):
            command = [
                sys.executable,
                "-I",
                "-B",
                str(tool),
                operation,
                str(selection),
                "--wheelhouse",
                str(wheels),
                "--packages",
                PROVIDERS,
                *extra,
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            commands.append({"command": command, "returncode": result.returncode})
            (staged / f"{operation}.log").write_text(result.stdout + result.stderr)
            if result.returncode:
                raise ValueError(f"Canonical provider {operation} refused: {result.stderr}")
        lines = (staged / "all-constraints.txt").read_text().splitlines()
        apollo = [line for line in lines if line.startswith("alphaapollo @ ")]
        if len(lines) != 6 or len(apollo) != 1 or "/.not-selected/" not in apollo[0]:
            raise ValueError("Expected one unselected Apollo sentinel and five providers")
        # The explicit source checkout replaces only its own absent constraint.
        selected = [line for line in lines if not line.startswith("alphaapollo @ ")]
        expected = set(PROVIDERS.split(","))
        if {line.split(" @ ", 1)[0] for line in selected} != expected:
            raise ValueError("Unexpected provider constraint selection")
        temporary_uri = wheels.resolve().as_uri()
        final_uri = (output / "wheels").as_uri()
        constraints = "\n".join(line.replace(temporary_uri, final_uri, 1) for line in selected)
        (staged / "constraints.txt").write_text(constraints + "\n")
        report = {
            "status": "validated_source_providers_not_approved_combination",
            "manifest_sha256": sha(raw),
            "validator_sha256": sha(source),
            "selected_packages": sorted(expected),
            "unselected_package": "alphaapollo",
            "unselected_apollo_sentinel": apollo[0],
            "candidate_status": manifest["status"],
            "commands": commands,
            "installation_executed": False,
            "scope": "Five exact candidate providers for an explicitly selected source checkout. "
            "No registry retrieval, combination approval, or current Apollo wheel claim.",
        }
        (staged / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        # Reserve this exact destination; never nest into a concurrently created directory.
        output.mkdir()
        try:
            staged.rename(output)
        except OSError:
            with suppress(OSError):
                output.rmdir()  # Only our still-empty reservation can be removed.
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", required=True, type=Path)
    parser.add_argument("--validator", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = prepare(args.wheelhouse, args.validator, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Source providers refused: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Independent diagnostic worker. Never consumes the official evaluation queue."""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def publish(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("x") as f:
        json.dump(data, f)
    temp.replace(path)


def process(path, queue, config):
    request = json.loads(path.read_text())
    identifier = path.stem
    if len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier):
        raise ValueError("Invalid profiling job filename")
    source = request["harness_source"]
    if (
        request["id"] != identifier
        or hashlib.sha256(source.encode()).hexdigest() != request["sha256"]
    ):
        raise ValueError("Profiling source identity mismatch")
    if len(source.encode()) > 1024 * 1024:
        raise ValueError("Oversized profiling harness")
    root = Path(config["report_root"])
    folder = root / identifier
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "harness.py").write_text(source)
    (folder / "request.json").write_text(json.dumps(request))
    # An operator-owned real probe can fail closed before acquiring a GPU.
    # This is a preflight failure, never a fabricated candidate profile.
    if config.get("unavailable_evidence"):
        evidence = Path(config["unavailable_evidence"]).read_bytes()
        result = {
            "status": "profiling_unavailable",
            "stage": "operator_preflight",
            "reason": config["unavailable_reason"],
            "evidence_sha256": hashlib.sha256(evidence).hexdigest(),
        }
        (folder / "result.json").write_text(json.dumps(result))
    else:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("ncu_launcher.py")),
                "--config",
                config["launcher_config"],
                str(folder),
            ],
            check=True,
        )
        result = json.loads((folder / "result.json").read_text())
    summary = folder / "summary.txt"
    analysis = folder / "analysis.json"
    summary_text = ""
    if summary.is_file():
        with summary.open(encoding="utf-8", errors="replace") as stream:
            summary_text = stream.read(24000)
    publish(
        queue / "outbox" / path.name,
        {
            "id": identifier,
            "sha256": request["sha256"],
            "result": result,
            "summary": summary_text,
            "analysis": json.loads(analysis.read_text()) if analysis.is_file() else None,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    queue = Path(config["queue"])
    with (queue / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (queue / "STOP").exists():
            for path in sorted((queue / "inbox").glob("*.json")):
                if (queue / "STOP").exists():
                    break
                if not (queue / "outbox" / path.name).exists():
                    process(path, queue, config)
            if not (queue / "STOP").exists():
                time.sleep(1)


if __name__ == "__main__":
    main()

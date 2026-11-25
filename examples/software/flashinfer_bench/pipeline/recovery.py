"""Explicit, evidence-preserving same-round recovery; never retry a scored result."""

import argparse
import fcntl
import json
import os
from pathlib import Path


def prepare_retry(root, number, phase, reason):
    if not reason.strip() or phase not in ("generation", "scoring") or number < 1:
        raise ValueError("Specify round, phase, and diagnosed infrastructure reason")
    root = Path(root)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = root / "rounds" / f"round-{number:02d}"
        if (folder / "result.json").exists():
            raise ValueError("Never retry a consumed round")
        if phase == "generation":
            exit_record = json.loads((folder / "generation-exit.json").read_text())
            response = (
                json.loads((folder / "response.json").read_text())
                if (folder / "response.json").exists()
                else {}
            )
            if exit_record["code"] == 0 and response.get("finish_reason") in ("stop", "length"):
                raise ValueError("Completed generation must not be resampled")
            if (folder / "queue-request.json").exists():
                raise ValueError("Already submitted for scoring")
            names = [
                "generation-start.json",
                "generation-exit.json",
                "generation.log",
                "response.json",
                "candidate.py",
                "candidate-identity.json",
                "effective-config.json",
            ]
        else:
            answer = json.loads((folder / "queue-response.json").read_text())
            if answer.get("status") != "blocked":
                raise ValueError("Only blocked scorer infrastructure can retry")
            names = ["queue-request.json", "queue-response.json"]
        retry_file = folder / "retry.json"
        state = json.loads(retry_file.read_text()) if retry_file.exists() else {}
        attempt = state.get(phase, 0) + 1
        archive = folder / "recovery" / f"{phase}-{attempt:03d}"
        archive.mkdir(parents=True, exist_ok=False)
        (archive / "reason.json").write_text(
            json.dumps({"reason": reason, "phase": phase, "round": number})
        )
        for name in names:
            if (folder / name).exists():
                os.rename(folder / name, archive / name)
        state[phase] = attempt
        temporary = folder / "retry.tmp"
        temporary.write_text(json.dumps(state))
        os.replace(temporary, retry_file)
        return archive


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("round", type=int)
    p.add_argument("phase", choices=["generation", "scoring"])
    p.add_argument("--reason", required=True)
    a = p.parse_args()
    print(prepare_retry(a.root, a.round, a.phase, a.reason))

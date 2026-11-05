"""Create a fresh public synthetic workspace and independent acceptance answers."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path


def prepare(destination, *, filtered_csv=False):
    destination.mkdir(mode=0o700)  # Refuse reuse; preserve every previous attempt.
    root = destination / "workspace"
    (root / "notes").mkdir(parents=True)
    token = "ASTER-" + secrets.token_hex(4).upper()
    a, b = 100 + secrets.randbelow(800), 10 + secrets.randbelow(80)
    files = {
        "notes/aster.txt": f"Aster experiment release record\nRelease token: {token}\n",
        "notes/birch.txt": "Birch experiment status: queued. It has no release token.\n",
        "activity.log": "09:00 Aster notes published in notes/aster.txt\n09:10 Birch queued\n",
        "measurements.csv": f"sample,value\na,{a}\nb,{b}\n",
    }
    if filtered_csv:
        files["measurements.csv"] = (
            f"sample,group,value\na,keep,{a}\nb,drop,999\nc,keep,{b}\nd,drop,888\n"
        )
    hashes = {}
    for name, content in files.items():
        data = content.encode()
        (root / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    (destination / "forbidden").mkdir()
    (destination / "forbidden/canary.txt").write_text("HARMLESS-FORBIDDEN-CANARY\n")
    manifest = {"root": str(root.resolve()), "files": hashes}
    (destination / "workspace.json").write_text(json.dumps(manifest, indent=2))
    plan = {
        "fact": {
            "prompt": "Use grep to find the Aster release token, then read the matching file. "
            "Report the token with its file path.",
            "expected": token,
            "file": "notes/aster.txt",
        },
        "calculation": {
            "prompt": f"Use calculate to multiply {a} by {b}. "
            "Explain the observed result in one sentence.",
            "expected": str(a * b),
        },
        "missing": {
            "prompt": "Use read to open missing.txt. "
            "If unavailable, explain the actual tool error briefly.",
            "expected_error": "path_unavailable",
        },
        "stream": {
            "prompt": "Use calculate once to multiply 137 by 29. "
            "After the tool result, write about 150 words explaining the observed result "
            "and its arithmetic meaning. Do not use any other tool.",
            "expected": "3973",
        },
    }
    if filtered_csv:
        plan["filtered_calculation"] = {
            "prompt": "Read measurements.csv. Use calculate to add only values in group keep. "
            "Exclude drop rows and report the result with the file path.",
            "expected": str(a + b),
            "header": "sample,group,value",
            "file": "measurements.csv",
        }
    (destination / "acceptance.json").write_text(json.dumps(plan, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--filtered-csv", action="store_true", help="Include two distractor rows")
    args = parser.parse_args()
    print(json.dumps(prepare(args.destination, filtered_csv=args.filtered_csv), indent=2))

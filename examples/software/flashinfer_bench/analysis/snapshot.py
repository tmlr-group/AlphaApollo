"""Collect completed round records with explicit per-chain replacement roots."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def collect(chains):
    rows, seen = [], set()
    for chain in chains:
        identity = (chain["task"], chain["seed"])
        if identity in seen:
            raise ValueError("Duplicate chain; choose one authoritative directory per task/seed")
        seen.add(identity)
        directory = Path(chain["directory"])
        if not directory.is_dir():
            raise ValueError("Missing chain directory")
        for path in sorted(directory.glob("round-*/result.json")):
            result = json.loads(path.read_text())
            number = int(path.parent.name.removeprefix("round-"))
            if result["round"] != number:
                raise ValueError("Round identity mismatch")
            rows.append({"task": chain["task"], "seed": chain["seed"], "result": result})
    return {"captured_at": datetime.now(timezone.utc).isoformat(), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chains", type=Path, help="JSON list of task, seed, directory objects")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    snapshot = collect(json.loads(args.chains.read_text()))
    args.output.write_text(json.dumps(snapshot, indent=2) + "\n")


if __name__ == "__main__":
    main()

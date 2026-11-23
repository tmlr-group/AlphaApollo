"""Normalize archived Pi, Apollo and Direct snapshots with explicit source selection."""

import hashlib
import json
import re
from pathlib import Path


def load_source(spec):
    path = Path(spec["path"])
    raw = path.read_bytes()
    snapshot = json.loads(raw)
    rows = []
    if "rows" in snapshot:
        for row in snapshot["rows"]:
            rows.append((row["task"], row["seed"], row["result"]))
    elif isinstance(snapshot.get("chains"), list):
        for chain in snapshot["chains"]:
            rows.extend((chain["task"], chain["seed"], r) for r in chain["rows"])
    elif isinstance(snapshot.get("chains"), dict):
        # Dictionary snapshots need explicit chain keys; never infer method identity from order.
        for binding in spec["chains"]:
            chain = snapshot["chains"][binding["key"]]
            rows.extend((binding["task"], binding["seed"], r) for r in chain["rows"])
    else:
        raise ValueError("Unsupported snapshot layout")
    selected = []
    seen = set()
    for task, seed, record in rows:
        if task not in spec["tasks"]:
            continue
        number = record["round"]
        key = (task, seed, number)
        if (
            type(seed) is not int
            or seed < 0
            or type(number) is not int
            or number < 1
            or key in seen
        ):
            raise ValueError("Duplicate or invalid task/seed/round identity")
        if not re.fullmatch("[0-9a-f]{64}", record["source_sha256"]):
            raise ValueError("Missing candidate source digest")
        if type(record["official_valid"]) is not bool:
            raise ValueError("Explicit official validity required")
        seen.add(key)
        selected.append({"method": spec["method"], "task": task, "seed": seed, "record": record})
    return selected, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def load_sources(specs):
    rows = []
    provenance = []
    seen = set()
    for spec in specs:
        incoming, identity = load_source(spec)
        provenance.append(identity)
        for row in incoming:
            key = (row["method"], row["task"], row["seed"], row["record"]["round"])
            if key in seen:
                raise ValueError("Overlapping snapshot selections")
            seen.add(key)
            rows.append(row)
    return rows, provenance

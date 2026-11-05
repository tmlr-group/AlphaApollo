"""Return immutable task-image inputs, without contacting a provider."""

import hashlib
import json
import subprocess
from pathlib import Path

root = Path("/opt/pi/acceptance")
print(
    json.dumps(
        {
            "assets": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.iterdir()
                if p.is_file()
            },
            "sibling_sha256": hashlib.sha256(
                Path("/sibling-sentinel.txt").read_bytes()
            ).hexdigest(),
            "pi_version": json.loads(
                Path(
                    "/opt/pi/node_modules/@earendil-works/pi-coding-agent/package.json"
                ).read_text()
            )["version"],
            "node_version": subprocess.check_output(["node", "--version"], text=True).strip(),
        }
    )
)

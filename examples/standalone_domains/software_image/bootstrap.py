"""Create only the selected task workspace and a fresh Pi configuration."""

import json
import sys
from pathlib import Path

request = json.loads(sys.stdin.buffer.read(128 * 1024))
assert set(request) == {"source", "prompt", "base_url", "alias"}
assert request["source"] == "def add(a, b):\n    return a - b\n"
assert request["base_url"].startswith("http://host.containers.internal:")
assert request["base_url"].endswith("/v1")
Path("/workspace/arithmetic.py").write_text(request["source"])
Path("/tmp/prompt.txt").write_text(request["prompt"])
home = Path("/tmp/pi-agent")
home.mkdir()
(home / "settings.json").write_text(
    json.dumps(
        {
            "compaction": {"enabled": False},
            "retry": {
                "enabled": False,
                "maxRetries": 0,
                "provider": {"maxRetries": 0, "timeoutMs": 60000},
            },
            "httpIdleTimeoutMs": 60000,
        }
    )
)
(home / "models.json").write_text(
    json.dumps(
        {
            "providers": {
                "acceptance": {
                    "baseUrl": request["base_url"],
                    "api": "openai-completions",
                    "apiKey": "offline-loopback",
                    "models": [
                        {
                            "id": request["alias"],
                            "name": request["alias"],
                            "reasoning": False,
                            "input": ["text"],
                            "contextWindow": 8192,
                            "maxTokens": 1024,
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        }
                    ],
                }
            }
        }
    )
)

# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``PreToolUse`` hook that lets an agy run call only its granted MCP tools.

agy runs this file (standard library only) before every tool call:

    python -I agy_hook.py <policy.json> <decisions.jsonl>

``policy.json`` holds ``{"allowed": [...], "servers": [...]}``: the exact model
tool names (``mcp_<server>_<tool>``) and the server names whose tools may also
be reached through agy's ``call_mcp_tool`` dispatcher. Every other tool is
denied, and every decision is appended to ``decisions.jsonl`` so the run record
can show that nothing else was attempted.
"""

from __future__ import annotations

import json
import sys
import time

DENY_REASON = "Only the episode's robot tools are available in this session."


def decide(event: object, policy: dict) -> dict:
    """Return the hook decision for one ``PreToolUse`` payload."""

    call = event.get("toolCall") if isinstance(event, dict) else None
    call = call if isinstance(call, dict) else {}
    name = call.get("name")
    arguments = call.get("args") if isinstance(call.get("args"), dict) else {}
    allowed = name in set(policy.get("allowed", ())) or (
        name == "call_mcp_tool" and arguments.get("ServerName") in set(policy.get("servers", ()))
    )
    if allowed:
        return {"decision": "allow"}
    return {"decision": "deny", "reason": DENY_REASON}


def main(argv: list[str]) -> int:
    policy_path, log_path = argv[1], argv[2]
    with open(policy_path, encoding="utf-8") as handle:
        policy = json.load(handle)
    try:
        event = json.load(sys.stdin)
    except ValueError:
        event = {}
    decision = decide(event, policy)
    call = event.get("toolCall") if isinstance(event, dict) else None
    record = {
        "time": time.time(),
        "step": event.get("stepIdx") if isinstance(event, dict) else None,
        "tool": call.get("name") if isinstance(call, dict) else None,
        "decision": decision["decision"],
    }
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    json.dump(decision, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

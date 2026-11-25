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

``policy.json`` holds ``{"allowed": [...], "servers": [...], "media_root": ...}``:
the exact model tool names (``mcp_<server>_<tool>``), the server names whose
tools may also be reached through agy's ``call_mcp_tool`` dispatcher, and agy's
conversation directory root. agy saves large MCP images as files there instead
of attaching them, so a file read is allowed only for an image agy saved in this
conversation (``<media_root>/<conversation>/.system_generated/steps/*/media_*``).
Every other tool is denied, and every decision is appended to
``decisions.jsonl`` so the run record shows what was attempted.
"""

from __future__ import annotations

import json
import os
import sys
import time

DENY_REASON = "Only the episode's robot tools are available in this session."
MEDIA_READ_TOOLS = ("view_file", "read_file")


def is_media_read(name: object, arguments: dict, event: dict, policy: dict) -> bool:
    """Whether a file read targets an image agy saved in this conversation."""

    root = policy.get("media_root")
    conversation = event.get("conversationId")
    if (
        name not in MEDIA_READ_TOOLS
        or not isinstance(root, str)
        or not root
        or "\x00" in root
        or not isinstance(conversation, str)
    ):
        return False
    if (
        not conversation
        or "/" in conversation
        or os.sep in conversation
        or "\x00" in conversation
        or conversation in {".", ".."}
    ):
        return False
    paths = [
        arguments[key]
        for key in ("AbsolutePath", "Path")
        if key in arguments and arguments[key] is not None
    ]
    if not paths or any(not isinstance(raw, str) or not raw or "\x00" in raw for raw in paths):
        return False
    base = os.path.join(os.path.realpath(root), conversation, ".system_generated", "steps") + os.sep
    for raw in paths:
        path = os.path.realpath(raw)
        if not (path.startswith(base) and os.path.basename(path).startswith("media_")):
            return False
    return True


def _is_allowed_mcp_dispatch(arguments: dict, policy: dict) -> bool:
    """Whether a ``call_mcp_tool`` invocation targets an allowed server and tool."""

    server = arguments.get("ServerName")
    if server not in set(policy.get("servers", ())):
        return False
    tool = arguments.get("ToolName")
    if tool is None:
        return True
    return isinstance(tool, str) and f"mcp_{server}_{tool}" in set(policy.get("allowed", ()))


def decide(event: object, policy: dict) -> dict:
    """Return the hook decision for one ``PreToolUse`` payload."""

    call = event.get("toolCall") if isinstance(event, dict) else None
    call = call if isinstance(call, dict) else {}
    name = call.get("name")
    arguments = call.get("args") if isinstance(call.get("args"), dict) else {}
    event = event if isinstance(event, dict) else {}
    allowed = (
        name in set(policy.get("allowed", ()))
        or (name == "call_mcp_tool" and _is_allowed_mcp_dispatch(arguments, policy))
        or is_media_read(name, arguments, event, policy)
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

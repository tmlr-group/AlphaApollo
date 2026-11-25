"""Export an opt-in Gene Discovery Pi audit as a Diana saved run."""

from __future__ import annotations

import filecmp
import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class GeneDiscoveryPiAuditConfig:
    enabled: bool = False
    directory: Path | None = None
    diana_results_dir: Path | None = None

    @classmethod
    def from_mapping(cls, value: object, source: Path) -> GeneDiscoveryPiAuditConfig:
        if not isinstance(value, dict) or set(value) - {
            "enabled",
            "directory",
            "diana_results_dir",
        }:
            raise ValueError("runtime.audit accepts enabled, directory and diana_results_dir")
        enabled = value.get("enabled", False)
        if type(enabled) is not bool:
            raise ValueError("runtime.audit.enabled must be a boolean")

        def resolve(name: str) -> Path | None:
            raw = value.get(name)
            if raw is None:
                return None
            if not enabled or not isinstance(raw, str) or not raw.strip():
                raise ValueError(
                    f"runtime.audit.{name} requires enabled audit and a non-empty path"
                )
            return (source.parent / Path(raw).expanduser()).resolve()

        return cls(enabled, resolve("directory"), resolve("diana_results_dir"))

    def to_mapping(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "directory": str(self.directory) if self.directory is not None else None,
            "diana_results_dir": str(self.diana_results_dir)
            if self.diana_results_dir is not None
            else None,
        }

    def start(self, run_dir: Path) -> Path | None:
        if not self.enabled:
            return None
        root = self.directory or (run_dir / "pi-audit")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Pi audit requires an owned directory with mode 0700")
        return Path(tempfile.mkdtemp(prefix="gene-discovery-", dir=root.resolve()))


_EVIDENCE_LIMIT = 64 * 1024**2
_COMPLETION_FILE = "completed-run.json"


def _json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()


def _private_write(path: Path, value: bytes) -> None:
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(value)


def _source(path: str, data: bytes, pointer: str = "") -> dict[str, Any]:
    return {
        "path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "pointer": path + "#" + pointer,
    }


def _usage(message: dict) -> dict[str, Any] | None:
    usage = message.get("usage") or {}
    counts = [
        usage.get(key) for key in ("input", "cacheRead", "cacheWrite", "output", "totalTokens")
    ]
    if any(type(count) is not int or count < 0 for count in counts):
        return None
    token_input, cache_read, cache_write, completion, total = counts
    # Pi initializes unknown provider usage to all zeros.
    if not total or token_input + cache_read + cache_write + completion != total:
        return None
    return {
        "prompt_tokens": token_input + cache_read + cache_write,
        "completion_tokens": completion,
        "total_tokens": total,
        "prompt_tokens_details": {"cached_tokens": cache_read},
        "cache_write_tokens": cache_write,
    }


def _assistant(message: dict) -> dict:
    content = message["content"]
    row = {
        "role": "assistant",
        "content": "\n".join(block["text"] for block in content if block["type"] == "text"),
    }
    thinking = [block.get("thinking") for block in content if block["type"] == "thinking"]
    reasoning = "\n".join(text for text in thinking if isinstance(text, str))
    if reasoning:
        row["reasoning"] = reasoning
    calls = [block for block in content if block["type"] == "toolCall"]
    if calls:
        row["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for call in calls
        ]
    return row


def export_diana_attempt(session: Path, destination: Path) -> dict:
    """Write one attempt’s provider evidence and return its Diana record."""
    task = json.loads((session / "task.json").read_bytes())
    with (session / "events.jsonl").open("rb") as stream:
        audit = stream.read(_EVIDENCE_LIMIT + 1)
    if len(audit) > _EVIDENCE_LIMIT:
        raise ValueError("Pi audit exceeds 64 MiB; original remains in the audit directory")

    attempt = task["pi_run_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", attempt):
        raise ValueError("Invalid Pi run identity")
    base = destination / attempt
    base.mkdir(mode=0o700)
    _private_write(base / "pi-events.jsonl", audit)
    audit_path = f"{attempt}/pi-events.jsonl"
    audit_source = _source(audit_path, audit)
    payload_messages, requests, replies, messages, exchanges = {}, {}, set(), [], []
    gaps = []
    tool_returns = set()
    compaction_count = 0
    compaction_reason = None
    for number, line in enumerate(audit.splitlines(), 1):
        event = json.loads(line)
        kind, request_id = event.get("type"), event.get("requestId")
        event_source = {**audit_source, "pointer": f"{audit_path}#line={number}"}
        if kind == "provider_message":
            reference = event["sha256"]
            if reference in payload_messages:
                raise ValueError(f"Pi audit message is recorded more than once at line {number}")
            payload_messages[reference] = event["value"]
        elif kind == "provider_request":
            if type(request_id) is not int or request_id in requests:
                raise ValueError("Pi audit request identity is missing or duplicated")
            origin = {**event_source, "request_kind": event["kind"], "request_id": request_id}
            if event["kind"] == "compaction" and compaction_reason is not None:
                origin["compaction_reason"] = compaction_reason
            payload = event["payload"]
            if event.get("payload_encoding") == "message-sha256-v1":
                try:
                    decoded = [payload_messages[ref["sha256"]] for ref in payload["messages"]]
                except KeyError as exc:
                    raise ValueError(
                        f"Pi audit request {request_id} references an unrecorded message"
                    ) from exc
                payload = {**payload, "messages": decoded}
            requests[request_id] = event["kind"], origin, payload
        elif kind in {"message_end", "compaction_response"} and request_id is not None:
            if type(request_id) is not int or request_id not in requests:
                raise ValueError("Pi audit response references an unrecorded request")
            request_kind, origin, payload = requests[request_id]
            expected = "compaction_response" if request_kind == "compaction" else "message_end"
            if request_id in replies or kind != expected or event["message"]["role"] != "assistant":
                raise ValueError("Pi audit response has inconsistent request identity")
            replies.add(request_id)
            reply = event["message"]
            exchanges.append(
                {
                    "message_index": len(messages),
                    "request": payload,
                    "usage": _usage(reply),
                    "request_source": origin,
                    "response_source": {
                        **event_source,
                        "request_kind": request_kind,
                        "request_id": request_id,
                        "stop_reason": reply["stopReason"],
                    },
                }
            )
            messages.append(_assistant(reply))
        elif kind == "tool_result" or (
            kind == "message_end" and event["message"]["role"] == "toolResult"
        ):
            # The result hook sees the tool output before Pi's message projection.
            tool = event if kind == "tool_result" else event["message"]
            call_id = tool["toolCallId"]
            if call_id not in tool_returns:
                tool_returns.add(call_id)
                blocks = tool["content"]
                content = [block["text"] for block in blocks if block["type"] == "text"]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": "\n".join(content) if len(content) == len(blocks) else blocks,
                    }
                )
        elif kind == "session_before_compact":
            compaction_reason = event.get("reason")
        elif kind == "session_compact":
            compaction_count += 1
            compaction_reason = None

    if missing := sorted(requests.keys() - replies):
        gaps.append(f"Pi requests without recorded responses: {missing}")
    if not exchanges:
        gaps.append("No paired Pi provider exchanges")
    identity = {
        "task_id": task["task_id"],
        "sample_index": 0,
        "attempt_id": attempt,
        "execution_id": attempt,
    }
    native = _json(messages)
    _private_write(base / "messages.json", native)
    trace = {
        "schema_version": 1,
        "saved_provider_trace": {
            "schema_version": 1,
            "domain": "bio",
            "identity": identity,
            "source": _source(f"{attempt}/messages.json", native),
            "messages": messages,
            "exchanges": exchanges,
            "gaps": gaps,
        },
    }
    encoded = _json(trace)
    if len(encoded) > _EVIDENCE_LIMIT:
        raise ValueError("Diana evidence exceeds 64 MiB; original remains in the audit directory")
    _private_write(base / "workflow.json", encoded)
    return {
        **identity,
        "agent_name": "apollo_bio_pi",
        "score_status": "unavailable",
        "metadata": {
            "execution_id": attempt,
            "logical_provider_request_count": len(requests),
            "compact_count": compaction_count,
        },
        "artifact_manifest": {"files": {"workflow_evidence": f"{attempt}/workflow.json"}},
    }


def export_diana_run(audit: Path, results_dir: Path) -> Path | None:
    """Install artifacts before publishing the run JSONL that makes them discoverable."""
    sessions = sorted(audit.glob("pi-*"))
    if not sessions:
        return None
    return publish_diana_run(
        audit.name,
        results_dir,
        lambda artifacts: [export_diana_attempt(session, artifacts) for session in sessions],
    )


def record_audit_completion(audit: Path, result: Path) -> None:
    """Mark the audit after Gene Discovery has returned its completed result."""
    _private_write(audit / _COMPLETION_FILE, _json({"result": str(result.resolve())}))


def export_completed_diana_run(audit: Path, results_dir: Path) -> Path:
    """Export an existing completed run without starting an agent or STATE."""
    if not (audit / _COMPLETION_FILE).is_file():
        raise ValueError(f"Pi audit has no Gene Discovery completion record: {audit}")
    exported = export_diana_run(audit, results_dir)
    if exported is None:
        raise ValueError(f"Pi audit has no recorded sessions to export: {audit}")
    return exported


def _same_artifact_tree(staged: Path, installed: Path) -> bool:
    if installed.is_symlink() or not installed.is_dir():
        return False
    paths = {path.relative_to(staged) for path in staged.rglob("*")}
    if paths != {path.relative_to(installed) for path in installed.rglob("*")}:
        return False
    for path in sorted(paths):
        source, target = staged / path, installed / path
        if target.is_symlink():
            return False
        if source.is_dir():
            if not target.is_dir():
                return False
        elif not target.is_file() or not filecmp.cmp(source, target, shallow=False):
            return False
    return True


def publish_diana_run(
    run_id: str, results_dir: Path, build_records: Callable[[Path], list[dict]]
) -> Path:
    """Stage artifacts and publish the JSONL discoverable by Diana Research."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Invalid Diana run identity")
    results_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    run_dir = results_dir / run_id
    result = run_dir.with_suffix(".jsonl")
    if result.exists() or result.is_symlink():
        raise FileExistsError(f"Diana run already exists: {run_id}")
    with tempfile.TemporaryDirectory(prefix=".pi-export-", dir=results_dir) as staging:
        stage = Path(staging)
        artifacts = stage / "run" / "artifacts"
        artifacts.parent.mkdir(mode=0o700)
        artifacts.mkdir(mode=0o700)
        rows = build_records(artifacts)
        pending = stage / "records.jsonl"
        _private_write(pending, b"".join(_json(row) + b"\n" for row in rows))
        if run_dir.exists() or run_dir.is_symlink():
            # A previous attempt may have installed the artifacts before publishing the index.
            if not _same_artifact_tree(artifacts.parent, run_dir):
                raise FileExistsError(f"Diana run has different artifacts: {run_id}")
        else:
            artifacts.parent.rename(run_dir)
        os.link(pending, result)
    return result

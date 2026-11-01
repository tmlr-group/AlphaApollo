"""Shared execution, bounded network worker, and durable Web evidence."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from email.message import Message
from pathlib import Path
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.tools.base import (
    ExecutionContext,
    ToolError,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.common.execution.workspace import ArtifactStore

from ._http import checked_proxy, checked_url
from .web_fetch import WEB_FETCH_SPEC, page_text
from .web_search import API_KEY_NAMES, WEB_SEARCH_SPEC, search_request, search_results

WEB_TOOL_SPECS = (WEB_SEARCH_SPEC, WEB_FETCH_SPEC)
WEB_TOOL_IDS = tuple(spec.tool_id for spec in WEB_TOOL_SPECS)
WEB_OBSERVATION_STREAM_BYTES = 64 * 1024
_CATALOG = ToolCatalog(WEB_TOOL_SPECS)
PROVIDER_ENV = "ALPHAAPOLLO_WEB_SEARCH_PROVIDER"
ARTIFACT_ENV = "ALPHAAPOLLO_WEB_ARTIFACT_DIR"
PROXY_ENV = "ALPHAAPOLLO_WEB_PROXY_URL"


def web_environment(tool_ids: Sequence[str]) -> dict[str, str]:
    """Validate deployment without I/O; forward only the selected provider's key."""
    selected = set(tool_ids).intersection(WEB_TOOL_IDS)
    if not selected:
        return {}
    directory = os.environ.get(ARTIFACT_ENV, "")
    if not directory.strip() or not Path(directory).is_absolute():
        raise ValueError(f"{ARTIFACT_ENV} must name an absolute evidence directory")
    result = {ARTIFACT_ENV: directory}
    proxy = os.environ.get(PROXY_ENV, "")
    if proxy:
        checked_proxy(proxy)
        result[PROXY_ENV] = proxy
    if "web_search" in selected:
        provider = os.environ.get(PROVIDER_ENV, "tavily")
        if provider not in API_KEY_NAMES:
            raise ValueError(f"{PROVIDER_ENV} must be serper, tavily, or exa")
        key_name = API_KEY_NAMES[provider]
        key = os.environ.get(key_name, "")
        if not key.strip() or any(ord(c) < 32 or ord(c) == 127 for c in key):
            raise ValueError(f"{key_name} must contain a valid API key")
        result.update({PROVIDER_ENV: provider, key_name: key})
    return result


class WebToolExecutor:
    def __init__(
        self,
        *,
        artifact_dir: Path,
        provider: str = "tavily",
        api_key: str = "",
        proxy_url: str = "",
    ) -> None:
        if provider not in API_KEY_NAMES:
            raise ValueError("unsupported web search provider")
        self._artifact_dir = Path(artifact_dir)
        self._provider = provider
        self._api_key = api_key
        if proxy_url:
            checked_proxy(proxy_url)
        self._proxy_url = proxy_url
        self._closed = False

    @property
    def catalog(self) -> ToolCatalog:
        return _CATALOG

    @classmethod
    def from_environment(cls, tool_ids: Sequence[str]) -> WebToolExecutor:
        config = web_environment(tool_ids)
        provider = config.get(PROVIDER_ENV, "tavily")
        return cls(
            artifact_dir=Path(config[ARTIFACT_ENV]),
            provider=provider,
            api_key=config.get(API_KEY_NAMES[provider], ""),
            proxy_url=config.get(PROXY_ENV, ""),
        )

    def close(self) -> None:
        self._closed = True

    def _request(self, wire: dict[str, Any], timeout: float) -> dict[str, Any]:
        # Pass credentials over stdin, never argv, stderr or the model observation.
        worker = Path(__file__).with_name("_http.py")
        result = subprocess.run(
            [sys.executable, "-I", str(worker)],
            input=json.dumps({**wire, "proxy_url": self._proxy_url, "timeout_s": timeout}),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
            env={key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ},
        )
        if result.returncode:
            return {"error": "network_worker_failed"}
        return json.loads(result.stdout)

    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        def failed(code: str, *, exit_code: int = 1, status: int | None = None) -> ToolResponse:
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stderr=json.dumps({"error": code, "http_status": status}),
                exit_code=exit_code,
            )

        if self._closed:
            return failed("executor_closed")
        if isinstance(self.catalog.resolve(request), ToolError):
            return failed("invalid_arguments")
        args = request.arguments
        timeout = min(context.effective_timeout_s() or 30.0, 30.0)
        started = time.monotonic()
        try:
            if request.tool_id == "web_search":
                query = args["query"].strip()
                if not query or len(query) > 2000:
                    return failed("invalid_query")
                if not self._api_key:
                    return failed("provider_unavailable")
                count = int(args.get("max_results", 5))
                wire = search_request(self._provider, self._api_key, query, count)
            else:
                checked_url(args["url"])
                wire = {"url": args["url"]}
            response = self._request(wire, timeout)
            if "error" in response:
                if response["error"] == "timeout":
                    return failed("timeout", exit_code=124)
                status = response.get("http_status")
                code = {
                    401: "authentication_failed",
                    403: "access_denied",
                    429: "rate_limited",
                    402: "quota_exhausted",
                    432: "quota_exhausted",
                    433: "quota_exhausted",
                }.get(status, response["error"])
                return failed(code, status=status)
            raw = base64.b64decode(response["body_base64"], validate=True)
            retrieved_at = datetime.now(timezone.utc).isoformat()
            if request.tool_id == "web_search":
                results = search_results(self._provider, json.loads(raw), count)
                output = {"provider": self._provider, "query": query, "results": results}
                evidence = {
                    "provider": self._provider,
                    "query": query,
                    "response": json.loads(raw),
                    "retrieved_at": retrieved_at,
                }
            else:
                header = Message()
                header["content-type"] = response["content_type"]
                if header.get_content_type() == "application/pdf":
                    remaining = timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        return failed("timeout", exit_code=124)
                    parsed = subprocess.run(
                        [sys.executable, "-I", str(Path(__file__).with_name("_pdf.py"))],
                        input=raw,
                        env={
                            key: os.environ[key]
                            for key in ("SYSTEMROOT", "WINDIR")
                            if key in os.environ
                        },
                        capture_output=True,
                        timeout=remaining,
                        check=False,
                    )
                    if parsed.returncode:
                        return failed("pdf_parser_failed")
                    document = json.loads(parsed.stdout)
                    if "error" in document:
                        return failed(document["error"])
                    text = document["text"]
                else:
                    text = raw.decode(header.get_content_charset() or "utf-8", errors="replace")
                    text = page_text(text, response["content_type"])
                start, length = int(args.get("start_char", 0)), int(args.get("max_chars", 6000))
                output = {
                    "url": response["url"],
                    "requested_url": args["url"],
                    "text": text[start : start + length],
                    "start_char": start,
                    "end_char": min(start + length, len(text)),
                    "total_chars": len(text),
                    "truncated": start > 0 or start + length < len(text),
                    "content_sha256": hashlib.sha256(raw).hexdigest(),
                }
                if start > len(text):
                    return failed("offset_out_of_range")
                evidence = {
                    "requested_url": args["url"],
                    "url": response["url"],
                    "content_type": response["content_type"],
                    "text": text,
                    "body_base64": response["body_base64"],
                    "retrieved_at": retrieved_at,
                }
            # Evidence contains source data only, never request headers or credentials.
            store = ArtifactStore(self._artifact_dir)
            artifact = store.put(
                json.dumps(evidence, ensure_ascii=False).encode(),
                type_="application/vnd.alphaapollo.web-evidence+json",
                created_by=request.tool_id,
                contamination_flags=["untrusted_web_content"],
            )
            ref = ArtifactRef(
                id=artifact.id,
                hash=artifact.hash,
                type=artifact.type,
                location=str(store.root / artifact.content_ref),
                created_by=request.tool_id,
            )
            output.update(evidence_artifact_id=ref.id, retrieved_at=retrieved_at)
            stdout = json.dumps(output, ensure_ascii=False)
            if len(stdout.encode("utf-8")) > WEB_OBSERVATION_STREAM_BYTES:
                return failed("observation_too_large")
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=stdout,
                artifacts=(ref,),
                stdout_format="json",
            )
        except subprocess.TimeoutExpired:
            return failed("timeout", exit_code=124)
        except ValueError as exc:
            code = str(exc)
            return failed(
                code
                if code
                in {
                    "invalid_url",
                    "unsupported_port",
                    "unsupported_content_type",
                }
                else "invalid_response"
            )
        except (KeyError, TypeError, LookupError):
            return failed("invalid_response")
        except OSError:
            return failed("execution_or_artifact_failure")

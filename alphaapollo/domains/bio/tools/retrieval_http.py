"""Bounded public HTTP retrieval with process-shared throttling and response cache."""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import io
import json
import random
import socket
import sqlite3
import ssl
import time
import zlib
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class RetrievalUnavailable(RuntimeError):
    """A provider failure, distinct from a successful query with no matches."""

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.details = details


class RetrievalHttpClient:
    def __init__(
        self,
        cache_dir: Path,
        *,
        timeout_s: float = 10,
        max_attempts: int = 3,
        cache_ttl_s: float = 86400,
        max_retry_delay_s: float = 30,
        opener: Callable = urlopen,
        mode: Literal["live", "replay"] = "live",
    ) -> None:
        self.directory = Path(cache_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "retrieval.sqlite3"
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.cache_ttl_s = cache_ttl_s
        self.max_retry_delay_s = max_retry_delay_s
        self.opener = opener
        if mode not in ("live", "replay"):
            raise ValueError("retrieval mode must be live or replay")
        self.mode = mode
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS throttles (source TEXT PRIMARY KEY, next REAL)")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            yield db

    def request(
        self,
        source: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
        requests_per_second: float = 1,
        refresh: bool = False,
        validate: Callable[[Any], None],
        response_format: Literal["json", "text"] = "json",
        not_found_is_empty: bool = False,
    ) -> dict[str, Any]:
        """Cache validated responses, including explicitly accepted no-match 404s."""
        encoded = json.dumps(body, sort_keys=True).encode() if body is not None else None
        address = url + ("?" + urlencode(params) if params else "")
        if response_format not in ("json", "text"):
            raise ValueError("response_format must be json or text")
        key = hashlib.sha256(
            address.encode()
            + (encoded or b"")
            + (b"\x00text" if response_format == "text" else b"")
        ).hexdigest()
        # A lock spans cache lookup and acquisition, preventing duplicate requests in MCP workers.
        lock_name = hashlib.sha256(source.encode()).hexdigest()[:16]
        with (self.directory / f"{lock_name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self._connect() as db:
                row = db.execute("SELECT value FROM responses WHERE key=?", (key,)).fetchone()
            if row and (not refresh or self.mode == "replay"):
                cached = json.loads(row[0])
                if self.mode == "replay" or time.time() - cached["retrieved_at"] < self.cache_ttl_s:
                    raw = cached.get("raw_response")
                    if (
                        raw is not None
                        and hashlib.sha256(raw.encode()).hexdigest() != cached["response_sha256"]
                    ):
                        raise RetrievalUnavailable("cache_digest_mismatch")
                    if raw is not None:
                        try:
                            if cached.get("http_status") == 404:
                                if not not_found_is_empty:
                                    raise RetrievalUnavailable("http_404")
                                decoded = []
                            else:
                                decoded = json.loads(raw) if response_format == "json" else raw
                        except ValueError as error:
                            raise RetrievalUnavailable("invalid_cached_response") from error
                        if decoded != cached["payload"]:
                            raise RetrievalUnavailable("cache_payload_mismatch")
                    self._validate(cached["payload"], validate)
                    return {**cached, "cache_hit": True, "attempts": 0}
            if self.mode == "replay":
                raise RetrievalUnavailable("replay_cache_miss")
            request = Request(
                address,
                data=encoded,
                headers={
                    "User-Agent": "AlphaApollo-Bio/1.0",
                    "Accept-Encoding": "gzip",
                    "Accept": "application/json" if response_format == "json" else "text/plain",
                    **({"Content-Type": "application/json"} if encoded else {}),
                },
            )
            for attempt in range(1, self.max_attempts + 1):
                self._wait(source, requests_per_second)
                stage = "connect"
                details = None
                try:
                    try:
                        response = self.opener(request, timeout=self.timeout_s)
                    except HTTPError as error:
                        if error.code != 404 or not not_found_is_empty:
                            raise
                        response = error
                    with response:
                        stage = "read"
                        status = getattr(response, "status", 200)
                        data = response.read(4 * 1024 * 1024 + 1)
                        if len(data) > 4 * 1024 * 1024:
                            raise RetrievalUnavailable("response_too_large")
                        wire_digest = hashlib.sha256(data).hexdigest()
                        # UniProt can gzip the export inside HTTP gzip; both layers are bounded.
                        for _ in range(2):
                            if not data.startswith(b"\x1f\x8b"):
                                break
                            try:
                                with gzip.GzipFile(fileobj=io.BytesIO(data)) as compressed:
                                    data = compressed.read(4 * 1024 * 1024 + 1)
                            except (OSError, EOFError, zlib.error) as error:
                                raise RetrievalUnavailable("invalid_compressed_response") from error
                            if len(data) > 4 * 1024 * 1024:
                                raise RetrievalUnavailable("response_too_large")
                        try:
                            raw = data.decode("utf-8")
                            payload = (
                                []
                                if status == 404 and not_found_is_empty
                                else json.loads(raw)
                                if response_format == "json"
                                else raw
                            )
                        except (ValueError, UnicodeError) as error:
                            raise RetrievalUnavailable("invalid_json_response") from error
                        self._validate(payload, validate)
                        result = {
                            "payload": payload,
                            "raw_response": raw,
                            "http_status": status,
                            "retrieved_at": time.time(),
                            "request_sha256": key,
                            "response_sha256": hashlib.sha256(data).hexdigest(),
                            "wire_response_sha256": wire_digest,
                            "release": response.headers.get("X-UniProt-Release"),
                            "last_modified": response.headers.get("Last-Modified"),
                        }
                    with self._connect() as db:
                        db.execute(
                            "INSERT OR REPLACE INTO responses VALUES (?, ?)",
                            (key, json.dumps(result, allow_nan=False)),
                        )
                    return {**result, "cache_hit": False, "attempts": attempt}
                except HTTPError as error:
                    error.close()
                    if error.code != 429 and not 500 <= error.code <= 599:
                        raise RetrievalUnavailable(f"http_{error.code}") from None
                    delay = self._retry_after(error.headers.get("Retry-After"))
                    code = f"http_{error.code}"
                except (URLError, TimeoutError, ConnectionError, OSError, HTTPException) as error:
                    delay = 0
                    code = "network_error"
                    reason = error.reason if isinstance(error, URLError) else error
                    kind = (
                        "timeout"
                        if isinstance(reason, TimeoutError)
                        else "dns_error"
                        if isinstance(reason, socket.gaierror)
                        else "tls_error"
                        if isinstance(reason, ssl.SSLError)
                        else "incomplete_response"
                        if isinstance(reason, HTTPException)
                        else "connection_error"
                    )
                    details = {"kind": kind, "stage": stage, "attempts": attempt}
                delay = max(delay, min(2 ** (attempt - 1), 8) + random.uniform(0, 0.25))
                self._defer(source, delay)
                if attempt == self.max_attempts or delay > self.max_retry_delay_s:
                    raise RetrievalUnavailable(code, details=details)
        raise AssertionError("unreachable retrieval state")

    def _wait(self, source: str, rate: float) -> None:
        with self._connect() as db:
            row = db.execute("SELECT next FROM throttles WHERE source=?", (source,)).fetchone()
        delay = max(0, row[0] - time.time()) if row else 0
        if delay > self.max_retry_delay_s:
            raise RetrievalUnavailable("provider_cooldown")
        if delay:
            time.sleep(delay)
        self._defer(source, 1 / rate)

    def _defer(self, source: str, delay: float) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO throttles VALUES (?, ?) ON CONFLICT(source) DO UPDATE "
                "SET next=MAX(next, excluded.next)",
                (source, time.time() + delay),
            )

    @staticmethod
    def _validate(payload: Any, validate: Callable[[Any], None]) -> None:
        try:
            json.dumps(payload, allow_nan=False)
            validate(payload)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise RetrievalUnavailable("invalid_provider_response") from error

    @staticmethod
    def _retry_after(value: str | None) -> float:
        try:
            return max(0, float(value))
        except (TypeError, ValueError):
            try:
                return max(
                    0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
                )
            except (TypeError, ValueError, OverflowError):
                return 0

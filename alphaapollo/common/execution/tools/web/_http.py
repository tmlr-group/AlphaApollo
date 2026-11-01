"""Credential-free public fetch and fixed-provider POST, in a deadline-owned child.

Each connection pins a validated public DNS address while TLS checks the original
hostname. Redirects are revalidated; authenticated POSTs never follow redirects.
The parent kills and reaps this single-process worker at the total deadline,
including DNS, TLS and slow reads. An explicit proxy owns destination DNS and
network access policy; ambient proxy environment variables are not used.
"""

from __future__ import annotations

import base64
import http.client
import ipaddress
import json
import math
import socket
import ssl
import sys
import time
from urllib.parse import quote, urljoin, urlsplit

MAX_BYTES = 2_000_000
DEFAULT_TIMEOUT_S = 30.0


def checked_proxy(url: str):
    parts = urlsplit(url)
    if (
        parts.scheme != "http"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
        or any(ord(c) <= 32 or ord(c) == 127 for c in url)
        or "\\" in url
    ):
        raise ValueError("invalid_proxy")
    if parts.port is None:
        raise ValueError("invalid_proxy")
    return parts


def check_proxy_target(host: str) -> None:
    # The proxy resolves hostnames; reject explicit local destinations here.
    if host.rstrip(".").lower() == "localhost" or host.rstrip(".").lower().endswith(
        (".localhost", ".local")
    ):
        raise ValueError("non_public_address")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return
    if not address.is_global or getattr(address, "ipv4_mapped", None) is not None:
        raise ValueError("non_public_address")


def checked_url(url: str):
    if not isinstance(url, str) or not url or len(url) > 8192:
        raise ValueError("invalid_url")
    if any(ord(c) <= 32 or ord(c) == 127 for c in url) or "\\" in url:
        raise ValueError("invalid_url")
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("invalid_url")
    if parts.port not in (None, 80, 443):
        raise ValueError("unsupported_port")
    return parts


def _public_addresses(host: str, port: int) -> list[tuple]:
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not addresses:
        raise ValueError("dns_failed")
    for _, _, _, _, address in addresses:
        ip = ipaddress.ip_address(address[0])
        if not ip.is_global or (getattr(ip, "ipv4_mapped", None) is not None):
            raise ValueError("non_public_address")
    return addresses


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("request deadline exceeded")
    return remaining


def _connect_public(host: str, port: int, *, tls: bool, deadline: float):
    addresses = _public_addresses(host, port)
    last_error = None
    for index, (family, kind, proto, _, address) in enumerate(addresses):
        sock = None
        # Reserve a share of the remaining deadline for every fallback address.
        attempt_deadline = time.monotonic() + _remaining(deadline) / (len(addresses) - index)
        try:
            sock = socket.socket(family, kind, proto)
            sock.settimeout(_remaining(attempt_deadline))
            sock.connect(address)
            if tls:
                sock.settimeout(_remaining(attempt_deadline))
                sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
            sock.settimeout(_remaining(deadline))
            return sock
        except OSError as exc:
            last_error = exc
            if sock is not None:
                sock.close()
    assert last_error is not None
    raise last_error


def request_bytes(request: dict) -> dict:
    timeout = request.get("timeout_s", DEFAULT_TIMEOUT_S)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("invalid_timeout")
    deadline = time.monotonic() + timeout
    url = request["url"]
    proxy = checked_proxy(request["proxy_url"]) if request.get("proxy_url") else None
    body = json.dumps(request["body"]).encode() if "body" in request else None
    headers = {"User-Agent": "AlphaApollo-Web/1", "Accept-Encoding": "identity"}
    headers.update(request.get("headers", {}))
    if body is not None:
        headers["Content-Type"] = "application/json"
    for _ in range(6):
        parts = checked_url(url)
        host = parts.hostname.encode("idna").decode("ascii")
        port = parts.port or (443 if parts.scheme == "https" else 80)
        sock = None
        if proxy:
            check_proxy_target(host)
            if parts.scheme == "https":
                connection = http.client.HTTPSConnection(
                    proxy.hostname, proxy.port, timeout=_remaining(deadline)
                )
                connection.set_tunnel(host, port)
            else:
                connection = http.client.HTTPConnection(
                    proxy.hostname, proxy.port, timeout=_remaining(deadline)
                )
        else:
            connection = http.client.HTTPConnection(host, port, timeout=_remaining(deadline))
        try:
            if not proxy:
                sock = _connect_public(host, port, tls=parts.scheme == "https", deadline=deadline)
                connection.sock = sock
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            target = quote(target, safe="/%?:=&+;,@!$'()*-._~")
            if proxy and parts.scheme == "http":
                authority = f"[{host}]" if ":" in host else host
                if parts.port is not None:
                    authority += f":{parts.port}"
                target = f"http://{authority}{target}"
            connection.request("POST" if body is not None else "GET", target, body, headers)
            response = connection.getresponse()
            if response.status in {301, 302, 303, 307, 308}:
                location = response.getheader("Location")
                if body is not None or not location:
                    raise ValueError("redirect_rejected")
                url = urljoin(url, location)
                continue
            if not 200 <= response.status < 300:
                return {"error": "http_error", "http_status": response.status}
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("unsupported_content_encoding")
            content = response.read(MAX_BYTES + 1)
            if len(content) > MAX_BYTES:
                raise ValueError("response_too_large")
            return {
                "url": url,
                "content_type": response.getheader("Content-Type", ""),
                "body_base64": base64.b64encode(content).decode("ascii"),
            }
        finally:
            connection.close()
            if sock is not None:
                sock.close()
    raise ValueError("too_many_redirects")


def main() -> None:
    try:
        result = request_bytes(json.load(sys.stdin))
    except ValueError as exc:
        # Only our fixed codes, never URLs, headers or provider error bodies.
        code = str(exc)
        safe = {
            "invalid_url",
            "invalid_proxy",
            "invalid_timeout",
            "unsupported_port",
            "dns_failed",
            "non_public_address",
            "redirect_rejected",
            "unsupported_content_encoding",
            "response_too_large",
            "too_many_redirects",
        }
        result = {"error": code if code in safe else "invalid_response"}
    except TimeoutError:
        result = {"error": "timeout"}
    except (OSError, http.client.HTTPException):
        result = {"error": "network_error"}
    print(json.dumps(result))


if __name__ == "__main__":
    main()

"""Explicit HTTP proxy transport tests."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from alphaapollo.common.execution.tools.web import _http


@pytest.mark.parametrize(
    "url",
    [
        "socks5://localhost:7897",
        "http://user:pass@localhost:7897",
        "http://localhost:7897/path",
        "http://localhost",
    ],
)
def test_invalid_proxy(url):
    with pytest.raises(ValueError):
        _http.checked_proxy(url)


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "::1", "10.0.0.1", "localhost", "test.localhost", "198.18.0.1"]
)
def test_proxy_rejects_local_targets(host):
    with pytest.raises(ValueError, match="non_public_address"):
        _http.check_proxy_target(host)


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_proxy_transport(monkeypatch, scheme):
    calls = []

    class Response:
        status = 200

        def getheader(self, name, default=None):
            return "text/plain" if name == "Content-Type" else default

        def read(self, size):
            return b"page"

    class Connection:
        def __init__(self, host, port, timeout):
            calls.append(("connect", host, port))

        def set_tunnel(self, host, port):
            calls.append(("tunnel", host, port))

        def request(self, method, target, body, headers):
            calls.append(("request", method, target))

        def getresponse(self):
            return Response()

        def close(self):
            calls.append(("close",))

    def unexpected_dns(*args):
        pytest.fail("destination DNS belongs to the explicit proxy")

    monkeypatch.setattr(_http, "_public_addresses", unexpected_dns)
    monkeypatch.setattr(_http.http.client, "HTTPConnection", Connection)
    monkeypatch.setattr(_http.http.client, "HTTPSConnection", Connection)
    url = f"{scheme}://example.org/page?q=1"
    result = _http.request_bytes({"url": url, "proxy_url": "http://127.0.0.1:7897"})
    assert result["url"] == url
    assert calls[0] == ("connect", "127.0.0.1", 7897)
    if scheme == "https":
        assert ("tunnel", "example.org", 443) in calls
    assert ("request", "GET", "/page?q=1" if scheme == "https" else url) in calls
    assert calls[-1] == ("close",)


@pytest.mark.parametrize(
    "url,authority",
    [
        ("http://bücher.de/page?q=1", "xn--bcher-kva.de"),
        ("http://bücher.de:80/page?q=1", "xn--bcher-kva.de:80"),
        ("http://[2606:4700:4700::1111]/page?q=1", "[2606:4700:4700::1111]"),
        ("http://[2606:4700:4700::1111]:80/page?q=1", "[2606:4700:4700::1111]:80"),
    ],
)
def test_real_http_proxy_uses_ascii_authority_and_preserves_ports(url, authority):
    requests = []

    class Proxy(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers["Host"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "4")
            self.end_headers()
            self.wfile.write(b"page")

        def log_message(self, *args):
            pass

    proxy = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    thread = threading.Thread(target=proxy.serve_forever, daemon=True)
    thread.start()
    try:
        response = _http.request_bytes(
            {
                "url": url,
                "proxy_url": f"http://127.0.0.1:{proxy.server_port}",
                "timeout_s": 2,
            }
        )
        assert response["url"] == url
        assert response["body_base64"] == "cGFnZQ=="
        assert requests == [(f"http://{authority}/page?q=1", authority)]
    finally:
        proxy.shutdown()
        proxy.server_close()
        thread.join(timeout=2)

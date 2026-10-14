"""Explicit HTTP proxy transport tests."""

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

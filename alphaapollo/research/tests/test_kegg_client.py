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
"""Tests for alphaapollo.core.tools.kegg public boundary and request surface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest


def test_kegg_package_exports_public_surface():
    """KEGG-PKG: package re-exports the intended public symbols."""
    from alphaapollo.core.tools.kegg import (  # noqa: F401
        KeggClient,
        KeggDrugTargetRecord,
        KeggError,
        KeggGeneRecord,
        KeggKoRecord,
        KeggModuleRecord,
        KeggNotFoundError,
        KeggParseError,
        KeggPathwayRecord,
        KeggRecord,
        KeggTransport,
    )

    assert KeggClient.__name__ == "KeggClient"
    assert KeggTransport.__name__ == "KeggTransport"
    assert KeggError.__name__ == "KeggError"
    assert KeggNotFoundError.__name__ == "KeggNotFoundError"
    assert KeggParseError.__name__ == "KeggParseError"
    assert KeggRecord.__name__ == "KeggRecord"
    assert KeggPathwayRecord.__name__ == "KeggPathwayRecord"
    assert KeggGeneRecord.__name__ == "KeggGeneRecord"
    assert KeggKoRecord.__name__ == "KeggKoRecord"
    assert KeggModuleRecord.__name__ == "KeggModuleRecord"
    assert KeggDrugTargetRecord.__name__ == "KeggDrugTargetRecord"


@dataclass
class FakeTransport:
    """Deterministic offline transport for URL composition tests."""

    responses: dict[str, str] = field(default_factory=dict)
    calls: list[tuple[str, float | None]] = field(default_factory=list)

    def fetch(self, url: str, timeout: float | None = None) -> str:
        self.calls.append((url, timeout))
        if url not in self.responses:
            raise AssertionError(f"unexpected url: {url}")
        return self.responses[url]


@pytest.mark.parametrize(
    ("method_name", "args", "expected_url", "expected_payload"),
    [
        ("info", ("pathway",), "https://rest.kegg.jp/info/pathway", "pathway info"),
        ("list", ("pathway", "hsa"), "https://rest.kegg.jp/list/pathway/hsa", "pathway list"),
        ("find", ("genes", "tumor suppressor", None), "https://rest.kegg.jp/find/genes/tumor%20suppressor", "find payload"),
        ("get", (("hsa:7157", "hsa:1956"), None), "https://rest.kegg.jp/get/hsa:7157+hsa:1956", "get payload"),
        ("conv", ("ncbi-geneid", "hsa"), "https://rest.kegg.jp/conv/ncbi-geneid/hsa", "conv payload"),
        ("link", ("pathway", "hsa"), "https://rest.kegg.jp/link/pathway/hsa", "link payload"),
        ("ddi", ("hsa:7157",), "https://rest.kegg.jp/ddi/hsa:7157", "ddi payload"),
    ],
)
def test_kegg_client_request_surface(method_name: str, args: tuple[Any, ...], expected_url: str, expected_payload: str):
    """KEGG-REQUEST: each public method composes the expected REST URL."""
    from alphaapollo.core.tools.kegg import KeggClient

    transport = FakeTransport(responses={expected_url: expected_payload})
    client = KeggClient(transport=transport)

    method = getattr(client, method_name)
    result = method(*args)

    assert result == expected_payload
    assert transport.calls == [(expected_url, client.timeout)]


def test_kegg_client_raises_on_missing_payload():
    """KEGG-ERROR: empty payloads raise a KEGG-specific not-found error."""
    from alphaapollo.core.tools.kegg import KeggClient, KeggNotFoundError

    transport = FakeTransport(responses={"https://rest.kegg.jp/info/pathway": ""})
    client = KeggClient(transport=transport)

    with pytest.raises(KeggNotFoundError):
        client.info("pathway")


def test_kegg_client_raises_on_error_payload():
    """KEGG-ERROR: KEGG error text is normalized to a KEGG-specific parse error."""
    from alphaapollo.core.tools.kegg import KeggClient, KeggParseError

    transport = FakeTransport(responses={"https://rest.kegg.jp/get/hsa:7157": "ERROR\tnot found"})
    client = KeggClient(transport=transport)

    with pytest.raises(KeggParseError):
        client.get("hsa:7157")

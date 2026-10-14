"""Bounded PDF extraction using constructed documents."""

import base64
import io
import json

import pytest

from alphaapollo.common.execution.tools.base import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.web import WebToolExecutor
from alphaapollo.common.execution.tools.web._pdf import extract

pypdf = pytest.importorskip("pypdf")


def document(text=True, encrypted=False):
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    if text:
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {
                        NameObject("/F1"): writer._add_object(font),
                    }
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 10 100 Td (Evidence number 42.) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
    if encrypted:
        writer.encrypt("fixture-password")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_fetch_keeps_source_artifact_and_offsets(tmp_path, monkeypatch):
    executor = WebToolExecutor(artifact_dir=tmp_path)
    monkeypatch.setattr(
        executor,
        "_request",
        lambda *args: {
            "url": "https://example.org/paper.pdf",
            "content_type": "application/pdf",
            "body_base64": base64.b64encode(document()).decode(),
        },
    )
    reply = executor.execute(
        ToolRequest(
            "pdf",
            "web_fetch",
            {
                "url": "https://example.org/paper.pdf",
                "max_chars": 8,
            },
        ),
        ExecutionContext(session_id="pdf-test", timeout_s=10),
    )
    assert reply.exit_code == 0, reply.stderr
    value = json.loads(reply.stdout)
    assert value["text"] == "Evidence"
    assert value["truncated"] is True
    assert value["end_char"] == 8
    assert value["evidence_artifact_id"]


@pytest.mark.parametrize(
    "data,code",
    [
        (b"not a PDF", "invalid_pdf"),
        (document(text=False), "pdf_no_text"),
        (document(encrypted=True), "pdf_encrypted"),
    ],
)
def test_pdf_failure_codes(data, code):
    assert extract(data) == {"error": code}

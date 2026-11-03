"""Extract PDF text in a disposable, deadline-owned worker."""

from __future__ import annotations

import io
import json
import sys


def extract(data: bytes) -> dict:
    try:
        from pypdf import PdfReader
    except ImportError:
        return {"error": "pdf_dependency_missing"}
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            return {"error": "pdf_encrypted"}
        if len(reader.pages) > 200:
            return {"error": "pdf_too_many_pages"}
        parts = []
        size = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            size += len(text)
            if size > 2_000_000:
                return {"error": "pdf_text_too_large"}
            parts.append(text)
        text = "\n\n".join(parts)
        if not text.strip():
            return {"error": "pdf_no_text"}
        return {"text": text}
    except Exception:
        return {"error": "invalid_pdf"}


def main():
    # Parsing untrusted documents cannot outlive the parent request deadline.
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
        resource.setrlimit(resource.RLIMIT_DATA, (512 * 1024 * 1024,) * 2)
    except (ImportError, ValueError, OSError):
        pass
    data = sys.stdin.buffer.read(2_000_001)
    value = {"error": "response_too_large"} if len(data) > 2_000_000 else extract(data)
    print(json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    main()

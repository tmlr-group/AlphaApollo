from __future__ import annotations

import pytest

from alphaapollo.common.environment.model_content import (
    MAX_MODEL_CONTENT_BLOCKS,
    MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
    MAX_MODEL_PROJECTED_CONTENT_CHARS,
)
from alphaapollo.common.execution.tools import mcp_content as content_module
from alphaapollo.reasoning.runtime.external.bridge.content import (
    mcp_content_block,
    mcp_content_blocks,
)


def test_external_bridge_uses_the_shared_model_content_bounds() -> None:
    assert content_module._MAX_CONTENT_BLOCKS == MAX_MODEL_CONTENT_BLOCKS
    assert content_module._MAX_INLINE_IMAGE_DATA_CHARS == MAX_MODEL_INLINE_IMAGE_DATA_CHARS
    assert content_module._MAX_PROJECTED_CONTENT_CHARS == MAX_MODEL_PROJECTED_CONTENT_CHARS


def test_canonical_image_urls_and_mcp_blocks_share_one_projection() -> None:
    data = "cGl4ZWxz"

    assert mcp_content_blocks(
        [
            {"type": "text", "text": "FIXED_CAMERA"},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{data}"},
            },
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{data}",
            },
            {"type": "image", "data": data, "mimeType": "image/webp"},
        ]
    ) == (
        {"type": "text", "text": "FIXED_CAMERA"},
        {"type": "image", "data": data, "mimeType": "image/png"},
        {"type": "image", "data": data, "mimeType": "image/jpeg"},
        {"type": "image", "data": data, "mimeType": "image/webp"},
    )


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}, "data URL"),
        ({"type": "image", "data": "%%%", "mimeType": "image/png"}, "invalid base64"),
        ({"type": "image", "data": "cGl4ZWxz", "mimeType": "text/plain"}, "image MIME"),
        ({"type": "audio", "data": "cGl4ZWxz", "mimeType": "audio/wav"}, "unsupported"),
    ],
)
def test_content_projection_rejects_non_inline_or_unsupported_media(
    block: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        mcp_content_block(block)


def test_content_projection_requires_a_nonempty_sequence() -> None:
    with pytest.raises(TypeError, match="sequence"):
        mcp_content_blocks("not blocks")
    with pytest.raises(ValueError, match="must not be empty"):
        mcp_content_blocks([])


def test_image_validation_rejects_oversize_data_before_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(content_module, "_MAX_INLINE_IMAGE_DATA_CHARS", 4)

    with pytest.raises(ValueError, match="inline size limit"):
        mcp_content_block({"type": "image", "data": "cGl4ZWxz", "mimeType": "image/png"})


def test_content_projection_enforces_block_count_and_aggregate_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(content_module, "_MAX_CONTENT_BLOCKS", 1)
    with pytest.raises(ValueError, match="block-count"):
        mcp_content_blocks(
            [
                {"type": "text", "text": "one"},
                {"type": "text", "text": "two"},
            ]
        )

    monkeypatch.setattr(content_module, "_MAX_CONTENT_BLOCKS", 64)
    monkeypatch.setattr(content_module, "_MAX_PROJECTED_CONTENT_CHARS", 6)
    with pytest.raises(ValueError, match="aggregate size"):
        mcp_content_blocks(
            [
                {"type": "image", "data": "YQ==", "mimeType": "image/png"},
                {"type": "image", "data": "Yg==", "mimeType": "image/png"},
            ]
        )


def test_external_content_imports_delegate_to_common() -> None:
    assert mcp_content_block is content_module.mcp_content_block
    assert mcp_content_blocks is content_module.mcp_content_blocks

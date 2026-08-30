# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Transport-neutral bounds for model-visible Environment content blocks."""

from __future__ import annotations

# These ceilings are measured in characters because inline image data is base64
# ASCII and the bridge validates the projected strings before decoding them.
# Environment projections use the same values before returning content so a
# frame cannot pass its owner and fail only after reaching an external bridge.
MAX_MODEL_CONTENT_BLOCKS = 64
MAX_MODEL_INLINE_IMAGE_DATA_CHARS = 8 * 1024 * 1024
MAX_MODEL_PROJECTED_CONTENT_CHARS = 8 * 1024 * 1024

__all__ = [
    "MAX_MODEL_CONTENT_BLOCKS",
    "MAX_MODEL_INLINE_IMAGE_DATA_CHARS",
    "MAX_MODEL_PROJECTED_CONTENT_CHARS",
]

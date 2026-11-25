"""Render the editor as one HTML file that works without a server."""

import json
import re
from pathlib import Path
from typing import Any

STATIC = Path(__file__).with_name("static")


def render_page(catalog: dict[str, Any]) -> str:
    data = json.dumps(catalog, ensure_ascii=False, allow_nan=False)
    replacements = {
        "DATA": data.replace("<", r"\u003c"),
        "STYLES": (STATIC / "editor.css").read_text(encoding="utf-8"),
        "APP": "\n".join(
            (STATIC / name).read_text(encoding="utf-8")
            for name in ("config.js", "edit_rules.js", "flow.js", "ui.js")
        ),
    }
    template = (STATIC / "editor.html").read_text(encoding="utf-8")
    return re.sub(r"/\* (DATA|STYLES|APP) \*/", lambda match: replacements[match[1]], template)

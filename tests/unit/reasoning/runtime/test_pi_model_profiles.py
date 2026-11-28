"""Shipped Pi model profiles must reference credentials the way Pi 1.5 reads them."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PROFILES = sorted(
    path
    for pattern in ("alphaapollo/**/models.example.json", "examples/**/models.example.json")
    for path in ROOT.glob(pattern)
)


def test_shipped_profiles_exist() -> None:
    assert PROFILES


def test_api_keys_use_pi_environment_interpolation() -> None:
    # Pi 1.5 treats a bare value as the literal key, so a variable name without
    # `$` is sent verbatim and the endpoint answers 401.
    for path in PROFILES:
        providers = json.loads(path.read_text(encoding="utf-8"))["providers"]
        for name, provider in providers.items():
            key = provider.get("apiKey")
            assert key is None or re.fullmatch(r"\$\{?[A-Z_][A-Z0-9_]*\}?", key), (
                f"{path.relative_to(ROOT)} provider {name!r}: apiKey {key!r}"
            )

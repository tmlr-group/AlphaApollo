"""Exact compatibility alias for the canonical Apollo integration owner."""

import importlib
import sys

if __name__ == "__main__":
    from alphaapollo.integrations.hebe.main import _cli

    raise SystemExit(_cli())

sys.modules[__name__] = importlib.import_module("alphaapollo.integrations.hebe.main")

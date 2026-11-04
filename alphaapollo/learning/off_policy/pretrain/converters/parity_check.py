"""Exact canonical provider alias with a legacy Core command entry."""

import importlib
import sys

if __name__ == "__main__":
    raise SystemExit(importlib.import_module("alphacore_cli.checkpoint_parity").main())
else:
    sys.modules[__name__] = importlib.import_module(
        "alphahebe.integrations.megatron.converters.parity_check"
    )

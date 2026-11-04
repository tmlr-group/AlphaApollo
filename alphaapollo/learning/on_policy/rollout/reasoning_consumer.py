# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Compatibility alias for the canonical Hebe training provider."""

import importlib
import sys

try:
    _owner = importlib.import_module(
        "alphahebe.integrations.apollo.on_policy.rollout.reasoning_consumer"
    )
except ModuleNotFoundError as exc:
    if exc.name != "alphahebe":
        raise
    raise ImportError("Install alphaapollo[learning] to use the Hebe training provider.") from exc

sys.modules[__name__] = _owner

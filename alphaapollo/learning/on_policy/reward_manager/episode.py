# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Compatibility alias for the canonical Hebe training provider."""

import importlib
import sys

try:
    _owner = importlib.import_module(
        "alphahebe.integrations.apollo.on_policy.reward_manager.episode"
    )
except ModuleNotFoundError as exc:
    if exc.name != "alphahebe":
        raise
    raise ImportError("Install alphaapollo[learning] to use the Hebe training provider.") from exc

sys.modules[__name__] = _owner

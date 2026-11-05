"""Compatibility facade for canonical internal Podman modules."""

from alphaapollo.tool_execution.backends._compat import forward_module as _forward_module

_forward_module(globals(), "alphaapollo.tool_execution.sandbox._podman")
# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

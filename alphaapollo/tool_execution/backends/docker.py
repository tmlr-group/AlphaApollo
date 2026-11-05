"""Compatibility facade for the canonical Docker sandbox backend."""

from alphaapollo.tool_execution.backends._compat import alias_module as _alias_module

_alias_module(__name__, "alphaapollo.tool_execution.sandbox.docker")
# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

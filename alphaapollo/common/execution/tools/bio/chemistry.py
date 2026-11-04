"""Compatibility alias for ordinary Apollo chemistry contracts."""

import sys

from alphaapollo.domains.bio import chemistry as _owner

sys.modules[__name__] = _owner

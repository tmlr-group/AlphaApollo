"""Immutable five-case arithmetic acceptance oracle, executed inside the sandbox."""

import importlib.util
import sys

spec = importlib.util.spec_from_file_location("candidate", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for a, b in ((2, 3), (-3, 4), (0, 8), (5, -2), (0, 0)):
    assert module.add(a, b) == a + b
print("5 immutable checks passed")

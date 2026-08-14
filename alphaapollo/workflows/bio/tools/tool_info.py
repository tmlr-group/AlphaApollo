"""The seven ToolSpecs, and nothing else.

Descriptions only: what each tool is for, what it takes, what it returns, and
what it refuses. Keeping the specs apart from the implementations is what lets
the planner's prompt be reviewed without reading any tool code.

Scaffold: the specs below are unwritten. See design.md 4.1 for the P0 tool table.
"""

from __future__ import annotations

# scanpy.inspect, scanpy.preprocess, sequence.get, evo2.embed, evo2.variant_score,
# state.predict, cell_eval.evaluate
TOOL_SPECS: tuple = ()

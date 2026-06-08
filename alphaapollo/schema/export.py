"""JSON-Schema export driver for the HLD §3 contracts (XCUT-03 / SCHEMA-02).

Exports one JSON Schema per *top-level* §3 contract (D-07); shared sub-models
(``Ref`` subclasses, ``CostProgressRecord``, ``Budget``, …) nest automatically
under each file's ``$defs`` via Pydantic's ``model_json_schema()``. "Every model"
(SCHEMA-02) is covered because each model appears in at least one file's ``$defs``.

The committed snapshots at ``alphaapollo/schema/json/*.json`` ARE the contract-freeze
mechanism (D-05): ``tests/schema/test_json_schema_drift.py`` re-exports in-memory and
diffs against them, so ANY §3 field change fails until the snapshots are regenerated
under explicit review via the named command::

    python -m alphaapollo.schema.export --write

Constraints:
  - Zero upstream-trainer imports (XCUT-02, HLD §8 root node).
  - Output is byte-stable: ``json.dumps(..., indent=2, sort_keys=True)`` so the
    drift diff is deterministic and not order-flaky (threat T-02-02).
  - Snapshots are machine-generated ONLY — never hand-edit (threat T-02-01).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

# No upstream-trainer imports — schema is the HLD §8 root node (XCUT-02).
from alphaapollo.schema.models import (
    AgentSpec,
    Artifact,
    BenchmarkAdapterSpec,
    BranchState,
    Budget,
    Checkpoint,
    ComponentSpec,
    CostProgressRecord,
    EnvironmentSpec,
    MemorySpec,
    ProblemSession,
    ProblemSpec,
    ProgramGraph,
    RouterSpec,
    Skill,
    SkillSpec,
    SolutionPackage,
    ToolCallRecord,
    ToolSpec,
    TrajectoryEvent,
    VerifierGraphConfig,
    VerifierResult,
    VerifierSpec,
)

logger = logging.getLogger(__name__)

#: In-tree snapshot directory (D-06). Lives next to the models that define them.
SCHEMA_DIR = Path(__file__).parent / "json"

#: Explicit regen command surfaced in the drift test's failure message (D-06).
REGEN_COMMAND = "python -m alphaapollo.schema.export --write"

#: One entry per TOP-LEVEL §3 contract (D-07). Shared sub-models (Ref subclasses,
#: CostProgressRecord, Budget, …) are NOT given their own file — they nest inline
#: under each top-level file's ``$defs``. The drift diff still catches nested changes.
_MODELS: dict[str, type] = {
    # §3.1 ComponentSpec + the 8 derived Specs
    "component_spec": ComponentSpec,
    "tool_spec": ToolSpec,
    "verifier_spec": VerifierSpec,
    "agent_spec": AgentSpec,
    "router_spec": RouterSpec,
    "memory_spec": MemorySpec,
    "skill_spec": SkillSpec,
    "benchmark_adapter_spec": BenchmarkAdapterSpec,
    "environment_spec": EnvironmentSpec,
    # §3.2 problem
    "problem_spec": ProblemSpec,
    "problem_session": ProblemSession,
    # §3.3 program graph
    "program_graph": ProgramGraph,
    "branch_state": BranchState,
    # §3.4 verifier
    "verifier_graph_config": VerifierGraphConfig,
    "verifier_result": VerifierResult,
    # §3.5 solution
    "solution_package": SolutionPackage,
    # §3.6 trajectory
    "trajectory_event": TrajectoryEvent,
    # §3.7 cost
    "cost_progress_record": CostProgressRecord,
    # §3.8 supporting records
    "tool_call_record": ToolCallRecord,
    "artifact": Artifact,
    "skill": Skill,
    "budget": Budget,
    "checkpoint": Checkpoint,
}


def export_schemas(*, write: bool = False) -> dict[str, dict]:
    """Export a JSON Schema for every top-level §3 contract.

    Returns ``{stem: schema_dict}`` (in-memory). When ``write=True``, also writes
    ``SCHEMA_DIR/{stem}.json`` with deterministic ordering
    (``indent=2, sort_keys=True``) so the committed snapshot is byte-stable and the
    drift diff is meaningful (threat T-02-02).

    The written files ARE the XCUT-03 / SCHEMA-02 contract-freeze baseline (D-05).
    Regenerate only via the explicit command, after explicit review::

        python -m alphaapollo.schema.export --write
    """
    schemas: dict[str, dict] = {}
    for stem, model_cls in _MODELS.items():
        schema = model_cls.model_json_schema()
        schemas[stem] = schema
        if write:
            SCHEMA_DIR.mkdir(exist_ok=True)
            out = SCHEMA_DIR / f"{stem}.json"
            out.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
            logger.info("Wrote %s", out)
    return schemas


def main() -> None:
    """CLI entrypoint: ``python -m alphaapollo.schema.export [--write]`` (D-06)."""
    parser = argparse.ArgumentParser(
        description="Export alphaapollo.schema JSON schemas (one file per top-level §3 contract).",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "Write JSON snapshots to alphaapollo/schema/json/. These snapshots ARE the "
            "frozen-contract drift guard (XCUT-03). Required after any §3 field change; "
            "run after explicit review."
        ),
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    schemas = export_schemas(write=args.write)
    if not args.write:
        logger.info("Exported %d schemas in-memory (no --write; nothing written).", len(schemas))


if __name__ == "__main__":
    main()

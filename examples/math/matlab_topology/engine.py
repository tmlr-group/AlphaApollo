"""Trusted MATLAB scorer for the topology example.

Candidate generation belongs to the Agent's generic ``matlab_execute`` call.
This task-owned scorer invokes MATLAB only to recompute metrics for the complete
candidate density before the Verifier makes a retention decision.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.matlab import (
    MATLAB_EXECUTE_TOOL_ID,
    MatlabExecuteTool,
)
from examples.math.matlab_topology.problem import (
    MatlabTopologyDataError,
    validate_trusted_metrics,
)

MATLAB_RESOURCE_ROOT = Path(__file__).resolve().parent / "matlab"


class MatlabTopologyEvaluator:
    """Own the trusted persistent MATLAB session used only for candidate scoring."""

    def __init__(self, workspace: Path, *, timeout_s: float) -> None:
        self._workspace = Path(workspace).resolve()
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._timeout_s = float(timeout_s)
        self._tool = MatlabExecuteTool(
            working_directory=self._workspace,
            startup_paths=(MATLAB_RESOURCE_ROOT,),
            default_timeout_s=self._timeout_s,
        )
        self._next_call = 1

    def evaluate(self, candidate: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """Recompute metrics for ``candidate`` without permitting a density update."""

        token = uuid.uuid4().hex
        input_name = f"candidate-{token}.json"
        output_name = f"evaluation-{token}.json"
        input_path = self._workspace / input_name
        output_path = self._workspace / output_name
        input_path.write_text(
            json.dumps(candidate, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        code = f"alphaapollo_topology_evaluate('{input_name}','{output_name}');"
        request = ToolRequest(
            call_id=f"matlab-topology-score-{self._next_call:02d}",
            tool_id=MATLAB_EXECUTE_TOOL_ID,
            arguments={"code": code, "timeout": self._timeout_s},
            source="trusted_matlab_topology_verifier",
        )
        self._next_call += 1
        try:
            response = self._tool.execute(
                request,
                ExecutionContext(
                    session_id="matlab-topology-verifier",
                    actor="verifier",
                    timeout_s=self._timeout_s,
                ),
            )
            if response.exit_code != 0:
                raise RuntimeError(response.stderr or "trusted MATLAB evaluation failed")
            if not output_path.is_file():
                raise RuntimeError("trusted MATLAB evaluation wrote no result")
            raw = json.loads(output_path.read_text(encoding="utf-8"))
        finally:
            input_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)
        if not isinstance(raw, dict) or set(raw) != {
            "density_unchanged",
            "metrics",
            "engine_version",
        }:
            raise MatlabTopologyDataError("trusted MATLAB evaluation returned a malformed record")
        if raw["density_unchanged"] is not True:
            raise MatlabTopologyDataError("trusted MATLAB scoring changed the candidate density")
        version = raw["engine_version"]
        if not isinstance(version, str) or not version.strip():
            raise MatlabTopologyDataError("trusted MATLAB evaluation returned no engine version")
        density = candidate["density"]
        actual_volume = sum(sum(float(value) for value in row) for row in density) / sum(
            len(row) for row in density
        )
        metrics = validate_trusted_metrics(raw["metrics"], actual_volume=actual_volume)
        return metrics, {
            "source": "mathworks-matlab-engine",
            "revision": version.strip(),
        }

    def close(self) -> None:
        self._tool.close()


__all__ = ["MATLAB_RESOURCE_ROOT", "MatlabTopologyEvaluator"]

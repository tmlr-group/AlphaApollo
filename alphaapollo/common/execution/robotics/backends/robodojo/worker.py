"""Launch the pinned native worker with Apollo's frozen-panel harness adapter.

Run in the existing Isaac environment with GPT-as-Policy and RoboDojo on its
import path. Native app/config construction and evidence recording remain in the
audited upstream launcher; all RPC motion crosses the benchmark adapter.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.sources import git_output

from .contracts import GPT_AS_POLICY_REVISION


def main():
    from hybrid_rollout.robodojo.robodojo_server import server, session

    root = Path(inspect.getfile(server)).resolve().parents[3]
    if git_output(root, "rev-parse", "HEAD") != GPT_AS_POLICY_REVISION or git_output(
        root, "status", "--porcelain", "--", "hybrid_rollout/robodojo"
    ):
        raise ValueError("RoboDojo worker requires the clean pinned GPT-as-Policy source")
    from .protocol import Benchmark, NativeEnvironment

    native_session = session.RoboDojoSession

    class HarnessSession(native_session):
        def __init__(self, env, output, task, evaluation_identity=None):
            if evaluation_identity is None:
                raise ValueError("Apollo RoboDojo worker requires a frozen evaluation case")
            benchmark = Benchmark(env=env, task=task, seed=evaluation_identity["eval_seed"])
            super().__init__(
                NativeEnvironment(benchmark), output, task, evaluation_identity=evaluation_identity
            )
            self.metadata["harness_revision"] = harness.REVISION

    # The pinned launcher has no session factory argument. Keep this sole
    # dependency-injection seam scoped to its dedicated single-threaded worker.
    session.RoboDojoSession = HarnessSession
    try:
        server.main()
    finally:
        session.RoboDojoSession = native_session


if __name__ == "__main__":
    main()

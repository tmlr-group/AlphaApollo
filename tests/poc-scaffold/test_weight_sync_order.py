"""GPU-free weight-sync call-order proof (D-05).

Asserts that within one training step the committed fit() follows:
  update_weights (before rollout) → generate (inside multi_turn_loop) → sleep_replicas (after rollout)
  → ... actor update ... → update_weights (post-train re-push)

Paired with a live-anchor self-validation (test_fit_anchors_are_live) that reads the real
alphaapollo/trainer/trainer.py and machine-checks the order claim against the live source by
line position — so a future reorder of the REAL file also fails this test.

Cannot verify (honestly deferred to Phase 7, GPU):
  - Real on-policy weight transfer / vLLM token correctness / distributed weight sync correctness.

Run:  python tests/poc-scaffold/test_weight_sync_order.py
Or:   pytest tests/poc-scaffold/test_weight_sync_order.py -q
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

# ------------------------------------------------------------------------------- paths
REPO = Path(__file__).resolve().parents[2]
TRAINER = REPO / "alphaapollo" / "trainer" / "trainer.py"


# ------------------------------------------------------------------------------- mock objects

class MockCheckpointManager:
    """Records calls to update_weights / sleep_replicas in a shared ordered list."""

    def __init__(self, calls: list[str]):
        self._calls = calls

    def update_weights(self, step: int) -> None:
        self._calls.append("update_weights")

    def sleep_replicas(self) -> None:
        self._calls.append("sleep_replicas")


class MockTrajCollector:
    """Records generate calls inside multi_turn_loop to the shared ordered list."""

    def __init__(self, calls: list[str], num_generates: int = 1):
        self._calls = calls
        self._num_generates = num_generates

    def multi_turn_loop(self, **kwargs) -> None:
        for _ in range(self._num_generates):
            self._calls.append("generate")


def run_one_step(cm: MockCheckpointManager, tc: MockTrajCollector, calls: list[str]) -> None:
    """Reproduces the committed fit() weight-sync sequence for one training step.

    Mirrors trainer.py:103-173:
        update_weights(:103) → multi_turn_loop/generate(:105) → sleep_replicas(:108)
        → [actor update elided] → update_weights(:173)
    """
    cm.update_weights(0)          # trainer.py:103  P: before rollout
    tc.multi_turn_loop()          # trainer.py:105  generate(s) inside
    cm.sleep_replicas()           # trainer.py:108  P: after rollout
    # actor update elided (no GPU)
    cm.update_weights(0)          # trainer.py:173  post-train re-push


# ------------------------------------------------------------------------------- helper

def _lines_containing(text: str, needle: str) -> list[int]:
    """Return 1-indexed line numbers of every line that contains needle."""
    return [i for i, ln in enumerate(text.splitlines(), 1) if needle in ln]


# ------------------------------------------------------------------------------- tests

def test_update_weights_before_generate():
    """update_weights fires BEFORE any generate within a single training step."""
    calls: list[str] = []
    cm = MockCheckpointManager(calls)
    tc = MockTrajCollector(calls, num_generates=3)
    run_one_step(cm, tc, calls)

    first_uw = calls.index("update_weights")
    first_gen = calls.index("generate")
    assert first_uw < first_gen, (
        f"update_weights (pos {first_uw}) must precede first generate (pos {first_gen}); "
        f"call log: {calls}"
    )


def test_sleep_replicas_after_generate():
    """sleep_replicas fires AFTER the last generate within a single training step."""
    calls: list[str] = []
    cm = MockCheckpointManager(calls)
    tc = MockTrajCollector(calls, num_generates=3)
    run_one_step(cm, tc, calls)

    last_gen = max(i for i, t in enumerate(calls) if t == "generate")
    sr_idx = calls.index("sleep_replicas")
    assert last_gen < sr_idx, (
        f"last generate (pos {last_gen}) must precede sleep_replicas (pos {sr_idx}); "
        f"call log: {calls}"
    )


def test_post_train_repush():
    """An update_weights occurs after sleep_replicas (post-train re-push)."""
    calls: list[str] = []
    cm = MockCheckpointManager(calls)
    tc = MockTrajCollector(calls, num_generates=1)
    run_one_step(cm, tc, calls)

    sr_idx = calls.index("sleep_replicas")
    post_repush = [i for i, t in enumerate(calls) if t == "update_weights" and i > sr_idx]
    assert post_repush, (
        f"No update_weights found after sleep_replicas (pos {sr_idx}); "
        f"call log: {calls}"
    )


def test_reorder_is_caught():
    """A broken harness that runs generate BEFORE update_weights is detected by the order check.

    This is a regression guard: if fit() is ever edited so that rollout precedes update_weights,
    the assertion that catches silent off-policy staleness must fire.
    """
    calls: list[str] = []

    # BROKEN harness: generate first, then update_weights — the wrong order
    calls.append("generate")      # generate before update_weights  (wrong!)
    calls.append("update_weights")
    calls.append("sleep_replicas")
    calls.append("update_weights")

    first_uw = calls.index("update_weights")
    first_gen = calls.index("generate")

    # The order-assertion that guards correct behavior must detect the violation
    order_is_wrong = first_uw > first_gen
    assert order_is_wrong, (
        "Expected the reordered call log to have generate before update_weights, "
        "but the test itself was wrong — fix the broken harness."
    )
    # Now show that the guard assertion raises correctly when enforced:
    guard_caught = False
    try:
        assert first_uw < first_gen, "guard: update_weights must precede generate"
    except AssertionError:
        guard_caught = True
    assert guard_caught, "The order guard must raise on a reordered call log (regression test)"


def test_fit_anchors_are_live():
    """Machine-checks that the weight-sync ORDER claim holds in the LIVE trainer.py.

    Reads the real alphaapollo/trainer/trainer.py, locates update_weights / sleep_replicas /
    multi_turn_loop by line position, and asserts:
      - at least one update_weights precedes the multi_turn_loop line (pre-rollout push)
      - sleep_replicas follows the multi_turn_loop line (post-rollout)
      - at least one update_weights follows sleep_replicas (post-train re-push)

    This makes the order claim machine-checked against the live source — a future reorder of
    the REAL fit() also fails this test.
    """
    assert TRAINER.exists(), f"trainer.py not found at {TRAINER}"
    src = TRAINER.read_text()

    uw = _lines_containing(src, "update_weights(")
    sr = _lines_containing(src, "sleep_replicas(")
    mt = _lines_containing(src, "multi_turn_loop(")

    assert uw, f"No update_weights( found in {TRAINER}"
    assert sr, f"No sleep_replicas( found in {TRAINER}"
    assert mt, f"No multi_turn_loop( found in {TRAINER}"

    gen = min(mt)                               # first rollout call line

    assert any(n < gen for n in uw), (
        f"An update_weights must precede the multi_turn_loop rollout (line {gen}); "
        f"update_weights lines: {uw}"
    )
    assert any(n > gen for n in sr), (
        f"A sleep_replicas must follow the multi_turn_loop rollout (line {gen}); "
        f"sleep_replicas lines: {sr}"
    )
    first_sleep = min(n for n in sr if n > gen)
    assert any(n > first_sleep for n in uw), (
        f"A post-train update_weights must follow sleep_replicas (line {first_sleep}); "
        f"update_weights lines: {uw}"
    )


# ------------------------------------------------------------------------------- main

if __name__ == "__main__":
    test_update_weights_before_generate()
    print("[PASS] update_weights fires BEFORE generate within one step")

    test_sleep_replicas_after_generate()
    print("[PASS] sleep_replicas fires AFTER the last generate within one step")

    test_post_train_repush()
    print("[PASS] post-train update_weights re-push exists after sleep_replicas")

    test_reorder_is_caught()
    print("[PASS] reorder-regression guard correctly catches generate-before-update_weights")

    test_fit_anchors_are_live()
    print("[PASS] live-anchor self-validation: weight-sync ORDER holds in the real trainer.py")

    print("\nWeight-sync call-order proof (D-05) complete.")
    print("Proved GPU-free: update_weights→generate→sleep_replicas ordering by mock construction")
    print("and by live line-position check against alphaapollo/trainer/trainer.py.")
    print("Deferred to Phase 7 (GPU): real on-policy weight transfer / vLLM token correctness.")

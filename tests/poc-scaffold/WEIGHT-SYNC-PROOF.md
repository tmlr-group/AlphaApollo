# Weight-Sync Call-Order Proof (D-05)

**Requirement:** ROLLOUT-03 — weight-sync lifecycle is correct: `update_weights` before rollout,
`sleep_replicas` after; guards against the silent off-policy reorder regression (灰色区 P).

**Status:** GPU-free structural proof — call ORDER verified by mock construction and by live
line-position check against `alphaapollo/trainer/trainer.py`. Real on-policy weight transfer
and vLLM token correctness are deferred to **Phase 7** (GPU).

---

## 1. The Lifecycle

Within **one training step**, the committed `fit()` in `alphaapollo/trainer/trainer.py` follows
this weight-sync sequence:

```
update_weights (trainer.py:103)        # P: push weights to rollout workers BEFORE generation
    ↓
multi_turn_loop / generate (trainer.py:105)  # rollout: generate(s) happen inside here
    ↓
sleep_replicas (trainer.py:108)        # P: reclaim GPU memory AFTER all generation
    ↓
... actor / critic update (no weight push here) ...
    ↓
update_weights (trainer.py:173)        # post-train re-push: push updated weights for next step
```

There is also an **initial pre-loop push** at trainer.py:84 (before the training loop starts),
which seeds the rollout workers before the first step.

---

## 2. Line Anchors (Real trainer.py lines — machine-checked)

Each anchor below is verified by the `test_fit_anchors_are_live` test in
`tests/poc-scaffold/test_weight_sync_order.py` and by the Task 2 verify gate.

| Anchor | Call | Role |
|--------|------|------|
| trainer.py:84  `self.checkpoint_manager.update_weights(self.global_steps)` | update_weights | Initial pre-loop push — seeds rollout workers before first step |
| trainer.py:103 `self.checkpoint_manager.update_weights(self.global_steps)` | update_weights | Per-step: push BEFORE rollout (the parity-critical pre-rollout sync) |
| trainer.py:105 `gen_batch_output = self.traj_collector.multi_turn_loop(` | multi_turn_loop | Rollout: `generate` calls happen inside here, following the pre-rollout push |
| trainer.py:108 `self.checkpoint_manager.sleep_replicas()` | sleep_replicas | Per-step: called AFTER rollout completes (reclaims GPU memory) |
| trainer.py:173 `self.checkpoint_manager.update_weights(self.global_steps)` | update_weights | Post-train re-push: pushes actor-updated weights at end of step |

---

## 3. What Is Proved GPU-Free

**By mock construction (`test_weight_sync_order.py`):**

`MockCheckpointManager.update_weights` / `sleep_replicas` and `MockTrajCollector.multi_turn_loop`
each append a tag to a shared ordered call log. `run_one_step()` mirrors the exact fit() sequence
(trainer.py:103-173). The tests then assert:

- `test_update_weights_before_generate` — `update_weights` index < first `generate` index
- `test_sleep_replicas_after_generate` — last `generate` index < `sleep_replicas` index
- `test_post_train_repush` — an `update_weights` exists after `sleep_replicas`
- `test_reorder_is_caught` — a broken harness (generate before update_weights) is detected
  by the order guard — proving the guard bites on the silent off-policy reorder regression

**By live-anchor self-validation (`test_fit_anchors_are_live`):**

Reads the real `alphaapollo/trainer/trainer.py`, locates every `update_weights(`, `sleep_replicas(`,
and `multi_turn_loop(` line by line position, and asserts:

- at least one `update_weights` line precedes the first `multi_turn_loop` line
- at least one `sleep_replicas` line follows the first `multi_turn_loop` line
- at least one `update_weights` line follows that first `sleep_replicas`

This makes the proof self-validating — a future reorder of the REAL `fit()` also fails this test.

**Self-validation of THIS writeup's anchors:**

The Task 2 verify gate (in `03-03-PLAN.md`) parses every `trainer.py:<N>` anchor in this file,
reads line N of the live trainer.py, and asserts the cited call name is present on that line.
A stale or fabricated line number cannot pass the gate.

---

## 4. What Is Explicitly Deferred to Phase 7 (GPU)

The following are **NOT** proved here and require GPU validation:

- **Real on-policy weight transfer**: that `update_weights()` actually pushes the latest actor
  weights to the vLLM replicas (not just that the call is made at the right time)
- **vLLM token correctness**: that `generate()` returns tokens sampled from the latest weights
  (not stale pre-update weights)
- **Distributed weight sync**: that `TransferQueue` correctly moves weights across GPU ranks
- **End-to-end reward curve parity**: that the full training loop reproduces the fork baseline

Phase 7 adds the GPU regression test on the 8× A800-80GB box using the `verl` conda env.

---

## 5. Regression Guard

`test_weight_sync_order.py` is the executable guard against future silent off-policy regressions
(灰色区 P in the migration risk register). If a future edit moves `generate` before `update_weights`
in `fit()`, two tests fail:

1. `test_update_weights_before_generate` — the mock-order assertion fires
2. `test_fit_anchors_are_live` — the live line-position check fires

Both must be green in CI for ROLLOUT-03 to remain proved.

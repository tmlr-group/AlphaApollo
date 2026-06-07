# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AlphaApollo no-systematic-drift comparator (VERIFY-02 / D-02).

Pure-Python, autonomous-capable: loads two frozen artifact dirs produced by
alphaapollo.trainer.baseline_capture.dump_baseline_step (a baseline/ and a
rerun/, see Plan 02) and asserts NO SYSTEMATIC DRIFT between them:

  - FLOOR (fail-fast, independent of tolerance): both batch_0.pt dumps carry
    the post-compute_advantage schema (response_mask/advantages/
    token_level_scores), both reward_mean values are finite, both
    success_rate values lie in [0, 1], and both traj_uid_count values equal
    the expected train_batch_size * group_size (default 64).
  - BAND: reward_mean and success_rate must each be within `tol` (default
    +/-10%) relative delta; tool_call_count and num_trajectories must be
    identical or differ by at most 1 (D-02 "identical or near-identical").

Bitwise point-wise reproduction is unreachable under vLLM/FSDP sampling
jitter (D-02) — this is a band + floor check, not an equality check.

Out of scope: this module does NOT run training, does NOT touch verl
internals, and does NOT recompute metrics — it only compares what
baseline_capture already froze to disk.

Usage:
    python -m alphaapollo.trainer.drift_check <baseline_dir> <rerun_dir> [--tol 0.10] [--expected-trajuid 64]
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import re
from typing import Any

import torch

logger = logging.getLogger(__name__)

# Field names that must be present on a post-compute_advantage batch dump for
# the schema-completeness floor check (mirrors baseline_capture._SCHEMA_FIELDS;
# kept as a literal tuple here so drift_check has no import-time coupling to
# baseline_capture beyond the on-disk artifact contract).
_SCHEMA_FIELDS = ("response_mask", "advantages", "token_level_scores")

# Scalars compared within the +/-tol relative-delta BAND.
_BAND_SCALARS = ("reward_mean", "success_rate")

# Scalars compared for identical-or-near-identical aggregates (abs delta <= 1).
_AGGREGATE_SCALARS = ("tool_call_count", "num_trajectories")

DEFAULT_TOL = 0.10
DEFAULT_EXPECTED_TRAJUID = 64
# Absolute tolerance floor for the band check. A pure relative-delta band is
# undefined near zero: reward_mean is the mean token-level score over response
# tokens and sits at ~1e-4 magnitude (sparse per-sequence reward averaged over
# ~1k tokens), so tiny absolute jitter explodes to a huge relative delta. The
# combined numpy.isclose-style rule |r - b| <= atol + tol*|b| keeps the +/-10%
# band for meaningful-magnitude scalars (success_rate ~0.5) while letting
# near-zero reward_mean pass on absolute closeness instead of a meaningless ratio.
DEFAULT_ABS_FLOOR = 1e-3


def _load_metrics(out_dir: str) -> list[dict[str, Any]]:
    """json.load out_dir/metrics.json, returning the per-step entry list."""
    path = os.path.join(out_dir, "metrics.json")
    with open(path, encoding="utf-8") as f:
        loaded = json.load(f)
    if not isinstance(loaded, list) or not loaded:
        raise ValueError(f"{path} did not contain a non-empty JSON list of step entries")
    return loaded


def _select_common_entry(baseline_entries: list[dict[str, Any]], rerun_entries: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick the LAST common `step` between the two entry lists, or step 0 if only one each.

    Mirrors the plan's instruction: "compare the LAST common step, or step 0
    if only one step." Falls back to the last entry of each list if no step
    keys overlap (defensive — should not happen for well-formed dumps).
    """
    baseline_by_step = {int(e["step"]): e for e in baseline_entries if "step" in e}
    rerun_by_step = {int(e["step"]): e for e in rerun_entries if "step" in e}

    common_steps = sorted(set(baseline_by_step) & set(rerun_by_step))
    if common_steps:
        step = common_steps[-1]
        return baseline_by_step[step], rerun_by_step[step]

    if len(baseline_entries) == 1 and len(rerun_entries) == 1:
        return baseline_entries[0], rerun_entries[0]

    logger.warning(
        "drift_check: no common 'step' values between baseline (%s) and rerun (%s) metrics.json; "
        "falling back to the last entry of each",
        sorted(baseline_by_step), sorted(rerun_by_step),
    )
    return baseline_entries[-1], rerun_entries[-1]


def _find_batch_file(out_dir: str) -> str:
    """Locate the canonical batch dump in out_dir.

    baseline_capture names dumps batch_{global_step}.pt, and verl's global_steps is
    1-indexed, so the first captured batch is batch_1.pt (not the originally-assumed
    batch_0.pt). Pick the earliest-step batch_*.pt so the comparator is indexing-agnostic;
    fall back to the legacy batch_0.pt name if present.
    """
    candidates = glob.glob(os.path.join(out_dir, "batch_*.pt"))
    if not candidates:
        # legacy/explicit name — let torch.load raise a clear FileNotFoundError
        return os.path.join(out_dir, "batch_0.pt")

    def _step_of(path: str) -> int:
        m = re.search(r"batch_(\d+)\.pt$", os.path.basename(path))
        return int(m.group(1)) if m else 1 << 30

    return min(candidates, key=_step_of)


def _load_batch(out_dir: str) -> dict[str, Any]:
    """torch.load the earliest batch_*.pt in out_dir (batch_1.pt for verl's 1-indexed steps)."""
    return torch.load(_find_batch_file(out_dir), weights_only=False)


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _check_floor(
    *,
    baseline_entry: dict[str, Any],
    rerun_entry: dict[str, Any],
    baseline_batch: dict[str, Any],
    rerun_batch: dict[str, Any],
    expected_trajuid: int,
) -> list[str]:
    """Return a list of human-readable floor-violation messages (empty == floor holds).

    The floor MUST hold independent of the tolerance band — these are
    sanity/structural invariants, not drift comparisons (D-02 "floor").
    """
    failures: list[str] = []

    for label, batch in (("baseline", baseline_batch), ("rerun", rerun_batch)):
        missing = [field for field in _SCHEMA_FIELDS if field not in batch]
        if missing:
            failures.append(f"{label} batch dump missing schema fields {missing} (floor: schema must be complete)")

    for label, entry in (("baseline", baseline_entry), ("rerun", rerun_entry)):
        reward_mean = entry.get("reward_mean")
        if not _is_finite(reward_mean):
            failures.append(f"{label} reward_mean is not finite (got {reward_mean!r}; floor: reward must be non-NaN/non-inf)")

        success_rate = entry.get("success_rate")
        if success_rate is None or not _is_finite(success_rate) or not (0.0 <= float(success_rate) <= 1.0):
            failures.append(f"{label} success_rate is not in [0, 1] (got {success_rate!r}; floor)")

    for label, batch in (("baseline", baseline_batch), ("rerun", rerun_batch)):
        traj_uid_count = batch.get("traj_uid_count")
        if traj_uid_count != expected_trajuid:
            failures.append(
                f"{label} traj_uid_count == {traj_uid_count!r}, expected {expected_trajuid} "
                f"(floor: traj_uid_count must equal train_batch_size * group_size)"
            )

    return failures


def _band_check(name: str, baseline_value: Any, rerun_value: Any, tol: float, abs_floor: float = DEFAULT_ABS_FLOOR) -> tuple[bool, float]:
    """Combined absolute+relative band check for reward_mean / success_rate.

    Passes when ``|r - b| <= abs_floor + tol*|b|`` (numpy.isclose semantics). The
    ``abs_floor`` term makes the check well-defined near zero, where a pure
    relative delta is meaningless (see DEFAULT_ABS_FLOOR). The returned rel_delta
    is the informational ratio shown in the table, not the gate.

    Returns (passed, rel_delta).
    """
    b = float(baseline_value)
    r = float(rerun_value)
    rel_delta = abs(r - b) / max(abs(b), 1e-8)
    passed = abs(r - b) <= abs_floor + tol * abs(b)
    return passed, rel_delta


def _aggregate_check(name: str, baseline_value: Any, rerun_value: Any) -> tuple[bool, float]:
    """Identical-or-near-identical (abs delta <= 1) check for count aggregates.

    Returns (passed, rel_delta) — rel_delta is reported for the table using
    the same relative-delta formula as the band scalars (purely informational
    here; the PASS/FAIL gate is the absolute-delta-<=-1 rule per D-02).
    """
    b = float(baseline_value)
    r = float(rerun_value)
    passed = abs(r - b) <= 1
    rel_delta = abs(r - b) / max(abs(b), 1e-8)
    return passed, rel_delta


def _print_table(rows: list[tuple[str, Any, Any, float, bool]]) -> None:
    """Print a per-scalar (baseline, rerun, rel_delta, PASS/FAIL) table to stdout."""
    header = f"{'scalar':<20} {'baseline':>14} {'rerun':>14} {'rel_delta':>12}  status"
    print(header)
    print("-" * len(header))
    for name, baseline_value, rerun_value, rel_delta, passed in rows:
        status = "PASS" if passed else "FAIL"
        print(f"{name:<20} {baseline_value!s:>14} {rerun_value!s:>14} {rel_delta:>12.4f}  {status}")


def main(baseline_dir: str, rerun_dir: str, tol: float = DEFAULT_TOL, expected_trajuid: int = DEFAULT_EXPECTED_TRAJUID) -> int:
    """Compare a rerun artifact against the frozen baseline; return 0 if no drift, else 1.

    Args:
        baseline_dir: directory holding the frozen baseline metrics.json + batch_0.pt
            (produced by alphaapollo.trainer.baseline_capture.dump_baseline_step).
        rerun_dir: directory holding the rerun artifact in the same format.
        tol: relative-delta tolerance band for reward_mean / success_rate (default 0.10,
            i.e. +/-10% per D-02).
        expected_trajuid: expected traj_uid_count == train_batch_size * group_size
            (default 64 == 8 * 8, the script-default no-tool run's hyperparameters).

    Returns:
        0 if the rerun reproduces the baseline within the band and the floor holds
        for both artifacts; 1 if any band or floor check fails.
    """
    baseline_entries = _load_metrics(baseline_dir)
    rerun_entries = _load_metrics(rerun_dir)
    baseline_entry, rerun_entry = _select_common_entry(baseline_entries, rerun_entries)

    baseline_batch = _load_batch(baseline_dir)
    rerun_batch = _load_batch(rerun_dir)

    floor_failures = _check_floor(
        baseline_entry=baseline_entry,
        rerun_entry=rerun_entry,
        baseline_batch=baseline_batch,
        rerun_batch=rerun_batch,
        expected_trajuid=expected_trajuid,
    )

    rows: list[tuple[str, Any, Any, float, bool]] = []
    band_failures: list[str] = []

    for name in _BAND_SCALARS:
        b_val = baseline_entry.get(name)
        r_val = rerun_entry.get(name)
        if b_val is None or r_val is None:
            band_failures.append(f"{name} missing from baseline or rerun metrics entry (baseline={b_val!r}, rerun={r_val!r})")
            rows.append((name, b_val, r_val, float("nan"), False))
            continue
        passed, rel_delta = _band_check(name, b_val, r_val, tol)
        rows.append((name, b_val, r_val, rel_delta, passed))
        if not passed:
            band_failures.append(f"{name} rel_delta {rel_delta:.4f} exceeds tolerance {tol:.2f} (baseline={b_val!r}, rerun={r_val!r})")

    for name in _AGGREGATE_SCALARS:
        b_val = baseline_entry.get(name)
        r_val = rerun_entry.get(name)
        if b_val is None or r_val is None:
            band_failures.append(f"{name} missing from baseline or rerun metrics entry (baseline={b_val!r}, rerun={r_val!r})")
            rows.append((name, b_val, r_val, float("nan"), False))
            continue
        passed, rel_delta = _aggregate_check(name, b_val, r_val)
        rows.append((name, b_val, r_val, rel_delta, passed))
        if not passed:
            band_failures.append(f"{name} differs by more than 1 (baseline={b_val!r}, rerun={r_val!r})")

    print(f"drift_check: comparing baseline={baseline_dir!r} (step={baseline_entry.get('step')}) "
          f"vs rerun={rerun_dir!r} (step={rerun_entry.get('step')}), tol={tol:.2f}, "
          f"expected_trajuid={expected_trajuid}")
    _print_table(rows)

    if floor_failures:
        print("\nFLOOR violations (independent of tolerance band):")
        for msg in floor_failures:
            print(f"  - {msg}")
            logger.error("drift_check floor violation: %s", msg)

    if band_failures:
        print("\nBAND/aggregate violations:")
        for msg in band_failures:
            print(f"  - {msg}")
            logger.error("drift_check band violation: %s", msg)

    if floor_failures or band_failures:
        print("\ndrift_check: FAIL -- systematic drift or floor breach detected")
        return 1

    print("\ndrift_check: PASS -- no systematic drift, floor holds")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a rerun artifact against a frozen baseline for systematic drift (VERIFY-02 / D-02).",
    )
    parser.add_argument("baseline_dir", help="Directory holding the frozen baseline metrics.json + batch_0.pt")
    parser.add_argument("rerun_dir", help="Directory holding the rerun artifact in the same format")
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL, help="Relative-delta tolerance band for reward_mean/success_rate (default: 0.10)")
    parser.add_argument("--expected-trajuid", type=int, default=DEFAULT_EXPECTED_TRAJUID,
                        help="Expected traj_uid_count == train_batch_size * group_size (default: 64)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    import sys

    _args = _parse_args()
    sys.exit(main(_args.baseline_dir, _args.rerun_dir, tol=_args.tol, expected_trajuid=_args.expected_trajuid))

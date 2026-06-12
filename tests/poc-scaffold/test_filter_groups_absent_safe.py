"""ENTRY-04 regression gate: filter_groups=None absent-safe guard in rollout_loop.multi_turn_loop.

Locks the behavior introduced in ENTRY-04: when algorithm.filter_groups is None (the verl 0.9
AlgoConfig default), the multi_turn_loop enable-gate does NOT raise AttributeError — it treats
absent filter_groups as disabled (enable=False) and takes the vanilla branch.

Not verifiable GPU-free (honest): a real multi_turn_loop run requires model, vLLM, Ray actors.
Verifiable in this test: the filter_groups None-safe guard expression itself evaluates correctly
under OmegaConf config with filter_groups=None, matching the ppo_trainer_smoke.yaml acceptance
path for ENTRY-04. Also verifies that the OLD bare-attribute pattern raises AttributeError on
the None path (demonstrating why the guard is needed).

Run:  conda run -n verl pytest tests/poc-scaffold/test_filter_groups_absent_safe.py -q
or:   conda run -n verl python tests/poc-scaffold/test_filter_groups_absent_safe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Insert third_party/verl so `import verl` resolves from the submodule
sys.path.insert(0, str(REPO / "third_party/verl"))
# Insert REPO root so alphaapollo.* packages resolve
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from omegaconf import OmegaConf  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: build the minimal OmegaConf config objects used in rollout_loop.py
# ---------------------------------------------------------------------------

def _make_config_fg_none() -> object:
    """Config with algorithm.filter_groups=null — the smoke-yaml acceptance path."""
    return OmegaConf.create({
        "algorithm": {
            "filter_groups": None,
        },
    })


def _make_config_fg_enabled() -> object:
    """Config with algorithm.filter_groups.enable=True — positive control."""
    return OmegaConf.create({
        "algorithm": {
            "filter_groups": {
                "enable": True,
                "max_num_gen_batches": 4,
            },
        },
    })


def _make_config_fg_disabled() -> object:
    """Config with algorithm.filter_groups.enable=False — explicit disabled control."""
    return OmegaConf.create({
        "algorithm": {
            "filter_groups": {
                "enable": False,
                "max_num_gen_batches": 4,
            },
        },
    })


# ---------------------------------------------------------------------------
# Replicate the FIXED guard expression from rollout_loop.multi_turn_loop (ENTRY-04 fix).
# These functions must match the production code in rollout_loop.py identically.
# Any refactor of the guard expression there must be reflected here.
# ---------------------------------------------------------------------------

def _guarded_enable(config, is_train: bool = True) -> bool:
    """Mirror the Site-1 FIXED guard from rollout_loop.multi_turn_loop.

    Production code after ENTRY-04:
        fg = self.config.algorithm.get("filter_groups")
        if fg is not None and fg.get("enable", False) and is_train:
            ...  # dynamic branch
        else:
            ...  # vanilla branch (disabled)

    Returns True if the dynamic branch would be taken, False for vanilla.
    """
    fg = config.algorithm.get("filter_groups")
    return fg is not None and fg.get("enable", False) and is_train


def _guarded_max_try_count(config) -> object:
    """Mirror the Site-2 FIXED guard from rollout_loop.dynamic_multi_turn_loop.

    Production code after ENTRY-04:
        fg = self.config.algorithm.get("filter_groups") or {}
        max_try_count = fg.get("max_num_gen_batches")

    Returns the value of max_num_gen_batches, or None when filter_groups is absent.
    """
    fg = config.algorithm.get("filter_groups") or {}
    return fg.get("max_num_gen_batches")


# ---------------------------------------------------------------------------
# Demonstrating WHY the guard is needed: bare attribute access raises AttributeError
# ---------------------------------------------------------------------------

def test_bare_enable_read_raises_on_none():
    """Sanity-check: bare filter_groups.enable raises AttributeError when filter_groups is None.

    This test documents the pre-ENTRY-04 failure mode. When filter_groups is None,
    accessing .enable on None raises AttributeError. The ENTRY-04 guard prevents this.
    """
    config = _make_config_fg_none()
    with pytest.raises((AttributeError, Exception)):
        # Old broken code: self.config.algorithm.filter_groups.enable
        # OmegaConf will raise when attribute-accessing on a None node
        _ = config.algorithm.filter_groups.enable


# ---------------------------------------------------------------------------
# Core ENTRY-04 regression assertions
# ---------------------------------------------------------------------------

def test_filter_groups_none_enable_is_false_no_attribute_error():
    """filter_groups=None: guarded enable-gate evaluates False with no AttributeError (ENTRY-04 null path)."""
    config = _make_config_fg_none()
    try:
        result = _guarded_enable(config, is_train=True)
    except AttributeError as exc:
        pytest.fail(
            f"AttributeError raised on filter_groups=None path — ENTRY-04 guard missing or wrong: {exc}"
        )
    assert result is False, (
        f"Expected enable-gate to be False when filter_groups=None, got {result!r}"
    )


def test_filter_groups_none_max_try_count_no_attribute_error():
    """filter_groups=None: max_num_gen_batches read returns None with no AttributeError."""
    config = _make_config_fg_none()
    try:
        result = _guarded_max_try_count(config)
    except AttributeError as exc:
        pytest.fail(
            f"AttributeError raised on filter_groups=None max_try_count read — ENTRY-04 Site-2 guard missing: {exc}"
        )
    assert result is None, (
        f"Expected max_try_count to be None when filter_groups=None, got {result!r}"
    )


def test_filter_groups_enabled_positive_control():
    """filter_groups.enable=True: enable-gate evaluates True — dynamic branch still triggered (positive control)."""
    config = _make_config_fg_enabled()
    result = _guarded_enable(config, is_train=True)
    assert result is True, (
        f"Expected enable-gate to be True when filter_groups.enable=True, got {result!r}"
    )


def test_filter_groups_enabled_max_try_count_positive_control():
    """filter_groups.enable=True: max_num_gen_batches reads the correct value (positive control)."""
    config = _make_config_fg_enabled()
    result = _guarded_max_try_count(config)
    assert result == 4, (
        f"Expected max_try_count=4 when filter_groups.max_num_gen_batches=4, got {result!r}"
    )


def test_filter_groups_disabled_enable_is_false():
    """filter_groups.enable=False: enable-gate evaluates False — vanilla branch taken."""
    config = _make_config_fg_disabled()
    result = _guarded_enable(config, is_train=True)
    assert result is False, (
        f"Expected enable-gate to be False when filter_groups.enable=False, got {result!r}"
    )


def test_filter_groups_none_is_train_false_no_attribute_error():
    """filter_groups=None with is_train=False: also evaluates False with no AttributeError."""
    config = _make_config_fg_none()
    try:
        result = _guarded_enable(config, is_train=False)
    except AttributeError as exc:
        pytest.fail(f"AttributeError raised with is_train=False on None filter_groups: {exc}")
    assert result is False


def test_rollout_loop_no_bare_filter_groups_enable_read():
    """The rollout_loop source must NOT contain bare filter_groups.enable or filter_groups.max_num_gen_batches reads.

    Locks ENTRY-04: verifies that the production code has been patched to use the None-safe guard.
    A bare `self.config.algorithm.filter_groups.enable` would crash when filter_groups is None.
    """
    rollout_loop_path = (
        REPO / "alphaapollo/core/generation/multi_turn_rollout/rollout_loop.py"
    )
    src = rollout_loop_path.read_text()
    assert "self.config.algorithm.filter_groups.enable" not in src, (
        "rollout_loop.py still contains bare 'self.config.algorithm.filter_groups.enable' read "
        "at multi_turn_loop Site-1 — ENTRY-04 guard not applied. "
        "Replace with: fg = self.config.algorithm.get('filter_groups'); if fg is not None and fg.get('enable', False) ..."
    )
    assert "self.config.algorithm.filter_groups.max_num_gen_batches" not in src, (
        "rollout_loop.py still contains bare 'self.config.algorithm.filter_groups.max_num_gen_batches' read "
        "at dynamic_multi_turn_loop Site-2 — ENTRY-04 guard not applied. "
        "Replace with: fg = self.config.algorithm.get('filter_groups') or {}; max_try_count = fg.get('max_num_gen_batches')"
    )


# ---------------------------------------------------------------------------
# WR-01 regression: enable=True but max_num_gen_batches absent must fail-fast
# with a clear ValueError, NOT an opaque TypeError mid-rollout.
# ---------------------------------------------------------------------------

def _guarded_max_try_count_or_raise(config):
    """Mirror the FIXED Site-2 guard + WR-01 fail-fast from dynamic_multi_turn_loop.

    Production code after WR-01 fix:
        fg = self.config.algorithm.get("filter_groups") or {}
        max_try_count = fg.get("max_num_gen_batches")
        if max_try_count is None or max_try_count <= 0:
            raise ValueError(...)
    """
    fg = config.algorithm.get("filter_groups") or {}
    max_try_count = fg.get("max_num_gen_batches")
    if max_try_count is None or max_try_count <= 0:
        raise ValueError(
            "algorithm.filter_groups.enable=True requires "
            "algorithm.filter_groups.max_num_gen_batches to be a positive int"
        )
    return max_try_count


def test_wr01_enabled_without_max_num_gen_batches_raises_valueerror():
    """WR-01: enable=True but max_num_gen_batches absent -> ValueError, not TypeError."""
    config = OmegaConf.create({"algorithm": {"filter_groups": {"enable": True}}})
    with pytest.raises(ValueError, match="max_num_gen_batches"):
        _guarded_max_try_count_or_raise(config)


def test_wr01_enabled_with_null_max_num_gen_batches_raises_valueerror():
    """WR-01: enable=True with max_num_gen_batches=null -> ValueError, not TypeError."""
    config = OmegaConf.create(
        {"algorithm": {"filter_groups": {"enable": True, "max_num_gen_batches": None}}}
    )
    with pytest.raises(ValueError, match="max_num_gen_batches"):
        _guarded_max_try_count_or_raise(config)


def test_wr01_positive_max_num_gen_batches_passes():
    """WR-01 control: a positive max_num_gen_batches returns the value (no raise)."""
    config = _make_config_fg_enabled()
    assert _guarded_max_try_count_or_raise(config) == 4


def test_rollout_loop_wr01_fail_fast_present():
    """Source-lock: dynamic_multi_turn_loop raises ValueError on absent max_num_gen_batches."""
    src = (REPO / "alphaapollo/core/generation/multi_turn_rollout/rollout_loop.py").read_text()
    assert "max_try_count is None or max_try_count <= 0" in src, (
        "WR-01 fail-fast guard missing in rollout_loop.py dynamic_multi_turn_loop — "
        "enable=True with absent max_num_gen_batches would crash with an opaque TypeError."
    )


# ---------------------------------------------------------------------------
# ROBUST-03 regression: env_kwargs must be read non-destructively so the
# dynamic-sampling (DAPO) retry path can reset envs again on each resample.
# ---------------------------------------------------------------------------

def test_rollout_loop_env_kwargs_read_is_non_destructive():
    """Source-lock: env_kwargs is read with .get (non-destructive), not .pop.

    A destructive .pop('env_kwargs') consumes the key on the first rollout and yields
    None on every DAPO resample retry -> envs.reset(kwargs=None) -> TypeError.
    """
    src = (REPO / "alphaapollo/core/generation/multi_turn_rollout/rollout_loop.py").read_text()
    assert "non_tensor_batch.get('env_kwargs'" in src or \
           'non_tensor_batch.get("env_kwargs"' in src, (
        "rollout_loop.py must read env_kwargs with .get for DAPO retry safety (ROBUST-03)."
    )
    assert "non_tensor_batch.pop('env_kwargs'" not in src and \
           'non_tensor_batch.pop("env_kwargs"' not in src, (
        "rollout_loop.py still pops env_kwargs destructively — DAPO resample retries will "
        "crash on the second rollout (env_kwargs becomes None). Use .get instead (ROBUST-03)."
    )


def test_env_kwargs_get_survives_repeated_reads():
    """Behavioral: .get leaves the key intact across N reads (DAPO retry), .pop does not."""
    non_tensor_batch = {"env_kwargs": [{"question": "q0"}, {"question": "q1"}]}
    # Simulate 3 DAPO resample tries reading the same batch
    for _ in range(3):
        kwargs = non_tensor_batch.get("env_kwargs", None)
        assert kwargs is not None and len(kwargs) == 2
    # Contrast: a destructive pop would lose it after the first read
    scratch = {"env_kwargs": [{"question": "q0"}]}
    assert scratch.pop("env_kwargs", None) is not None
    assert scratch.pop("env_kwargs", None) is None  # gone on retry -> the WR/ROBUST crash


if __name__ == "__main__":
    import pytest as _pt
    raise SystemExit(_pt.main([__file__, "-q", "-p", "no:cacheprovider"]))

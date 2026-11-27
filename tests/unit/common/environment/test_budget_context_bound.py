# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Pin the shipped interaction budgets against the server context window.

The budgets are four numbers in three files -- `max_steps` and `max_tool_calls`
in the packaged environment config, `max_turns` and `sampling.max_tokens` in
each AIME preset -- plus one constant in the Environment. They are only safe
*together*: raising any one of them alone can push a single role-step episode
past `max_model_len`, at which point the server rejects the request and the
cell fails. Nothing else checks that relation, so this does.
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

from alphaapollo.tool_execution.environments.default import MAX_OBSERVATION_STREAM_BYTES
from alphaapollo.workflows.config import compose_config_mapping

_ROOT = Path(__file__).resolve().parents[4]
_EXAMPLES = _ROOT / "examples" / "math" / "aime" / "configs"
_ARMS = ("vanilla", "tool", "cli")

# The deployment these presets are written for. `/v1/models` on the AIME server
# reports this; a smaller window means smaller budgets, not a smaller cap.
MAX_MODEL_LEN = 65_536

# Reserved for the first-turn prompt, which the budgets never get to spend.
# Measured across `runs/viz_cli_tools` and `runs/viz_py_tools`: 387-2,449 tokens.
BASE_PROMPT_RESERVE = 2_500

# Bytes per token at the *dense* end of what `<tool_response>` payloads actually
# tokenize at: 1.72-5.48 on the two current tool runs, 1.64 at the densest ever
# recorded. The bound has to survive the dense end, so the average is not the
# number to use here.
OBSERVATION_BYTES_PER_TOKEN = 1.64

# The JSON envelope around both streams: keys, call/tool ids, artifact list, and
# the truncation markers themselves.
OBSERVATION_ENVELOPE_TOKENS = 150

# The largest *solver* completion the current tool-calling workload produces,
# across six cells and 34 role-steps with zero `finish_reason: length`.
# `max_tokens` below this would trade a rare context overflow for routine
# truncation, which is the worse failure -- a truncated solution is wrong every
# time it happens. The verifier is excluded deliberately: it runs one turn, is
# bounded separately, and is the only role measured to run away.
LARGEST_OBSERVED_SOLVER_COMPLETION = 3_754

# How much of the window must remain unspent in the worst case.
MIN_HEADROOM_FRACTION = 0.10


def _observation_tokens() -> int:
    """Worst-case tokens one retained tool result can add to the next prompt."""
    both_streams = 2 * MAX_OBSERVATION_STREAM_BYTES
    return math.ceil(both_streams / OBSERVATION_BYTES_PER_TOKEN) + OBSERVATION_ENVELOPE_TOKENS


def _packaged_environment_options() -> dict:
    text = (
        _ROOT / "alphaapollo" / "configs" / "shared" / "environment" / "default.yaml"
    ).read_text(encoding="utf-8")
    return yaml.safe_load(text)["options"]


def test_packaged_environment_budgets_are_the_raised_ones() -> None:
    """The Environment terminates the episode, so its budgets are the real ceiling."""
    options = _packaged_environment_options()
    assert options["max_steps"] == 8
    assert options["max_tool_calls"] == 6


def test_environment_step_budget_matches_the_runtime_turn_budget() -> None:
    """`max_steps` and `max_turns` are the same ceiling counted on two sides.

    The Environment stops the session at `max_steps` and the runtime stops
    generating at `max_turns`. If they disagree the lower one silently wins and
    the other number is a lie, so they are pinned equal.
    """
    max_steps = _packaged_environment_options()["max_steps"]
    for arm in _ARMS:
        raw = compose_config_mapping(_EXAMPLES / f"aime26_{arm}.yaml")
        assert raw["runtimes"]["solver"]["options"]["max_turns"] == max_steps, arm


def test_max_tokens_stays_above_the_largest_completion_this_workload_produced() -> None:
    """More turns must not be bought with routine truncation of the reply.

    The solver ceiling is the one the turn budget squeezes, so it is the one
    that has to clear the measured completions. The verifier is checked against
    the same floor even though it is set higher, because a future edit that
    aligns the two numbers must not silently drop below it.
    """
    for arm in _ARMS:
        raw = compose_config_mapping(_EXAMPLES / f"aime26_{arm}.yaml")
        for name, runtime in raw["runtimes"].items():
            max_tokens = runtime["options"]["sampling"]["max_tokens"]
            assert max_tokens > LARGEST_OBSERVED_SOLVER_COMPLETION, f"{arm}/{name}"


def test_worst_case_episode_fits_the_context_window_with_headroom() -> None:
    """The whole point: base prompt + every turn + every retained result fits.

    Each solver role opens its own Environment, so one role-step episode is the
    unit that has to fit. The tool-result term is what the observation cap in
    `projection.py` exists to bound -- without it a single 50KB stream is worth
    roughly 31,000 tokens and this assertion could not hold at any turn budget.
    """
    options = _packaged_environment_options()
    observation = _observation_tokens()
    budget_ceiling = int(MAX_MODEL_LEN * (1 - MIN_HEADROOM_FRACTION))

    for arm in _ARMS:
        raw = compose_config_mapping(_EXAMPLES / f"aime26_{arm}.yaml")
        solver = raw["runtimes"]["solver"]["options"]
        turn_cost = solver["max_turns"] * solver["sampling"]["max_tokens"]
        # A no-tool arm retains no results; the packaged budget still has to fit
        # the arms that do, which is why the term is not made conditional here.
        tool_cost = options["max_tool_calls"] * observation
        worst_case = BASE_PROMPT_RESERVE + turn_cost + tool_cost

        assert worst_case <= MAX_MODEL_LEN, (
            f"{arm}: worst case {worst_case} exceeds max_model_len {MAX_MODEL_LEN}"
        )
        assert worst_case <= budget_ceiling, (
            f"{arm}: worst case {worst_case} leaves less than "
            f"{MIN_HEADROOM_FRACTION:.0%} headroom under {MAX_MODEL_LEN}"
        )


def test_the_recorded_arithmetic_is_the_arithmetic_that_ships() -> None:
    """The comment blocks quote a total; drift between them and the configs is the bug.

    58,894 of 65,536 is the number written into
    `alphaapollo/configs/shared/environment/default.yaml` and each AIME preset. If a
    budget moves without the comments moving, this fails and names the new sum.
    """
    options = _packaged_environment_options()
    raw = compose_config_mapping(_EXAMPLES / "aime26_cli.yaml")
    solver = raw["runtimes"]["solver"]["options"]

    assert MAX_OBSERVATION_STREAM_BYTES == 1_024
    assert _observation_tokens() == 1_399
    assert solver["max_turns"] * solver["sampling"]["max_tokens"] == 48_000
    assert options["max_tool_calls"] * _observation_tokens() == 8_394

    worst_case = (
        BASE_PROMPT_RESERVE
        + solver["max_turns"] * solver["sampling"]["max_tokens"]
        + options["max_tool_calls"] * _observation_tokens()
    )
    assert worst_case == 58_894
    headroom = (MAX_MODEL_LEN - worst_case) / MAX_MODEL_LEN
    assert round(headroom * 100, 1) == 10.1

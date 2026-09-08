"""Contract tests for pinned official CALVIN LH-MTLC preparation.

Every test here runs on CPU without PyBullet, without the CALVIN corpus, and
without importing ``calvin_agent``. The single test that needs the real pinned
checkout is skipped when the submodule is not initialized.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.data_preprocess import read_prepared
from alphaapollo.data_preprocess.robotics import prepare_calvin as preparer
from alphaapollo.data_preprocess.robotics._prepare_calvin import checkout, provenance
from alphaapollo.data_preprocess.robotics._prepare_calvin.rows import (
    CALVIN_SUITE,
    CHAIN_LENGTH,
    OFFICIAL_CHAIN_DIGEST,
    OFFICIAL_EP_LEN,
    OFFICIAL_NUM_SEQUENCES,
    canonical_rows,
    enumeration_digest,
    require_private_chain,
)
from alphaapollo.data_preprocess.robotics.prepare_calvin import (
    PINNED_CALVIN_ENV_REVISION,
    PINNED_CALVIN_REVISION,
    main,
    prepare,
)
from alphaapollo.reasoning.robotics.planning import (
    EvaluationCoverage,
    EvaluationPlanRequest,
    PreparedRobotRow,
    build_episode_plan,
)
from alphaapollo.reasoning.robotics.profile import RobotEvaluationProfile, RobotSuiteProfile

_TASK_NAMES = (
    "open_drawer",
    "close_drawer",
    "move_slider_left",
    "turn_on_led",
    "lift_red_block_table",
    "push_into_drawer",
)
_INSTRUCTIONS = {
    "open_drawer": "pull the handle to open the drawer",
    "close_drawer": "push the handle to close the drawer",
    "move_slider_left": "push the sliding door to the left side",
    "turn_on_led": "press the button to turn on the led light",
    "lift_red_block_table": "grasp and lift the red block",
    "push_into_drawer": "slide the block that it falls into the drawer",
}
_CONDITION = {
    "led": 0,
    "lightbulb": 1,
    "slider": "right",
    "drawer": "closed",
    "red_block": "table",
    "blue_block": "slider_left",
    "pink_block": "slider_right",
    "grasped": 0,
}


def _chain(offset: int) -> tuple[str, ...]:
    names = list(_TASK_NAMES)
    return tuple(names[(offset + index) % len(names)] for index in range(CHAIN_LENGTH))


def _fake_enumeration(*, chains: int = 3) -> SimpleNamespace:
    sequences = [(dict(_CONDITION), _chain(index)) for index in range(chains)]

    def get_sequences(num_sequences: int) -> list[tuple[dict[str, object], tuple[str, ...]]]:
        assert num_sequences == chains
        return sequences

    return SimpleNamespace(
        get_sequences=get_sequences,
        task_names=_TASK_NAMES,
        validation_instructions=dict(_INSTRUCTIONS),
    )


def _patch_formal_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    chains: int = 3,
) -> provenance.CalvinSource:
    calvin_root = tmp_path / "calvin-source"
    calvin_root.mkdir()
    calvin_env_root = tmp_path / "calvin-env-source"
    calvin_env_root.mkdir()
    source = provenance.CalvinSource(
        calvin_root=calvin_root,
        calvin_revision=PINNED_CALVIN_REVISION,
        calvin_env_root=calvin_env_root,
        calvin_env_revision=PINNED_CALVIN_ENV_REVISION,
    )
    monkeypatch.setattr(preparer, "require_pinned_source", lambda: source)

    @contextmanager
    def fake_chain_enumeration(selected: Path) -> Iterator[SimpleNamespace]:
        assert selected == calvin_root
        yield _fake_enumeration(chains=chains)

    monkeypatch.setattr(preparer, "chain_enumeration", fake_chain_enumeration)
    return source


def test_public_module_is_a_thin_facade() -> None:
    assert preparer.__all__ == [
        "CALVIN_SUITE",
        "OFFICIAL_NUM_SEQUENCES",
        "PINNED_CALVIN_ENV_REVISION",
        "PINNED_CALVIN_REVISION",
        "prepare",
    ]


def test_environment_version_names_both_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _patch_formal_source(monkeypatch, tmp_path)
    assert source.environment_version == (
        f"calvin-{PINNED_CALVIN_REVISION}+calvin_env-{PINNED_CALVIN_ENV_REVISION}"
    )

    prepare(
        num_sequences=3,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )
    examples = read_prepared(CALVIN_SUITE, "v1", tmp_path / "prepared")
    assert all(
        example.env_payload["environment_version"] == source.environment_version
        for example in examples
    )
    assert all(
        example.env_payload["calvin_env_revision"] == PINNED_CALVIN_ENV_REVISION
        for example in examples
    )


def test_prepare_emits_one_row_per_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_formal_source(monkeypatch, tmp_path)

    prepared = prepare(
        num_sequences=3,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    examples = read_prepared(CALVIN_SUITE, "v1", tmp_path / "prepared")
    assert len(examples) == 3
    assert [example.env_payload["chain_index"] for example in examples] == [0, 1, 2]
    assert len({example.task_uid for example in examples}) == 3
    for example in examples:
        payload = example.env_payload
        assert payload["benchmark"] == "calvin"
        assert payload["eval_scene"] == "D"
        assert payload["ep_len"] == OFFICIAL_EP_LEN
        assert payload["instruction_source"] == "new_playtable_validation"
        assert len(payload["subtasks"]) == CHAIN_LENGTH
        assert len(payload["instructions"]) == CHAIN_LENGTH
        assert example.source_revision == PINNED_CALVIN_REVISION
        assert example.grader_id == "environment_success"
        assert example.group_id == CALVIN_SUITE

    manifest = json.loads(prepared.manifest_path.read_text(encoding="utf-8"))
    assert manifest["data_source"].startswith("calvin://pinned/")
    assert manifest["source_revision"] == PINNED_CALVIN_REVISION
    assert manifest["builder_name"] == "calvin"


def test_prepared_rows_never_publish_a_future_subtask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The policy must not see subtasks 2..5 before subtask 1 is attempted."""

    _patch_formal_source(monkeypatch, tmp_path)
    prepare(
        num_sequences=3,
        output_root=tmp_path / "prepared",
        output_format="jsonl",
    )

    public_rows = [
        json.loads(line)
        for line in (tmp_path / "prepared" / CALVIN_SUITE / "v1" / "public" / "test.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    payloads = {
        example.task_uid: example.env_payload
        for example in read_prepared(CALVIN_SUITE, "v1", tmp_path / "prepared")
    }
    assert public_rows

    for row in public_rows:
        payload = payloads[row["task_uid"]]
        assert row["statement"] == payload["instructions"][0]
        published = json.dumps(row)
        for name, instruction in zip(
            payload["subtasks"][1:],
            payload["instructions"][1:],
            strict=True,
        ):
            assert name not in published
            assert instruction not in published


def test_prepared_chains_plan_as_distinct_single_initial_state_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise disk publication, reload and planning with constructed chains."""
    _patch_formal_source(monkeypatch, tmp_path)
    prepare(num_sequences=3, output_root=tmp_path, output_format="jsonl")
    examples = read_prepared(CALVIN_SUITE, "v1", tmp_path)
    rows = []
    for example in examples:
        metadata = dict(example.env_payload)
        rows.append(
            PreparedRobotRow(
                input_id=example.task_uid,
                problem=example.statement,
                instruction=example.statement,
                benchmark=metadata.pop("benchmark"),
                environment_version=metadata.pop("environment_version"),
                backend_metadata=metadata,
            )
        )
    # Diagnostic fixture only: #444 does not ship the official runtime Profile.
    profile = RobotEvaluationProfile(
        profile_id="calvin_planning_test",
        authority_revision="test",
        benchmark="calvin",
        benchmark_revision=PINNED_CALVIN_REVISION,
        rollouts_per_task=1,
        numpy_seed=0,
        simulator_seed=0,
        simulator_seed_scope="task_environment",
        camera_height=200,
        camera_width=200,
        settling_action=(0.0,) * 7,
        settling_steps=1,
        prediction_horizon=10,
        replan_steps=5,
        invalid_episode_retries=0,
        initial_state_selection="rollout_index_mod_available",
        suites=(RobotSuiteProfile(CALVIN_SUITE, task_count=3, policy_horizon=1800),),
        success_metric="backend_task_success",
    )
    request = EvaluationPlanRequest(
        run_id="calvin-test",
        requested_scope="diagnostic",
        profile=profile,
        coverage=EvaluationCoverage(suites=(CALVIN_SUITE,)),
        rows=rows,
        driver_identity="test",
    )
    plan = build_episode_plan(request)
    assert len(plan) == 3
    for index, episode in enumerate(plan):
        metadata = episode.task.backend_metadata
        assert metadata["task_index"] == metadata["chain_index"] == index
        assert metadata["task_name"] == f"chain_{index:04d}"
        assert episode.initial_state_index == 0
        assert "initial_state_index" not in metadata
        assert dict(metadata["initial_condition"]) == _CONDITION
        assert tuple(metadata["subtasks"]) == _chain(index)
        assert episode.task.instruction == _INSTRUCTIONS[_chain(index)[0]]
    assert len({episode.task_uid for episode in plan}) == 3
    selected = build_episode_plan(
        EvaluationPlanRequest(
            run_id="calvin-selected",
            requested_scope="diagnostic",
            profile=profile,
            coverage=EvaluationCoverage(
                suites=(CALVIN_SUITE,), tasks=(f"{CALVIN_SUITE}:1:chain_0001",)
            ),
            rows=rows,
            driver_identity="test",
        )
    )
    assert len(selected) == 1
    assert selected[0].task.backend_metadata["chain_index"] == 1


def test_builder_version_rejects_reuse_of_pre_identity_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_formal_source(monkeypatch, tmp_path)
    with monkeypatch.context() as old_builder:
        old_builder.setattr(preparer, "BUILDER_VERSION", "1")
        prepare(num_sequences=3, output_root=tmp_path, output_format="jsonl")
    with pytest.raises(ValueError, match="(?i)fingerprint|builder|match"):
        prepare(num_sequences=3, output_root=tmp_path, output_format="jsonl")


def test_require_private_chain_refuses_a_leaking_statement() -> None:
    instructions = ["open the drawer", "close the drawer"]
    with pytest.raises(ValueError, match="exactly the first subtask instruction"):
        require_private_chain(
            statement="open the drawer then close the drawer",
            source_record_id="calvin_lh_mtlc:0:digest",
            subtasks=["open_drawer", "close_drawer"],
            instructions=instructions,
        )


def test_require_private_chain_refuses_a_leaking_record_id() -> None:
    with pytest.raises(ValueError, match="must not spell out the chain"):
        require_private_chain(
            statement="open the drawer",
            source_record_id="calvin_lh_mtlc:0:open_drawer:close_drawer",
            subtasks=["open_drawer", "close_drawer"],
            instructions=["open the drawer", "close the drawer"],
        )


def test_canonical_rows_refuses_a_malformed_chain() -> None:
    enumeration = _fake_enumeration(chains=1)
    enumeration.get_sequences = lambda count: [(dict(_CONDITION), ("open_drawer",))]
    with pytest.raises(RuntimeError, match="holds 1 subtasks"):
        canonical_rows(enumeration, num_sequences=1)


def test_canonical_rows_refuses_an_unknown_subtask() -> None:
    enumeration = _fake_enumeration(chains=1)
    enumeration.get_sequences = lambda count: [
        (
            dict(_CONDITION),
            ("open_drawer", "fly_away", "turn_on_led", "close_drawer", "push_into_drawer"),
        )
    ]
    with pytest.raises(RuntimeError, match="unknown subtasks"):
        canonical_rows(enumeration, num_sequences=1)


def test_canonical_rows_refuses_a_repeated_subtask() -> None:
    enumeration = _fake_enumeration(chains=1)
    enumeration.get_sequences = lambda count: [
        (
            dict(_CONDITION),
            ("open_drawer", "open_drawer", "turn_on_led", "close_drawer", "push_into_drawer"),
        )
    ]
    with pytest.raises(RuntimeError, match="repeats a subtask"):
        canonical_rows(enumeration, num_sequences=1)


def test_canonical_rows_refuses_an_incomplete_initial_condition() -> None:
    enumeration = _fake_enumeration(chains=1)
    enumeration.get_sequences = lambda count: [({"led": 0}, _chain(0))]
    with pytest.raises(ValueError, match="initial condition declares"):
        canonical_rows(enumeration, num_sequences=1)


def test_official_chain_count_is_gated_by_the_committed_digest() -> None:
    """A thousand-chain build that is not the official list must fail loudly."""

    sequences = [(dict(_CONDITION), _chain(index)) for index in range(OFFICIAL_NUM_SEQUENCES)]
    enumeration = SimpleNamespace(
        get_sequences=lambda count: sequences,
        task_names=_TASK_NAMES,
        validation_instructions=dict(_INSTRUCTIONS),
    )
    with pytest.raises(RuntimeError, match="different official chain list"):
        canonical_rows(enumeration, num_sequences=OFFICIAL_NUM_SEQUENCES)


def test_canonical_rows_refuses_a_short_enumeration() -> None:
    enumeration = _fake_enumeration(chains=3)
    enumeration.get_sequences = lambda count: []
    with pytest.raises(RuntimeError, match="enumerated 0 chains"):
        canonical_rows(enumeration, num_sequences=3)


def test_cli_prepares_and_reports_the_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_formal_source(monkeypatch, tmp_path)
    exit_code = main(
        [
            "--num-sequences",
            "3",
            "--output-root",
            str(tmp_path / "prepared"),
            "--format",
            "jsonl",
        ]
    )
    assert exit_code == 0
    printed = capsys.readouterr().out.strip()
    assert printed.endswith(str(Path(CALVIN_SUITE) / "v1"))


def test_cli_refuses_multiple_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_formal_source(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        main(["--splits", "test,train", "--output-root", str(tmp_path / "prepared")])


def test_upstream_temp_seed_is_executed_from_the_pinned_source(tmp_path: Path) -> None:
    (tmp_path / "utils.py").write_text(
        "import contextlib\n"
        "@contextlib.contextmanager\n"
        "def temp_seed(seed):\n"
        "    state = np.random.get_state()\n"
        "    np.random.seed(seed)\n"
        "    try:\n"
        "        yield\n"
        "    finally:\n"
        "        np.random.set_state(state)\n",
        encoding="utf-8",
    )
    import numpy as np

    temp_seed = checkout._upstream_temp_seed(tmp_path)
    np.random.seed(1234)
    outside_before = np.random.random()
    np.random.seed(1234)
    with temp_seed(0):
        inside = np.random.random()
    # The contextmanager must restore the caller's stream, not leak seed 0.
    assert np.random.random() != inside
    np.random.seed(1234)
    assert np.random.random() == outside_before


def test_temp_seed_shim_refuses_an_unexpected_upstream_decorator(tmp_path: Path) -> None:
    (tmp_path / "utils.py").write_text(
        "def cached(fn):\n    return fn\n\n@cached\ndef temp_seed(seed):\n    yield\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="unexpected decorators"):
        checkout._upstream_temp_seed(tmp_path)


def test_temp_seed_shim_requires_the_definition(tmp_path: Path) -> None:
    (tmp_path / "utils.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="defines no temp_seed"):
        checkout._upstream_temp_seed(tmp_path)


def test_chain_enumeration_refuses_a_preloaded_calvin_agent_namespace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "calvin_models" / "calvin_agent" / "evaluation").mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "calvin_agent", SimpleNamespace())
    monkeypatch.setattr(checkout.multiprocessing, "get_start_method", lambda **_: "fork")
    with (
        pytest.raises(RuntimeError, match="already imported"),
        checkout.chain_enumeration(tmp_path),
    ):
        pass  # pragma: no cover - the context manager must not open


def test_chain_enumeration_requires_the_evaluation_package(tmp_path: Path) -> None:
    with (
        pytest.raises(RuntimeError, match="no evaluation package"),
        checkout.chain_enumeration(tmp_path),
    ):
        pass  # pragma: no cover - the context manager must not open


def test_vendored_simulator_checkout_is_refused(tmp_path: Path) -> None:
    calvin_root = tmp_path / "calvin"
    vendored = calvin_root / "calvin_env" / "calvin_env"
    vendored.mkdir(parents=True)
    (vendored / "__init__.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="pins the simulator separately"):
        provenance._refuse_vendored_simulator(calvin_root)


def test_deinitialized_vendored_simulator_is_accepted(tmp_path: Path) -> None:
    calvin_root = tmp_path / "calvin"
    (calvin_root / "calvin_env").mkdir(parents=True)
    provenance._refuse_vendored_simulator(calvin_root)


_PINNED_CHECKOUT = provenance.CALVIN_ROOT / "calvin_models" / "calvin_agent" / "evaluation"


@pytest.mark.skipif(
    not _PINNED_CHECKOUT.is_dir() or checkout.multiprocessing.get_start_method() != "fork",
    reason="official enumeration requires initialized third_party/calvin and fork",
)
def test_official_enumeration_matches_the_committed_golden_digest() -> None:
    """Pin determinism of the official 1,000 chains without a simulator."""

    with checkout.chain_enumeration(provenance.CALVIN_ROOT) as enumeration:
        assert len(enumeration.task_names) == 34
        assert len(enumeration.validation_instructions) == 34
        bounded = replace(
            enumeration,
            get_sequences=lambda count: enumeration.get_sequences(count, num_workers=2),
        )
        rows = canonical_rows(bounded, num_sequences=OFFICIAL_NUM_SEQUENCES)

    assert len(rows) == OFFICIAL_NUM_SEQUENCES
    assert enumeration_digest(rows) == OFFICIAL_CHAIN_DIGEST
    # The leaderboard labels LH-MTLC "(32 tasks)"; the seeded chains use all 34.
    assert len({name for row in rows for name in row["subtasks"]}) == 34
    # Upstream samples each initial condition's chains independently and does not
    # deduplicate across conditions, so a subtask tuple can repeat. Identity must
    # therefore keep the chain index; content alone would collide.
    assert len({tuple(row["subtasks"]) for row in rows}) < len(rows)
    assert len({row["source_record_id"] for row in rows}) == len(rows)

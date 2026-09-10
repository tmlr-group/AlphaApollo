"""Generator contracts: output location, seed derivation, canonical rows.

The paths that reach the simulator are driven through a stub of the four
upstream names the generator imports (see ``_Runtime`` below), so the whole
module is covered without robocasa installed.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

from alphaapollo.data_preprocess.robotics import generate_robocasa_snapshot as gen
from alphaapollo.data_preprocess.robotics.prepare_robocasa import SNAPSHOT_PATH


def test_default_output_is_the_committed_snapshot_path() -> None:
    """One owner: a regeneration must overwrite the committed file, not a copy.

    The generator used to recompute the path one directory off, leaving a
    stageable stray file while the committed snapshot stayed untouched
    (review finding on #256). ``snapshots/`` also has to stay inside the
    robotics package, so the two modules that own the data reach it without
    climbing out of their own package.
    """

    assert gen.DEFAULT_OUTPUT == SNAPSHOT_PATH
    assert gen.DEFAULT_OUTPUT.name == "robocasa365_target50.jsonl"
    assert gen.DEFAULT_OUTPUT.parent.name == "snapshots"
    assert gen.DEFAULT_OUTPUT.parent.parent == Path(gen.__file__).resolve().parent


def test_scenario_seed_is_stable_and_sensitive_to_every_input() -> None:
    first = gen._scenario_seed(42, "AddIceCubes", 0)
    assert first == gen._scenario_seed(42, "AddIceCubes", 0)
    assert first != gen._scenario_seed(42, "AddIceCubes", 1)
    assert first != gen._scenario_seed(42, "AddMarshmallow", 0)
    assert first != gen._scenario_seed(43, "AddIceCubes", 0)
    assert 0 <= first < 2**31


def test_canonical_row_is_sorted_and_lossless_round_trip() -> None:
    row = {
        "id": "x-000",
        "suite": "atomic_seen",
        "task_name": "T",
        "instruction": "do it",
        "layout_id": 2,
        "style_id": 3,
        "obj_instance_split": "pretrain",
        "simulator_seed": 4,
        "horizon": 9,
    }
    rendered = gen._canonical_row(row)
    assert rendered == json.dumps(row, sort_keys=True, ensure_ascii=False)
    assert json.loads(rendered) == row


def test_known_unbuildable_covers_the_base_classes() -> None:
    assert gen.KNOWN_UNBUILDABLE == frozenset(
        {"ManipulateLowerDoor", "OpenDropDownDoor", "CloseDropDownDoor", "Kitchen"}
    )


def test_write_meta_records_the_run_it_was_given(tmp_path: Path) -> None:
    """The sidecar describes this run, not the module's defaults.

    It used to hardcode ``GENERATOR_SEED`` and a pair of pinned shas, so
    ``--seed 7`` produced rows the sidecar's own documented seed rule could
    not reproduce from the seed the sidecar recorded (#256 review).
    """

    meta_path = tmp_path / "snap.meta.json"

    gen._write_meta(
        meta_path,
        [{"task_name": "Beta"}, {"task_name": "Alpha"}],
        seed=7,
        task_set="target50",
        scene_split="target",
        scenarios_per_task=3,
        upstream_pins={"robocasa": "1.0.1+abc1234", "robosuite": gen.UNRESOLVED_PIN},
        env_default_tasks=["Beta"],
    )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["row_count"] == 2
    assert meta["horizon_env_default"] == ["Beta"]
    protocol = meta["protocol"]
    assert protocol["version"] == 2
    assert protocol["generator_seed"] == 7
    assert protocol["task_set"] == "target50"
    assert protocol["scene_split"] == "target"
    assert protocol["scenarios_per_task"] == 3
    assert meta["upstream_pins"] == {
        "robocasa": "1.0.1+abc1234",
        "robosuite": gen.UNRESOLVED_PIN,
    }
    for key in ("artifact", "protocol", "upstream_pins", "procedure", "horizon_source"):
        assert meta[key]


# --- robocasa runtime stub -------------------------------------------------
#
# CONSTRUCTED, not captured: it reproduces the shape of the upstream names
# the generator calls, not MuJoCo's physics. That is enough to drive every
# generator path -- the registry lookup, the two-phase build, the truncation
# refusal, --check, and main() -- on a machine with no simulator, and it is
# all any of them read. It does not cover whether a real scene builds or what
# a real ep_meta says; `--check` against the runtime is what covers that.

_OBJECTS = ("mug", "kettle", "bowl")


class _FakeEnv:
    """The subset of a robocasa env the generator touches."""

    def __init__(self, env_name: str, layout_id: int, style_id: int, seed: int) -> None:
        self.env_name = env_name
        self.layout_id = layout_id
        self.style_id = style_id
        self.seed = seed
        self.horizon = 500
        self.closed = False

    def reset(self) -> None:
        return None

    def get_ep_meta(self) -> dict[str, str]:
        if self.env_name == "SilentTask":
            return {"lang": "   "}
        return {"lang": f"move the {_OBJECTS[self.seed % len(_OBJECTS)]} for {self.env_name}"}

    def close(self) -> None:
        self.closed = True


class _Runtime:
    """Records every ``create_env`` call so the two phases stay observable."""

    def __init__(self, tasks: Sequence[str], *, failing: Sequence[str] = ()) -> None:
        self.tasks = {name: object() for name in tasks}
        self.failing = set(failing)
        self.diverge_pinned = False
        self.calls: list[dict] = []
        self.envs: list[_FakeEnv] = []
        self.atomic = {"AlphaTask": {"horizon": 350}}
        self.composite = {"BetaTask": {"horizon": 900}}
        self.target_tasks = {
            "atomic_seen": ["AlphaTask"],
            "composite_seen": ["BetaTask"],
            "composite_unseen": [],
        }
        self.task_set_registry = {
            "target50": ["AlphaTask", "BetaTask", "GammaTask"],
            "all_tasks": ["AlphaTask", "BetaTask", "GammaTask"],
        }

    def create_env(
        self,
        *,
        env_name: str,
        seed: int,
        render_onscreen: bool,
        split=None,
        obj_instance_split=None,
        layout_and_style_ids=None,
    ) -> _FakeEnv:
        self.calls.append(
            {
                "env_name": env_name,
                "seed": seed,
                "split": split,
                "obj_instance_split": obj_instance_split,
                "layout_and_style_ids": layout_and_style_ids,
            }
        )
        if env_name in self.failing:
            raise RuntimeError(f"{env_name} is not instantiable")
        if layout_and_style_ids is None:
            layout_id, style_id = seed % 9 + 1, seed % 11 + 1
        else:
            (layout_id, style_id) = layout_and_style_ids[0]
            if self.diverge_pinned:
                style_id += 100
        env = _FakeEnv(env_name, layout_id, style_id, seed)
        self.envs.append(env)
        return env


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> _Runtime:
    stub = _Runtime(["AlphaTask", "BetaTask", "GammaTask"], failing=[])
    package = ModuleType("robocasa")
    package.__path__ = []  # type: ignore[attr-defined]
    package.__version__ = "1.0.1"  # type: ignore[attr-defined]
    utils = ModuleType("robocasa.utils")
    utils.__path__ = []  # type: ignore[attr-defined]
    env_utils = ModuleType("robocasa.utils.env_utils")
    env_utils.create_env = stub.create_env  # type: ignore[attr-defined]
    dataset_registry = ModuleType("robocasa.utils.dataset_registry")
    dataset_registry.ATOMIC_TASK_DATASETS = stub.atomic  # type: ignore[attr-defined]
    dataset_registry.COMPOSITE_TASK_DATASETS = stub.composite  # type: ignore[attr-defined]
    dataset_registry.TARGET_TASKS = stub.target_tasks  # type: ignore[attr-defined]
    dataset_registry.TASK_SET_REGISTRY = stub.task_set_registry  # type: ignore[attr-defined]
    for name, module in (
        ("robocasa", package),
        ("robocasa.utils", utils),
        ("robocasa.utils.env_utils", env_utils),
        ("robocasa.utils.dataset_registry", dataset_registry),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return stub


def test_official_horizon_prefers_the_registry_over_the_env_default(runtime: _Runtime) -> None:
    assert gen._official_horizon("AlphaTask") == 350
    assert gen._official_horizon("BetaTask") == 900
    # No entry in either registry: the caller falls back to the env default.
    assert gen._official_horizon("GammaTask") is None


def test_suite_tags_follow_the_official_target50_partition(runtime: _Runtime) -> None:
    tags = gen._suite_tags()

    assert tags == {"AlphaTask": "atomic_seen", "BetaTask": "composite_seen"}
    assert gen._task_set_names("target50") == ["AlphaTask", "BetaTask", "GammaTask"]


def test_replay_row_pins_pair_and_pool_and_records_that_build(runtime: _Runtime) -> None:
    row = gen._replay_row("AlphaTask", 3, 7, "pretrain", 11, 2, "atomic_seen")

    # split stays None so the pinned pair survives; the object pool rides
    # along as obj_instance_split (#418).
    assert runtime.calls == [
        {
            "env_name": "AlphaTask",
            "seed": 11,
            "split": None,
            "obj_instance_split": "pretrain",
            "layout_and_style_ids": [(3, 7)],
        }
    ]
    assert row == {
        "id": "AlphaTask-002",
        "suite": "atomic_seen",
        "task_name": "AlphaTask",
        "layout_id": 3,
        "style_id": 7,
        "obj_instance_split": "pretrain",
        "simulator_seed": 11,
        "instruction": "move the bowl for AlphaTask",
        "horizon": 350,
    }
    assert all(env.closed for env in runtime.envs)


def test_replay_row_falls_back_to_the_env_horizon(runtime: _Runtime) -> None:
    row = gen._replay_row("GammaTask", 1, 1, "pretrain", 4, 0, "target50")
    assert row["horizon"] == 500
    assert row["suite"] == "target50"


def test_replay_row_refuses_an_empty_instruction(runtime: _Runtime) -> None:
    with pytest.raises(ValueError, match="empty language instruction"):
        gen._replay_row("SilentTask", 1, 1, "pretrain", 1, 0, "atomic_seen")
    assert all(env.closed for env in runtime.envs)


def test_build_row_samples_the_pair_then_replays_it(runtime: _Runtime) -> None:
    seed = gen._scenario_seed(42, "AlphaTask", 0)
    row = gen._build_row("AlphaTask", "atomic_seen", "pretrain", 42, 0)

    # Phase one samples on the split; phase two replays the sampled pair
    # verbatim with the pool pinned.
    assert runtime.calls[0]["split"] == "pretrain"
    assert runtime.calls[0]["layout_and_style_ids"] is None
    assert runtime.calls[1]["split"] is None
    assert runtime.calls[1]["obj_instance_split"] == "pretrain"
    assert runtime.calls[1]["layout_and_style_ids"] == [(seed % 9 + 1, seed % 11 + 1)]
    assert (row["layout_id"], row["style_id"]) == (seed % 9 + 1, seed % 11 + 1)
    assert row["simulator_seed"] == seed


def test_build_row_refuses_a_replay_that_diverges_from_the_sampled_pair(
    runtime: _Runtime,
) -> None:
    """A build that silently discards the pinned pair would record a scene
    nobody sampled, and every later --check would keep blessing the
    divergence — generation itself must refuse the row.
    """

    runtime.diverge_pinned = True

    with pytest.raises(ValueError, match="refusing to record a divergent scene"):
        gen._build_row("AlphaTask", "atomic_seen", "pretrain", 42, 0)


def test_generate_rows_covers_the_task_set_per_scenario(runtime: _Runtime) -> None:
    rows = gen.generate_rows(seed=7, scenarios_per_task=2)

    assert [row["id"] for row in rows] == [
        "AlphaTask-000",
        "AlphaTask-001",
        "BetaTask-000",
        "BetaTask-001",
        "GammaTask-000",
        "GammaTask-001",
    ]
    assert all(
        row["simulator_seed"]
        == gen._scenario_seed(7, row["task_name"], int(row["id"].rsplit("-", 1)[1]))
        for row in rows
    )
    # Registry horizons are task-specific; a constant horizon column means
    # the official registry lookup was lost (#256).
    assert len({row["horizon"] for row in rows}) > 1


def test_generate_rows_honors_the_limit(runtime: _Runtime) -> None:
    rows = gen.generate_rows(limit=1, scenarios_per_task=1)
    assert [row["task_name"] for row in rows] == ["AlphaTask"]


def test_generate_rows_refuses_a_truncated_suite(runtime: _Runtime) -> None:
    """One failure must void the run, not shrink the suite."""

    runtime.failing.add("BetaTask")
    with pytest.raises(RuntimeError, match="refusing to write a truncated suite"):
        gen.generate_rows(scenarios_per_task=1)


def test_generate_rows_refuses_an_unknown_split(runtime: _Runtime) -> None:
    with pytest.raises(ValueError, match="pretrain' or 'target'"):
        gen.generate_rows(scene_split="everything", scenarios_per_task=1)


def _write_pair(
    directory: Path,
    rows: list[dict],
    *,
    scenarios_per_task: int = 1,
    seed: int = gen.GENERATOR_SEED,
) -> Path:
    """Write a snapshot beside the sidecar it must be checked against."""

    snapshot = directory / "snap.jsonl"
    snapshot.write_text("".join(f"{gen._canonical_row(row)}\n" for row in rows), encoding="utf-8")
    gen._write_meta(
        snapshot.with_suffix(".meta.json"),
        rows,
        seed=seed,
        task_set=gen.DEFAULT_TASK_SET,
        scene_split=gen.DEFAULT_SPLIT,
        scenarios_per_task=scenarios_per_task,
        upstream_pins={},
        env_default_tasks=[],
    )
    return snapshot


def test_check_accepts_rows_that_reconstruct(runtime: _Runtime, tmp_path: Path) -> None:
    snapshot = _write_pair(tmp_path, gen.generate_rows(scenarios_per_task=1))

    assert gen._check(snapshot) == 0


@pytest.mark.parametrize("version", [None, 1, 3, "2", 2.0, True])
def test_check_rejects_unsupported_protocol_before_rebuilding(
    runtime: _Runtime,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    version: object,
) -> None:
    snapshot = _write_pair(tmp_path, gen.generate_rows(scenarios_per_task=1))
    sidecar = snapshot.with_suffix(".meta.json")
    meta = json.loads(sidecar.read_text())
    if version is None:
        meta["protocol"].pop("version", None)
    else:
        meta["protocol"]["version"] = version
    sidecar.write_text(json.dumps(meta))
    monkeypatch.setattr(gen, "_registry", lambda: pytest.fail("must refuse before loading runtime"))

    assert gen._check(snapshot) == 1
    assert "protocol.version" in capsys.readouterr().err


def test_check_names_regeneration_when_the_snapshot_is_absent(
    runtime: _Runtime, tmp_path: Path
) -> None:
    assert gen._check(tmp_path / "absent.jsonl") == 1


def test_check_refuses_a_snapshot_without_its_sidecar(runtime: _Runtime, tmp_path: Path) -> None:
    """Without the sidecar the seed rule and task coverage silently vanish;
    the pair is regenerated together or not checked.
    """

    snapshot = tmp_path / "snap.jsonl"
    rows = gen.generate_rows(scenarios_per_task=1)
    snapshot.write_text("".join(f"{gen._canonical_row(row)}\n" for row in rows), encoding="utf-8")

    assert gen._check(snapshot) == 1


def test_check_refuses_an_edited_row(runtime: _Runtime, tmp_path: Path) -> None:
    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["instruction"] = "something the runtime never said"

    # The pair writer matters: without the sidecar, _check stops at the
    # missing-sidecar gate and this test would pass vacuously.
    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_a_dropped_task_or_short_suite(runtime: _Runtime, tmp_path: Path) -> None:
    rows = gen.generate_rows(scenarios_per_task=1)
    for trimmed in (rows[:-1], rows[:-2]):
        snapshot = tmp_path / "snap.jsonl"
        snapshot.write_text(
            "".join(f"{gen._canonical_row(row)}\n" for row in trimmed), encoding="utf-8"
        )
        gen._write_meta(
            snapshot.with_suffix(".meta.json"),
            trimmed,
            seed=gen.GENERATOR_SEED,
            task_set=gen.DEFAULT_TASK_SET,
            scene_split=gen.DEFAULT_SPLIT,
            scenarios_per_task=1,
            upstream_pins={},
            env_default_tasks=[],
        )

        # A dropped row makes the per-task counts non-uniform; a dropped
        # task leaves uniform counts behind, so the sidecar's task set is
        # what must catch it.
        assert gen._check(snapshot) == 1


def test_check_refuses_an_empty_snapshot(runtime: _Runtime, tmp_path: Path) -> None:
    snapshot = tmp_path / "snap.jsonl"
    snapshot.write_text("\n", encoding="utf-8")

    assert gen._check(snapshot) == 1


def test_check_refuses_a_malformed_row_id(runtime: _Runtime, tmp_path: Path) -> None:
    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["id"] = "no-scenario-suffix"

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_a_row_from_another_split(runtime: _Runtime, tmp_path: Path) -> None:
    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["obj_instance_split"] = "target"

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_a_smuggled_extra_field(runtime: _Runtime, tmp_path: Path) -> None:
    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["note"] = "a field the runtime never produced"

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_a_smuggled_null_field(runtime: _Runtime, tmp_path: Path) -> None:
    """A null smuggle compares equal to an absent key under .get(); the
    key-set comparison is what must catch it.
    """

    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["note"] = None

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_a_retagged_suite(runtime: _Runtime, tmp_path: Path) -> None:
    """The suite tag is re-derived, not echoed: a retag would route a task's
    scenarios into the wrong suite dataset.
    """

    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["suite"] = "composite_unseen"

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_duplicate_rows_replacing_a_scenario(
    runtime: _Runtime, tmp_path: Path
) -> None:
    """The reviewer's exact example: two copies of one scenario and a hole
    where another used to be still count uniform per task, so counts alone
    would bless the replacement (PR #434 review).
    """

    rows = gen.generate_rows(scenarios_per_task=2)
    replaced = [dict(rows[0]) if row["id"] == "AlphaTask-001" else row for row in rows]
    assert [row["id"] for row in replaced].count("AlphaTask-000") == 2

    assert gen._check(_write_pair(tmp_path, replaced, scenarios_per_task=2)) == 1


@pytest.mark.parametrize("row_id", ["AlphaTask-0", "AlphaTask-0000x", "xTask-000"])
def test_check_refuses_an_id_that_breaks_the_scenario_format(
    runtime: _Runtime, tmp_path: Path, row_id: str
) -> None:
    """The id is the only place the scenario index lives; anything that is
    not '<task name>-<zero-padded index>' breaks the (task, index) pairing
    the coverage check relies on.
    """

    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["id"] = row_id

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_an_out_of_range_scenario_index(runtime: _Runtime, tmp_path: Path) -> None:
    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["id"] = "AlphaTask-007"

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_a_scene_the_seed_protocol_never_sampled(
    runtime: _Runtime, tmp_path: Path
) -> None:
    """A pair that replays fine but that no sampling rule produced used to
    pass: --check replayed the pair the row itself carries. Re-deriving via
    _build_row makes the sampling phase part of the proof (PR #434 review).
    """

    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["layout_id"] += 1

    assert gen._check(_write_pair(tmp_path, rows)) == 1


def test_check_refuses_a_sidecar_without_a_task_set(runtime: _Runtime, tmp_path: Path) -> None:
    """_write_meta always records the task set; anything else is malformed
    and must not silently downgrade the coverage check.
    """

    snapshot = _write_pair(tmp_path, gen.generate_rows(scenarios_per_task=1))
    meta = json.loads(snapshot.with_suffix(".meta.json").read_text(encoding="utf-8"))
    meta["protocol"]["task_set"] = None
    snapshot.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    assert gen._check(snapshot) == 1


def test_check_refuses_a_count_that_contradicts_the_sidecar(
    runtime: _Runtime, tmp_path: Path
) -> None:
    """Uniform-but-wrong counts beside a sidecar claiming more are an edit."""

    rows = gen.generate_rows(scenarios_per_task=1)
    snapshot = _write_pair(tmp_path, rows)
    meta = json.loads(snapshot.with_suffix(".meta.json").read_text(encoding="utf-8"))
    meta["protocol"]["scenarios_per_task"] = 50
    snapshot.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    assert gen._check(snapshot) == 1


def test_check_refuses_a_row_count_that_contradicts_the_rows(
    runtime: _Runtime, tmp_path: Path
) -> None:
    """Dropped rows must not pass as a shorter-but-verified snapshot: the
    sidecar stamps the row count beside the rows it counted.
    """

    rows = gen.generate_rows(scenarios_per_task=1)
    snapshot = _write_pair(tmp_path, rows)
    meta = json.loads(snapshot.with_suffix(".meta.json").read_text(encoding="utf-8"))
    meta["row_count"] = len(rows) + 1
    snapshot.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    assert gen._check(snapshot) == 1


def test_check_refuses_a_sidecar_without_a_row_count(runtime: _Runtime, tmp_path: Path) -> None:
    """_write_meta always stamps row_count; a sidecar missing it is malformed."""

    rows = gen.generate_rows(scenarios_per_task=1)
    snapshot = _write_pair(tmp_path, rows)
    meta = json.loads(snapshot.with_suffix(".meta.json").read_text(encoding="utf-8"))
    del meta["row_count"]
    snapshot.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")

    assert gen._check(snapshot) == 1


def test_check_refuses_an_edited_seed_that_still_rebuilds(
    runtime: _Runtime, tmp_path: Path
) -> None:
    """A seed changed together with a self-consistent scene is still an edit:
    the sidecar's seed rule is part of the snapshot's identity.
    """

    rows = gen.generate_rows(scenarios_per_task=1)
    rows[0]["simulator_seed"] += 3
    snapshot = tmp_path / "snap.jsonl"
    snapshot.write_text("".join(f"{gen._canonical_row(row)}\n" for row in rows), encoding="utf-8")
    # The seed rule is read from the sidecar, so the snapshot must carry one.
    gen._write_meta(
        snapshot.with_suffix(".meta.json"),
        rows,
        seed=gen.GENERATOR_SEED,
        task_set=gen.DEFAULT_TASK_SET,
        scene_split=gen.DEFAULT_SPLIT,
        scenarios_per_task=1,
        upstream_pins={},
        env_default_tasks=[],
    )

    assert gen._check(snapshot) == 1


def test_check_refuses_a_malformed_sidecar(runtime: _Runtime, tmp_path: Path) -> None:
    snapshot = tmp_path / "snap.jsonl"
    rows = gen.generate_rows(scenarios_per_task=1)
    snapshot.write_text("".join(f"{gen._canonical_row(row)}\n" for row in rows), encoding="utf-8")
    snapshot.with_suffix(".meta.json").write_text("{not json", encoding="utf-8")

    assert gen._check(snapshot) == 1


def test_generate_rows_names_the_known_task_sets(runtime: _Runtime) -> None:
    with pytest.raises(ValueError, match="unknown task set"):
        gen._task_set_names("does_not_exist")


def test_main_writes_the_snapshot_and_its_sidecar(runtime: _Runtime, tmp_path: Path) -> None:
    output = tmp_path / "out" / "snap.jsonl"

    assert gen.main(["--scenarios-per-task", "1", "--output", str(output)]) == 0

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["task_name"] for row in rows] == ["AlphaTask", "BetaTask", "GammaTask"]
    meta = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["row_count"] == 3
    # GammaTask has no registry entry, so it keeps the env constructor default.
    assert meta["horizon_env_default"] == ["GammaTask"]
    assert meta["protocol"]["generator_seed"] == gen.GENERATOR_SEED
    assert meta["protocol"]["task_set"] == gen.DEFAULT_TASK_SET
    assert meta["protocol"]["scene_split"] == gen.DEFAULT_SPLIT
    assert meta["protocol"]["scenarios_per_task"] == 1
    # Resolved from what this run imported: the stub declares a version and
    # no git root, while robosuite resolves to whatever this machine has (a
    # version, a checkout sha, or unresolved) — never a hardcoded guess.
    assert meta["upstream_pins"]["robocasa"] == "1.0.1"
    assert set(meta["upstream_pins"]) == {"robocasa", "robosuite"}
    assert meta["upstream_pins"]["robosuite"]


def test_main_records_the_seed_it_was_given(runtime: _Runtime, tmp_path: Path) -> None:
    """A non-default seed must reach the sidecar, or it documents another run."""

    output = tmp_path / "out" / "snap.jsonl"

    assert gen.main(["--seed", "7", "--scenarios-per-task", "1", "--output", str(output)]) == 0

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    meta = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["protocol"]["generator_seed"] == 7
    # The sidecar's own documented rule, applied to its own recorded seed,
    # reproduces the seeds the rows were built from.
    assert all(
        row["simulator_seed"]
        == gen._scenario_seed(7, row["task_name"], int(row["id"].rsplit("-", 1)[1]))
        for row in rows
    )


def test_resolved_pin_reports_unresolved_rather_than_a_stale_guess() -> None:
    assert gen._resolved_pin("no_such_upstream_package") == gen.UNRESOLVED_PIN


@pytest.mark.parametrize(
    "argv",
    [
        ["--limit", "2"],
        ["--seed", "7"],
        ["--seed", "7", "--limit", "1"],
        ["--task-set", "all_tasks"],
        ["--split", "target"],
        ["--scenarios-per-task", "3"],
    ],
)
def test_main_refuses_to_write_the_committed_snapshot_from_a_partial_run(
    runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    argv: list[str],
) -> None:
    """--output defaults to the committed suite, so a variant run used to be
    able to replace the vendored rows in the working tree with no prompt
    (#256). The committed snapshot stands in as a temporary copy so the test
    also passes while the real sweep is pending regeneration.
    """

    committed = tmp_path / "robocasa365_target50.jsonl"
    committed.write_text('{"sentinel": true}\n', encoding="utf-8")
    sidecar = committed.with_suffix(".meta.json")
    sidecar.write_text('{"sentinel": true}\n', encoding="utf-8")
    monkeypatch.setattr(gen, "DEFAULT_OUTPUT", committed)

    with pytest.raises(SystemExit) as excinfo:
        gen.main(argv)

    assert excinfo.value.code == 2
    assert committed.read_bytes() == b'{"sentinel": true}\n'
    assert sidecar.read_bytes() == b'{"sentinel": true}\n'
    # Refused before anything was built, not after an hour of scenes.
    assert runtime.calls == []


def test_main_accepts_a_partial_run_that_names_its_own_output(
    runtime: _Runtime, tmp_path: Path
) -> None:
    output = tmp_path / "smoke.jsonl"

    argv = ["--limit", "1", "--seed", "7", "--scenarios-per-task", "1", "--output", str(output)]
    assert gen.main(argv) == 0

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["task_name"] for row in rows] == ["AlphaTask"]


def test_main_checks_instead_of_generating(runtime: _Runtime, tmp_path: Path) -> None:
    snapshot = _write_pair(tmp_path, gen.generate_rows(scenarios_per_task=1))
    before = len(runtime.calls)

    assert gen.main(["--check", "--snapshot", str(snapshot)]) == 0
    # --check re-derives rows through the full protocol: for every pinned
    # replay there is a split-sampling build whose pair the replay must
    # reproduce (PR #434 review).
    calls = runtime.calls[before:]
    sampling = [call for call in calls if call["layout_and_style_ids"] is None]
    replays = [call for call in calls if call["layout_and_style_ids"] is not None]
    assert sampling and len(sampling) == len(replays)
    assert all(call["split"] == "pretrain" for call in sampling)


# --- sharded sweeps ----------------------------------------------------------
#
# A long sweep runs as N parallel shard processes; the merge must prove the
# union is exactly the serial sweep, byte for byte, before anything replaces
# the committed snapshot.


def test_shard_selection_strides_and_reconstructs_the_task_set(
    runtime: _Runtime,
) -> None:
    all_tasks = ["AlphaTask", "BetaTask", "GammaTask"]

    def shard(i: int, n: int) -> list[str]:
        return [row["task_name"] for row in gen.generate_rows(shard=(i, n), scenarios_per_task=1)]

    assert shard(0, 2) == ["AlphaTask", "GammaTask"]
    assert shard(1, 2) == ["BetaTask"]
    assert sorted(shard(0, 2) + shard(1, 2)) == sorted(all_tasks)
    assert sorted(shard(0, 3) + shard(1, 3) + shard(2, 3)) == sorted(all_tasks)
    with pytest.raises(ValueError, match="0 <= index < of"):
        gen.generate_rows(shard=(2, 2), scenarios_per_task=1)


def test_main_refuses_limit_or_default_output_for_a_shard(
    runtime: _Runtime, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        gen.main(["--shard", "0/2", "--limit", "1", "--output", str(tmp_path / "s.jsonl")])
    assert excinfo.value.code == 2

    with pytest.raises(SystemExit) as excinfo:
        gen.main(["--shard", "0/2"])
    assert excinfo.value.code == 2
    # Refused before anything was built.
    assert runtime.calls == []


def test_main_writes_a_shard_with_its_slice_in_the_sidecar(
    runtime: _Runtime, tmp_path: Path
) -> None:
    output = tmp_path / "shard1.jsonl"

    assert gen.main(["--shard", "1/2", "--scenarios-per-task", "1", "--output", str(output)]) == 0

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["task_name"] for row in rows] == ["BetaTask"]
    meta = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["protocol"]["shard"] == {"index": 1, "of": 2}
    # A shard snapshot is checkable on its own: coverage is against the
    # stride slice, not the whole task set.
    assert gen.main(["--check", "--snapshot", str(output)]) == 0


def test_check_refuses_a_shard_missing_one_of_its_tasks(runtime: _Runtime, tmp_path: Path) -> None:
    output = tmp_path / "shard0.jsonl"
    assert gen.main(["--shard", "0/2", "--scenarios-per-task", "1", "--output", str(output)]) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    trimmed = [row for row in rows if row["task_name"] != "GammaTask"]
    output.write_text("".join(f"{gen._canonical_row(row)}\n" for row in trimmed), encoding="utf-8")

    assert gen.main(["--check", "--snapshot", str(output)]) == 1


def test_merge_shards_reproduces_the_serial_sweep_byte_for_byte(
    runtime: _Runtime, tmp_path: Path
) -> None:
    serial = tmp_path / "serial.jsonl"
    assert gen.main(["--scenarios-per-task", "2", "--output", str(serial)]) == 0

    shards = []
    for index in range(2):
        shard_path = tmp_path / f"shard{index}.jsonl"
        assert (
            gen.main(
                ["--shard", f"{index}/2", "--scenarios-per-task", "2", "--output", str(shard_path)]
            )
            == 0
        )
        shards.append(shard_path)
    merged = tmp_path / "merged.jsonl"
    assert gen.main(["--merge-shards", *[str(p) for p in shards], "--output", str(merged)]) == 0

    assert merged.read_bytes() == serial.read_bytes()
    assert (
        merged.with_suffix(".meta.json").read_bytes()
        == serial.with_suffix(".meta.json").read_bytes()
    )


@pytest.mark.parametrize("version", [None, 1, 3, "2", 2.0, True])
def test_merge_shards_rejects_an_old_or_malformed_protocol_without_overwriting(
    runtime: _Runtime,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    version: object,
) -> None:
    shards = [tmp_path / f"shard{i}.jsonl" for i in range(2)]
    for i, shard in enumerate(shards):
        assert (
            gen.main(["--shard", f"{i}/2", "--scenarios-per-task", "1", "--output", str(shard)])
            == 0
        )
    sidecar = shards[1].with_suffix(".meta.json")
    meta = json.loads(sidecar.read_text())
    if version is None:
        meta["protocol"].pop("version", None)
    else:
        meta["protocol"]["version"] = version
    sidecar.write_text(json.dumps(meta))
    output = tmp_path / "merged.jsonl"
    output.write_text("existing snapshot\n")
    output.with_suffix(".meta.json").write_text("existing metadata\n")

    assert gen.main(["--merge-shards", *map(str, shards), "--output", str(output)]) == 1
    assert "protocol.version" in capsys.readouterr().err
    assert output.read_text() == "existing snapshot\n"
    assert output.with_suffix(".meta.json").read_text() == "existing metadata\n"


def test_merge_shards_refuses_protocol_or_pin_disagreement(
    runtime: _Runtime, tmp_path: Path
) -> None:
    shards = []
    for index in range(2):
        shard_path = tmp_path / f"shard{index}.jsonl"
        assert gen.main(["--shard", f"{index}/2", "--output", str(shard_path)]) == 0
        shards.append(shard_path)

    # One shard generated under another seed must not merge into a suite the
    # merged sidecar would then describe falsely.
    stray = tmp_path / "stray.jsonl"
    assert gen.main(["--seed", "7", "--shard", "1/2", "--output", str(stray)]) == 0
    assert (
        gen.main(
            ["--merge-shards", str(shards[0]), str(stray), "--output", str(tmp_path / "m.jsonl")]
        )
        == 1
    )

    # Different measured upstream pins across shards break the provenance the
    # preparer will bind the merged suite to.
    stray_sidecar = stray.with_suffix(".meta.json")
    meta = json.loads(stray_sidecar.read_text(encoding="utf-8"))
    meta["protocol"]["generator_seed"] = gen.GENERATOR_SEED
    stray_sidecar.write_text(json.dumps(meta), encoding="utf-8")
    assert (
        gen.main(
            ["--merge-shards", str(shards[0]), str(stray), "--output", str(tmp_path / "m.jsonl")]
        )
        == 1
    )


def test_merge_shards_refuses_incomplete_or_duplicated_coverage(
    runtime: _Runtime, tmp_path: Path
) -> None:
    shards = []
    for index in range(2):
        shard_path = tmp_path / f"shard{index}.jsonl"
        assert gen.main(["--shard", f"{index}/2", "--output", str(shard_path)]) == 0
        shards.append(shard_path)

    # Duplicate shard instead of its sibling: indices are not 0..N-1.
    assert (
        gen.main(
            [
                "--merge-shards",
                str(shards[0]),
                str(shards[0]),
                "--output",
                str(tmp_path / "m.jsonl"),
            ]
        )
        == 1
    )

    # A shard with a dropped row is structurally incomplete.
    rows = [json.loads(line) for line in shards[1].read_text(encoding="utf-8").splitlines()]
    trimmed = rows[:-1]
    shards[1].write_text(
        "".join(f"{gen._canonical_row(row)}\n" for row in trimmed), encoding="utf-8"
    )
    assert (
        gen.main(
            ["--merge-shards", *[str(p) for p in shards], "--output", str(tmp_path / "m.jsonl")]
        )
        == 1
    )


def test_build_row_pins_the_global_numpy_stream_per_scenario(
    runtime: _Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """robocasa's fixture geometry draws from the *global* numpy stream,
    which create_env's seed does not cover: without pinning it to the
    scenario seed, the same scene rebuilds differently depending on
    process history.
    """

    seeded: list[int] = []
    monkeypatch.setattr(gen.np.random, "seed", lambda value: seeded.append(value))
    seed = gen._scenario_seed(gen.GENERATOR_SEED, "AlphaTask", 0)

    gen._build_row("AlphaTask", "atomic_seen", "pretrain", gen.GENERATOR_SEED, 0)

    # Both phases (split sampling and the pinned replay) re-pin the stream.
    assert seeded == [seed, seed]

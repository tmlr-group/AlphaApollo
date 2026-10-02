"""The ALE-Bench task-owned CLI selects and preflights before solving."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.workflows.records import WorkflowInput
from examples.math.ale_bench import main as entry


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    events: list[object] = []
    tasks = tuple(
        WorkflowInput(
            input_id=f"ahc0{i}",
            problem=f"Public statement {i}",
            metadata={
                "task_id": f"ahc0{i}",
                "problem_type": "batch" if i < 2 else "reactive",
                "score_direction": "minimize" if i != 1 else "maximize",
                "contest_url": f"https://atcoder.jp/contests/ahc0{i}",
            },
        )
        for i in range(3)
    )
    monkeypatch.setattr(entry, "load_catalog", lambda *_args, **_kwargs: tasks)
    raw = {
        "verifiers": {
            "ale_bench_verifier": {
                "options": {
                    "config": {
                        "source_revision": "revision",
                        "upstream_root": "upstream",
                        "data_dir": "data",
                    }
                }
            }
        },
        "runtimes": {"solver": {"options": {"model": "default"}}},
        "output": {"directory": "output"},
    }
    monkeypatch.setattr(entry, "compose_config_mapping", lambda _source: raw)

    def parse(config, *, base_dir):
        del base_dir
        return SimpleNamespace(
            execution=SimpleNamespace(samples=1, limit=None),
            scoring=None,
            output=SimpleNamespace(directory=Path(config["output"]["directory"])),
            runtimes=config["runtimes"],
        )

    monkeypatch.setattr(entry, "parse_run_config", parse)

    class FakeVerifier:
        def preflight(self, task_id):
            events.append(("preflight", task_id))
            return {"status": "ready", "task_id": task_id}

        def close(self):
            events.append("close")

    monkeypatch.setattr(entry, "create_verifier", lambda config: FakeVerifier())
    monkeypatch.setattr(entry, "register_math_verifiers", lambda: events.append("register"))

    def run(config, *, inputs):
        events.append(("run", inputs, config))
        return [SimpleNamespace(status="completed")]

    monkeypatch.setattr(entry, "run", run)
    return events


def test_list_never_preflights_or_creates_a_solver(
    calls: list[object], capsys: pytest.CaptureFixture[str]
) -> None:
    assert entry.main(["--list"]) == 0
    output = capsys.readouterr().out
    assert '"task_id": "ahc02"' in output
    assert '"problem_type": "reactive"' in output
    assert calls == []


@pytest.mark.parametrize("selection", [["--task-index", "1"], ["--task-id", "ahc01"]])
def test_exact_task_is_preflighted_before_native_run(
    calls: list[object], selection: list[str]
) -> None:
    assert entry.main(selection) == 0
    assert calls[:3] == [("preflight", "ahc01"), "close", "register"]
    run_event = calls[3]
    assert isinstance(run_event, tuple) and run_event[0] == "run"
    assert len(run_event[1]) == 1
    assert run_event[1][0].input_id == "ahc01"


def test_preflight_stops_before_registry_and_solver(calls: list[object]) -> None:
    assert entry.main(["--task-id", "ahc00", "--preflight"]) == 0
    assert calls == [("preflight", "ahc00"), "close"]


def test_failed_preflight_never_reaches_solver(
    calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    verifier = SimpleNamespace(
        preflight=lambda _task: (_ for _ in ()).throw(RuntimeError("judge image missing")),
        close=lambda: calls.append("close"),
    )
    monkeypatch.setattr(entry, "create_verifier", lambda _config: verifier)

    assert entry.main(["--task-id", "ahc00"]) == 2
    assert calls == ["close"]


@pytest.mark.parametrize(
    "selection",
    [["--task-index", "-1"], ["--task-index", "3"], ["--task-id", "unknown"]],
)
def test_invalid_selection_never_preflights(calls: list[object], selection: list[str]) -> None:
    assert entry.main(selection) == 2
    assert calls == []


def test_explicit_selection_is_required() -> None:
    with pytest.raises(SystemExit) as exc:
        entry.main([])
    assert exc.value.code == 2


def test_lite_and_split_are_forwarded_to_unified_verifier(
    calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    class FakeVerifier:
        def preflight(self, task_id):
            return {"status": "ready", "task_id": task_id}

        def close(self):
            pass

    def factory(config):
        captured.update(config)
        return FakeVerifier()

    monkeypatch.setattr(entry, "create_verifier", factory)
    assert entry.main(["--task-id", "ahc00", "--lite", "--evaluation-split", "private"]) == 0
    assert captured["mode"] == "official"
    assert captured["lite_version"] is True
    assert captured["evaluation_split"] == "private"
    assert calls[-2] == "register"


def test_recipe_resource_paths_do_not_depend_on_the_shell_directory(
    calls: list[object], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    class FakeVerifier:
        def preflight(self, task_id):
            return {"status": "ready", "task_id": task_id}

        def close(self):
            pass

    def factory(config):
        captured.update(config)
        return FakeVerifier()

    monkeypatch.setattr(entry, "create_verifier", factory)
    monkeypatch.chdir(tmp_path)

    assert entry.main(["--task-id", "ahc00", "--preflight"]) == 0
    assert captured["upstream_root"] == str((entry._REPOSITORY_ROOT / "upstream").resolve())
    assert captured["data_dir"] == str((entry._REPOSITORY_ROOT / "data").resolve())
    assert calls == []

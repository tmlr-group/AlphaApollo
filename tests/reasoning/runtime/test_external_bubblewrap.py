# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Focused contracts for the shared Bubblewrap external-agent launcher."""

from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import pytest

from alphaapollo.reasoning.runtime.external.cli import CliRun
from alphaapollo.reasoning.runtime.external.launchers import (
    available_launchers,
    build_cli_runner,
)
from alphaapollo.reasoning.runtime.external.launchers import bubblewrap as bubblewrap_module
from alphaapollo.reasoning.runtime.external.launchers.bubblewrap import (
    BubblewrapCliRunner,
    BubblewrapIdentity,
    BubblewrapInvocation,
    BubblewrapLauncherError,
    PinnedRuntimeAsset,
)


def _install_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    version: str = "bubblewrap 0.12.0\n",
) -> tuple[Path, list[tuple[list[str], dict[str, Any]]]]:
    executable = tmp_path / "trusted-bwrap"
    executable.write_text("test executable", encoding="utf-8")
    executable.chmod(0o755)
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(argv: Sequence[str], **kwargs: Any) -> SimpleNamespace:
        calls.append((list(argv), kwargs))
        return SimpleNamespace(returncode=0, stdout=version, stderr="")

    monkeypatch.setattr(bubblewrap_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        bubblewrap_module.shutil,
        "which",
        lambda command, *, path: str(executable) if command == "bwrap" else None,
    )
    monkeypatch.setattr(bubblewrap_module.subprocess, "run", fake_run)
    return executable.resolve(), calls


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runtime_dir = tmp_path / "reviewed-runtime"
    runtime_dir.mkdir()
    executable = runtime_dir / "agent"
    executable.write_text("reviewed executable", encoding="utf-8")
    executable.chmod(0o755)
    return workspace, executable


def test_one_shot_builds_the_strict_plan_and_delegates_the_complete_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _bwrap, version_calls = _install_preflight(monkeypatch, tmp_path)
    cancel = threading.Event()
    delegated: list[tuple[list[str], dict[str, Any]]] = []
    expected = CliRun('{"result":"ok"}\n', "diagnostic\n", 0, timed_out=False)

    def fake_host_runner(argv: Sequence[str], **kwargs: Any) -> CliRun:
        delegated.append((list(argv), kwargs))
        return expected

    monkeypatch.setattr(bubblewrap_module, "host_cli_runner", fake_host_runner)
    runner = BubblewrapCliRunner(
        runtime_assets={agent: "/runtime/bin/agent"},
        pass_env=("SAFE_AGENT_MODE",),
        max_output_bytes=123456,
    )
    input_path = workspace / "input.json"

    result = runner(
        [str(agent), "--input", str(input_path), "--empty", ""],
        prompt="public task prompt",
        workspace=workspace,
        timeout_s=7,
        env={
            "SAFE_AGENT_MODE": "diagnostic",
            "OPENAI_API_KEY": "must-not-cross",
            "HOME": "/host/home/must-not-cross",
        },
        cancel=cancel,
    )

    assert result is expected
    assert len(delegated) == 1
    argv, kwargs = delegated[0]
    inherited_fds = kwargs["pass_fds"]
    assert len(inherited_fds) == 2
    assert len(set(inherited_fds)) == 2
    assert argv[0].startswith(f"/proc/{os.getpid()}/fd/")
    launcher_snapshot_fd = int(argv[0].rsplit("/", 1)[1])
    assert argv == [
        argv[0],
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--assert-userns-disabled",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "HOME",
        "/home/agent",
        "--setenv",
        "PATH",
        "/runtime/bin",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "LC_ALL",
        "C.UTF-8",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "SAFE_AGENT_MODE",
        "diagnostic",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        "/home",
        "--tmpfs",
        "/home/agent",
        "--bind-fd",
        str(inherited_fds[0]),
        "/workspace",
        "--ro-bind-fd",
        str(inherited_fds[1]),
        "/runtime/bin/agent",
        "--chdir",
        "/workspace",
        "--",
        "/runtime/bin/agent",
        "--input",
        "/workspace/input.json",
        "--empty",
        "",
    ]
    assert kwargs == {
        "prompt": "public task prompt",
        "workspace": workspace.resolve(),
        "timeout_s": 7,
        "env": {},
        "cancel": cancel,
        "max_output_bytes": 123456,
        "pass_fds": inherited_fds,
    }
    assert "must-not-cross" not in argv
    assert "must-not-cross" not in kwargs["env"]
    for fd in inherited_fds:
        with pytest.raises(OSError):
            os.fstat(fd)
    with pytest.raises(OSError):
        os.fstat(launcher_snapshot_fd)
    assert version_calls[0][0][0].startswith(f"/proc/{os.getpid()}/fd/")
    assert version_calls[0][0][1:] == ["--version"]
    assert version_calls[0][1]["pass_fds"] == ()
    assert "HOME" not in version_calls[0][1]["env"]
    assert version_calls[0][1]["timeout"] == 5.0


def test_interactive_open_uses_the_same_plan_and_shared_process_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    cancel = threading.Event()
    sentinel = object()
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_open(argv: Sequence[str], **kwargs: Any) -> Any:
        calls.append((list(argv), kwargs))
        return sentinel

    monkeypatch.setattr(bubblewrap_module, "open_cli_process", fake_open)
    runner = BubblewrapCliRunner(
        runtime_assets={agent: "/runtime/bin/agent"},
        max_output_bytes=98765,
    )

    process = runner.open(
        [str(agent), "app-server"],
        workspace=workspace,
        timeout_s=30,
        env={"OPENAI_API_KEY": "ignored-secret"},
        cancel=cancel,
    )

    assert process is sentinel
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv[-3:] == ["--", "/runtime/bin/agent", "app-server"]
    assert kwargs["workspace"] == workspace.resolve()
    assert kwargs["timeout_s"] == 30
    assert kwargs["cancel"] is cancel
    assert kwargs["max_output_bytes"] == 98765
    assert "OPENAI_API_KEY" not in kwargs["env"]
    launcher_snapshot_fd = int(argv[0].rsplit("/", 1)[1])
    os.fstat(launcher_snapshot_fd)
    for fd in kwargs["pass_fds"]:
        os.fstat(fd)
    callbacks = kwargs["cleanup_callbacks"]
    assert len(callbacks) == 1
    callbacks[0]()
    with pytest.raises(OSError):
        os.fstat(launcher_snapshot_fd)
    for fd in kwargs["pass_fds"]:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize(
    ("outcome", "cancelled"),
    [
        (CliRun("partial\n", "", -1, timed_out=True), False),
        (CliRun("partial\n", "", -1, timed_out=False, cancelled=True), True),
    ],
)
def test_timeout_and_cancel_verdicts_are_owned_by_the_shared_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: CliRun,
    cancelled: bool,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    cancel = threading.Event()
    if cancelled:
        cancel.set()
    seen: list[threading.Event | None] = []

    def fake_host_runner(_argv: Sequence[str], **kwargs: Any) -> CliRun:
        seen.append(kwargs["cancel"])
        return outcome

    monkeypatch.setattr(bubblewrap_module, "host_cli_runner", fake_host_runner)
    runner = BubblewrapCliRunner(runtime_assets={agent: "/runtime/bin/agent"})

    result = runner(
        [str(agent)],
        prompt="task",
        workspace=workspace,
        timeout_s=0.01,
        env={},
        cancel=cancel,
    )

    assert result is outcome
    assert seen == [cancel]


def test_network_is_private_by_default_and_host_access_is_an_explicit_non_strict_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    assets = {agent: "/runtime/bin/agent"}

    strict = BubblewrapCliRunner(runtime_assets=assets)
    strict_plan = strict.prepare_invocation([str(agent)], workspace=workspace, env={})
    host = BubblewrapCliRunner(runtime_assets=assets, network="host")
    host_plan = host.prepare_invocation([str(agent)], workspace=workspace, env={})

    assert strict.strict is True
    assert strict_plan.network == "none"
    assert "--share-net" not in strict_plan.argv
    assert host.strict is False
    assert host_plan.network == "host"
    assert "--share-net" in host_plan.argv
    assert host_plan.argv.index("--share-net") > host_plan.argv.index("--unshare-all")


@pytest.mark.parametrize("value", [True, False, "private", "slirp4netns", ""])
def test_network_policy_is_closed(value: object) -> None:
    error = TypeError if isinstance(value, bool) else ValueError
    with pytest.raises(error, match="network must be 'none' or 'host'"):
        BubblewrapCliRunner(network=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "name",
    [
        "HOME",
        "PATH",
        "OPENAI_API_KEY",
        "ANTHROPIC_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GITHUB_TOKEN",
        "HTTPS_PROXY",
        "LD_PRELOAD",
        "PYTHONPATH",
        "SSH_AUTH_SOCK",
        "XDG_CONFIG_HOME",
    ],
)
def test_pass_env_rejects_credentials_and_launcher_control_names(name: str) -> None:
    with pytest.raises(ValueError, match="credential or launcher-owned"):
        BubblewrapCliRunner(pass_env=(name,))


def test_only_allowlisted_environment_names_cross_the_clearenv_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    runner = BubblewrapCliRunner(
        runtime_assets={agent: "/runtime/bin/agent"},
        pass_env=("SAFE_WORKSPACE_PATH",),
    )

    plan = runner.prepare_invocation(
        [str(agent)],
        workspace=workspace,
        env={
            "SAFE_WORKSPACE_PATH": str(workspace / "descriptor.json"),
            "UNLISTED_SECRET": "must-not-cross",
        },
    )

    assert plan.forwarded_env == ("SAFE_WORKSPACE_PATH",)
    path_index = plan.argv.index("SAFE_WORKSPACE_PATH")
    assert plan.argv[path_index + 1] == "/workspace/descriptor.json"
    assert "UNLISTED_SECRET" not in plan.argv
    assert "must-not-cross" not in plan.argv


def test_allowlisted_environment_cannot_smuggle_an_unmounted_host_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _executable, version_calls = _install_preflight(monkeypatch, tmp_path)
    another_episode = tmp_path / "other-episode" / "private.sock"
    runner = BubblewrapCliRunner(
        runtime_assets={agent: "/runtime/bin/agent"},
        pass_env=("SAFE_SOCKET_PATH",),
    )

    with pytest.raises(BubblewrapLauncherError, match="outside sandbox mounts"):
        runner.prepare_invocation(
            [str(agent)],
            workspace=workspace,
            env={"SAFE_SOCKET_PATH": str(another_episode)},
        )
    assert version_calls == []


def test_agent_argv_cannot_reference_unmounted_host_or_repository_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _executable, version_calls = _install_preflight(monkeypatch, tmp_path)
    runner = BubblewrapCliRunner(runtime_assets={agent: "/runtime/bin/agent"})

    with pytest.raises(BubblewrapLauncherError, match="outside sandbox mounts"):
        runner.prepare_invocation(
            [str(agent), str(tmp_path / "private-evaluator.json")],
            workspace=workspace,
            env={},
        )
    assert version_calls == []


def test_linux_tmp_host_paths_are_projected_before_sandbox_paths() -> None:
    workspace_value = "/tmp/alphaapollo-episode/workspace"
    agent_value = "/tmp/alphaapollo-episode/runtime/agent"
    workspace = Path(workspace_value).resolve(strict=False)
    agent = Path(agent_value).resolve(strict=False)
    assets = ((agent, PurePosixPath("/runtime/bin/agent")),)

    assert (
        bubblewrap_module._project_path(
            f"{workspace_value}/input.json",
            workspace=workspace,
            assets=assets,
            where="argv",
        )
        == "/workspace/input.json"
    )
    assert (
        bubblewrap_module._project_path(
            agent_value,
            workspace=workspace,
            assets=assets,
            where="argv",
        )
        == "/runtime/bin/agent"
    )

    with pytest.raises(BubblewrapLauncherError, match="outside sandbox mounts"):
        bubblewrap_module._project_path(
            "/tmp/another-episode/private.sock",
            workspace=workspace,
            assets=assets,
            where="argv",
        )


def test_mount_plan_contains_only_workspace_and_explicit_read_only_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    second_asset = tmp_path / "schema.json"
    second_asset.write_text("{}", encoding="utf-8")
    _install_preflight(monkeypatch, tmp_path)
    runner = BubblewrapCliRunner(
        runtime_assets={
            agent: "/runtime/bin/agent",
            second_asset: "/runtime/share/schema.json",
        }
    )

    with runner.prepare_invocation([str(agent)], workspace=workspace, env={}) as invocation:
        argv = invocation.argv
        writable_mounts = [
            tuple(argv[index + 1 : index + 3])
            for index, item in enumerate(argv)
            if item == "--bind-fd"
        ]
        readonly_mounts = [
            tuple(argv[index + 1 : index + 3])
            for index, item in enumerate(argv)
            if item == "--ro-bind-fd"
        ]

        assert writable_mounts == [(str(invocation.pass_fds[0]), "/workspace")]
        assert readonly_mounts == [
            (str(invocation.pass_fds[1]), "/runtime/bin/agent"),
            (str(invocation.pass_fds[2]), "/runtime/share/schema.json"),
        ]
        assert "--bind" not in argv
        assert "--ro-bind" not in argv
    assert str(Path.home()) not in {source for source, _target in writable_mounts + readonly_mounts}


@pytest.mark.parametrize(
    "target",
    [
        "/workspace",
        "/workspace/runtime",
        "/home",
        "/home/agent",
        "/home/agent/config",
        "/proc",
        "/proc/self",
        "/dev/null",
        "/tmp/runtime",
    ],
)
def test_runtime_assets_cannot_override_launcher_owned_mounts(
    tmp_path: Path,
    target: str,
) -> None:
    asset = tmp_path / "asset"
    asset.write_text("asset", encoding="utf-8")

    with pytest.raises(ValueError, match="overlaps launcher mount"):
        BubblewrapCliRunner(runtime_assets={asset: target})


def test_runtime_asset_sources_are_absolute_existing_non_symlink_files_or_directories(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="sources must be absolute"):
        BubblewrapCliRunner(runtime_assets={"relative-agent": "/runtime/agent"})
    with pytest.raises(ValueError, match="does not exist"):
        BubblewrapCliRunner(runtime_assets={tmp_path / "missing": "/runtime/agent"})

    source = tmp_path / "source"
    source.write_text("agent", encoding="utf-8")
    alias = tmp_path / "alias"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="must not be a symlink"):
        BubblewrapCliRunner(runtime_assets={alias: "/runtime/agent"})

    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="file or directory"):
        BubblewrapCliRunner(runtime_assets={fifo: "/runtime/fifo"})


def test_runtime_asset_replacement_after_runner_validation_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    runner = BubblewrapCliRunner(runtime_assets={agent: "/runtime/bin/agent"})
    original = agent.with_name("original-agent")
    agent.rename(original)
    agent.write_text("unreviewed replacement", encoding="utf-8")
    agent.chmod(0o755)

    with pytest.raises(BubblewrapLauncherError, match="changed after validation"):
        runner.prepare_invocation([str(agent)], workspace=workspace, env={})


def test_pinned_runtime_asset_copies_a_duplicate_of_the_verified_fd_not_its_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    verified_fd = os.open(agent, os.O_RDONLY | os.O_CLOEXEC)
    pinned = PinnedRuntimeAsset(
        source_path=agent,
        sandbox_path=Path("/runtime/bin/agent"),
        fd=verified_fd,
    )
    reviewed = agent.with_name("reviewed-agent")
    agent.rename(reviewed)
    agent.write_text("unreviewed replacement", encoding="utf-8")
    agent.chmod(0o755)
    runner = BubblewrapCliRunner(pinned_runtime_assets=(pinned,))

    try:
        with runner.prepare_invocation(
            [str(agent), f"--runtime={agent}"],
            workspace=workspace,
            env={},
        ) as invocation:
            mounted_fd = invocation.pass_fds[-1]
            assert os.pread(mounted_fd, 4096, 0) == b"reviewed executable"
            assert invocation.argv[-3:] == (
                "--",
                "/runtime/bin/agent",
                "--runtime=/runtime/bin/agent",
            )
            assert (
                "--perms",
                "0755",
                "--ro-bind-data",
                str(mounted_fd),
                "/runtime/bin/agent",
            ) in tuple(
                tuple(invocation.argv[index : index + 5])
                for index, item in enumerate(invocation.argv)
                if item == "--perms"
            )
        assert os.pread(verified_fd, 4096, 0) == b"reviewed executable"
    finally:
        os.close(verified_fd)


def test_pinned_file_projection_has_a_fresh_cursor_for_every_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    verified_fd = os.open(agent, os.O_RDONLY | os.O_CLOEXEC)
    pinned = PinnedRuntimeAsset(
        source_path=agent,
        sandbox_path=Path("/runtime/bin/agent"),
        fd=verified_fd,
    )
    runner = BubblewrapCliRunner(pinned_runtime_assets=(pinned,))

    try:
        for _episode in range(2):
            with runner.prepare_invocation(
                [str(agent)],
                workspace=workspace,
                env={},
            ) as invocation:
                projected_fd = invocation.pass_fds[-1]
                assert os.read(projected_fd, 4096) == b"reviewed executable"
                assert os.read(projected_fd, 1) == b""
    finally:
        os.close(verified_fd)


def test_pinned_directory_still_uses_fd_bind_instead_of_data_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    runtime_directory = agent.parent
    verified_fd = os.open(runtime_directory, os.O_RDONLY | os.O_CLOEXEC)
    pinned = PinnedRuntimeAsset(
        source_path=runtime_directory,
        sandbox_path=Path("/runtime/reviewed"),
        fd=verified_fd,
    )
    runner = BubblewrapCliRunner(pinned_runtime_assets=(pinned,))

    try:
        with runner.prepare_invocation(
            [str(agent)],
            workspace=workspace,
            env={},
        ) as invocation:
            projected_fd = invocation.pass_fds[-1]
            assert (
                "--ro-bind-fd",
                str(projected_fd),
                "/runtime/reviewed",
            ) in tuple(
                tuple(invocation.argv[index : index + 3])
                for index, item in enumerate(invocation.argv)
                if item == "--ro-bind-fd"
            )
    finally:
        os.close(verified_fd)


def test_pinned_runtime_asset_fails_if_the_verified_fd_closes_or_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    _install_preflight(monkeypatch, tmp_path)
    verified_fd = os.open(agent, os.O_RDONLY | os.O_CLOEXEC)
    pinned = PinnedRuntimeAsset(
        source_path=agent,
        sandbox_path=Path("/runtime/bin/agent"),
        fd=verified_fd,
    )
    runner = BubblewrapCliRunner(pinned_runtime_assets=(pinned,))
    os.close(verified_fd)

    with pytest.raises(BubblewrapLauncherError, match="no longer open|changed after verification"):
        runner.prepare_invocation([str(agent)], workspace=workspace, env={})

    changed_fd = os.open(agent, os.O_RDONLY | os.O_CLOEXEC)
    changed = PinnedRuntimeAsset(
        source_path=agent,
        sandbox_path=Path("/runtime/bin/agent"),
        fd=changed_fd,
    )
    changed_runner = BubblewrapCliRunner(pinned_runtime_assets=(changed,))
    try:
        os.fchmod(changed_fd, 0o700)
        with pytest.raises(BubblewrapLauncherError, match="changed after verification"):
            changed_runner.prepare_invocation(
                [str(agent)],
                workspace=workspace,
                env={},
            )
    finally:
        os.close(changed_fd)


def test_pinned_runtime_assets_cannot_override_launcher_mounts(
    tmp_path: Path,
) -> None:
    asset = tmp_path / "agent"
    asset.write_text("agent", encoding="utf-8")
    fd = os.open(asset, os.O_RDONLY | os.O_CLOEXEC)
    try:
        with pytest.raises(ValueError, match="overlaps launcher mount"):
            PinnedRuntimeAsset(
                source_path=asset,
                sandbox_path=Path("/workspace/agent"),
                fd=fd,
            )
    finally:
        os.close(fd)


def test_runtime_asset_targets_cannot_overlap_each_other(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")

    with pytest.raises(ValueError, match="targets overlap"):
        BubblewrapCliRunner(
            runtime_assets={
                first: "/runtime",
                second: "/runtime/bin/second",
            }
        )


def test_runtime_assets_cannot_alias_the_writable_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runner = BubblewrapCliRunner(runtime_assets={workspace: "/runtime/workspace-copy"})

    with pytest.raises(BubblewrapLauncherError, match="must not overlap"):
        runner.prepare_invocation(["agent"], workspace=workspace, env={})


def test_preflight_requires_linux_and_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bubblewrap_module.platform, "system", lambda: "Darwin")

    with pytest.raises(BubblewrapLauncherError, match="requires Linux"):
        BubblewrapCliRunner().preflight()


def test_preflight_requires_a_trusted_bwrap_executable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bubblewrap_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(bubblewrap_module.shutil, "which", lambda _command, *, path: None)

    with pytest.raises(BubblewrapLauncherError, match="no trusted bwrap executable"):
        BubblewrapCliRunner().preflight()


def test_preflight_rejects_versions_affected_by_the_setup_symlink_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_preflight(monkeypatch, tmp_path, version="bubblewrap 0.6.1\n")

    with pytest.raises(BubblewrapLauncherError, match=r">= 0\.12\.0.*found 0\.6\.1"):
        BubblewrapCliRunner().preflight()


@pytest.mark.parametrize(
    ("returncode", "stdout", "message"),
    [
        (125, "", "status 125"),
        (0, "0.12.0", "invalid version"),
        (0, "bubblewrap unknown", "invalid version"),
    ],
)
def test_preflight_rejects_failed_or_malformed_version_probes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    message: str,
) -> None:
    executable, _calls = _install_preflight(monkeypatch, tmp_path)
    monkeypatch.setattr(
        bubblewrap_module.subprocess,
        "run",
        lambda _argv, **_kwargs: SimpleNamespace(
            returncode=returncode,
            stdout=stdout,
            stderr="",
        ),
    )

    with pytest.raises(BubblewrapLauncherError, match=message):
        BubblewrapCliRunner(bwrap=str(executable)).preflight()


def test_preflight_wraps_a_version_probe_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable, _calls = _install_preflight(monkeypatch, tmp_path)

    def time_out(_argv: Sequence[str], **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired([str(executable), "--version"], timeout=5)

    monkeypatch.setattr(bubblewrap_module.subprocess, "run", time_out)
    with pytest.raises(BubblewrapLauncherError, match="version probe timed out"):
        BubblewrapCliRunner(bwrap=str(executable)).preflight()


def test_preflight_wraps_an_executable_open_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable, _calls = _install_preflight(monkeypatch, tmp_path)

    def deny_open(_path: object, _flags: int) -> int:
        raise PermissionError("denied")

    monkeypatch.setattr(bubblewrap_module.os, "open", deny_open)
    with pytest.raises(BubblewrapLauncherError, match="could not be pinned"):
        BubblewrapCliRunner(bwrap=str(executable)).preflight()


def test_preflight_identity_exposes_the_checked_version_for_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable, _calls = _install_preflight(monkeypatch, tmp_path, version="bubblewrap 0.12.3\n")

    identity = BubblewrapCliRunner().preflight()

    assert identity.executable == executable
    assert identity.version == (0, 12, 3)
    assert identity.version_string == "0.12.3"
    assert len(identity.executable_sha256) == 64
    assert BubblewrapCliRunner().minimum_version == (0, 12, 0)


def test_public_launcher_identity_preserves_its_legacy_constructor() -> None:
    identity = BubblewrapIdentity(Path("/usr/bin/bwrap"), (0, 12, 0))

    assert identity.executable_sha256 == ""


def test_public_invocation_preserves_legacy_fd_owner_constructor() -> None:
    read_fd, write_fd = os.pipe()
    owner = bubblewrap_module._FdOwner((read_fd,))
    try:
        invocation = BubblewrapInvocation(
            ("bwrap",),
            Path("/workspace"),
            BubblewrapIdentity(Path("/usr/bin/bwrap"), (0, 12, 0)),
            "none",
            (),
            {},
            owner,
        )

        assert invocation.pass_fds == (read_fd,)
        invocation.close()
        assert invocation.pass_fds == ()
    finally:
        owner.close()
        os.close(write_fd)


def test_episode_rejects_launcher_sha_drift_before_executing_the_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, agent = _paths(tmp_path)
    executable, version_calls = _install_preflight(monkeypatch, tmp_path)
    runner = BubblewrapCliRunner(
        bwrap=str(executable),
        runtime_assets={agent: "/runtime/bin/agent"},
        expected_version=(0, 12, 0),
        expected_executable_sha256="0" * 64,
    )

    with pytest.raises(
        BubblewrapLauncherError,
        match="changed after composition preflight",
    ):
        runner.prepare_invocation([str(agent)], workspace=workspace, env={})

    assert version_calls == []


def test_registry_builds_bubblewrap_from_a_closed_options_document(tmp_path: Path) -> None:
    asset = tmp_path / "agent"
    asset.write_text("agent", encoding="utf-8")

    runner = build_cli_runner(
        {
            "type": "bubblewrap",
            "options": {
                "runtime_assets": {str(asset): "/runtime/bin/agent"},
                "network": "none",
                "pass_env": ["SAFE_AGENT_MODE"],
                "bwrap": "/usr/bin/bwrap",
                "max_output_bytes": 1234,
            },
        }
    )

    assert isinstance(runner, BubblewrapCliRunner)
    assert runner.runtime_assets == {asset.resolve(): Path("/runtime/bin/agent")}
    assert runner.pass_env == ("SAFE_AGENT_MODE",)
    assert runner.bwrap == "/usr/bin/bwrap"
    assert runner.max_output_bytes == 1234
    assert available_launchers() == ("host", "bubblewrap", "podman")


def test_registry_rejects_unknown_bubblewrap_options_and_version_downgrades() -> None:
    with pytest.raises(ValueError, match="unknown options.*privileged"):
        build_cli_runner(
            {
                "type": "bubblewrap",
                "options": {"privileged": True},
            }
        )
    with pytest.raises(ValueError, match="unknown options.*minimum_version"):
        build_cli_runner(
            {
                "type": "bubblewrap",
                "options": {"minimum_version": "0.6.0"},
            }
        )
    with pytest.raises(ValueError, match="launcher.type must be one of"):
        build_cli_runner({"type": "automatic"})

"""Exercise binary streaming and timeout teardown with a constructed local process."""

import subprocess
import sys

import pytest

from alphaapollo.common.execution.sandbox._podman import transfer


def test_binary_download_preserves_bytes_larger_than_text_capture_limit(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 8192
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_bytes(payload)
    spawn = subprocess.Popen
    seen = []

    def process(argv, **kwargs):
        seen.append(argv)
        return spawn(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(open(sys.argv[1], 'rb').read())",
                str(source),
            ],
            **kwargs,
        )

    monkeypatch.setattr(transfer.subprocess, "Popen", process)
    result = transfer.exec_file_argv(
        "container", ["fixed", "download"], stdout_path=str(destination), timeout_seconds=5
    )
    assert result.exit_code == 0 and result.stdout == ""
    assert destination.read_bytes() == payload
    assert seen == [
        [
            "podman",
            "exec",
            "--interactive",
            "--workdir",
            "/workspace",
            "container",
            "fixed",
            "download",
        ]
    ]


def test_binary_upload_uses_stdin_without_shell_or_text_encoding(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "received"
    source.write_bytes(bytes(range(256)) * 8192)
    spawn = subprocess.Popen

    def process(argv, **kwargs):
        return spawn(
            [
                sys.executable,
                "-c",
                "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())",
                str(destination),
            ],
            **kwargs,
        )

    monkeypatch.setattr(transfer.subprocess, "Popen", process)
    assert (
        transfer.exec_file_argv(
            "container", ["fixed", "upload"], stdin_path=str(source), timeout_seconds=5
        ).exit_code
        == 0
    )
    assert destination.read_bytes() == source.read_bytes()


def test_transfer_timeout_kills_its_process_group(tmp_path, monkeypatch):
    spawn = subprocess.Popen
    children = []

    def process(argv, **kwargs):
        child = spawn([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(transfer.subprocess, "Popen", process)
    result = transfer.exec_file_argv(
        "container", ["fixed"], stdout_path=str(tmp_path / "output"), timeout_seconds=0.05
    )
    assert result.timed_out and result.exit_code == 124
    assert children[0].poll() is not None


@pytest.mark.parametrize("arguments", [{}, {"stdin_path": "in", "stdout_path": "out"}])
def test_transfer_refuses_ambiguous_file_direction(arguments):
    with pytest.raises(ValueError, match="one file direction"):
        transfer.exec_file_argv("container", ["fixed"], timeout_seconds=1, **arguments)

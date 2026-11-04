"""Container lifecycle contracts against the actual pinned harness recipes."""

import hashlib
import json
import shlex
import signal
import subprocess
import sys
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

from alphaapollo.common.execution.robotics import containers as container

IDENTITY = "sha256:" + "a" * 64


@pytest.fixture(autouse=True)
def approved_providers(tmp_path, monkeypatch):
    components = {}
    for component, name in container.PROVIDER_DISTRIBUTIONS.items():
        wheel = tmp_path / f"{name.replace('-', '_')}-0.1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(
                f"{name.replace('-', '_')}-0.1.0.dist-info/METADATA",
                f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1.0\n",
            )
        components[component] = {
            "wheel": str(wheel),
            "revision": "b" * 40,
            "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        }
    manifest = tmp_path / "approved.json"
    manifest.write_text(json.dumps({"components": components}))
    monkeypatch.setenv(container.PROVIDER_MANIFEST_ENV, str(manifest))
    return manifest


def test_container_cli_bootstraps_without_installed_alphaapollo(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-S", container.__file__, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "{build,exec}" in result.stdout


@pytest.mark.parametrize("name", container.CATALOG)
def test_render_retains_verified_sources(name):
    checkout = container.project() / "third_party/vla-evaluation-harness"
    container.check(checkout)
    recipe, changes = container.render(checkout, name)
    assert "rm -rf /app/" not in recipe
    assert "&& rm -rf .git" not in recipe
    assert "git -C /workspace restore .dockerignore" in recipe
    assert f"ALPHAAPOLLO_ROBOTICS_SOURCES={container.SOURCES}" in recipe
    assert recipe.count("ENTRYPOINT [") == 1
    conda = container.CATALOG[name]["conda"]
    libraries = f"ENV LD_LIBRARY_PATH=/opt/conda/envs/{conda}/lib:${{LD_LIBRARY_PATH}}"
    assert libraries in recipe
    assert recipe.index(libraries) < recipe.index("ENTRYPOINT [")
    assert "python=3.8" not in recipe
    assert changes
    for key in container.CATALOG[name]["pins"]:
        assert f"ARG {key}" in recipe
    if name in {"libero", "liberopro"}:
        assert "numpy==1.26.4 mujoco==2.3.7" in recipe
        assert "numpy==1.22.4" not in recipe
        assert "Physical-Intelligence/openpi.git" in recipe
        assert container.VERSIONS["openpi"] in recipe
    else:
        assert "numpy==1.26.4" not in recipe
    assert '"pyarrow>=15,<26"' in recipe


@pytest.mark.parametrize("name", container.CATALOG)
def test_compat_layer_installs_native_agent_generation_dependency(name):
    # OpenAICompatibleGenerationBackend imports openai lazily at client
    # construction; without the package in the image the native Agent
    # example fails with ModuleNotFoundError before its first request.
    checkout = container.project() / "third_party/vla-evaluation-harness"
    container.check(checkout)
    recipe, _ = container.render(checkout, name)
    assert '"openai>=1.23.6,<3"' in recipe


def test_recipe_rejects_unexpected_upstream_change():
    with pytest.raises(ValueError, match="upstream recipe changed"):
        container.replace("python=3.9", "python=3.8", "python=3.11")
    with pytest.raises(ValueError, match="2 occurrences"):
        container.replace("one", "one", "two", count=2)


@pytest.mark.parametrize("name,count", [("libero", 1), ("liberopro", 1), ("robocasa", 2)])
def test_every_pinned_fetch_has_transport_timeout_without_source_edits(name, count):
    checkout = container.project() / "third_party/vla-evaluation-harness"
    spec = container.CATALOG[name]
    path = checkout / f"docker/Dockerfile.{spec['recipe']}"
    original = path.read_bytes()
    recipe, changes = container.render(checkout, name)
    command = "git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 fetch -q --depth 1 origin"
    assert recipe.count(command) == count
    assert "git fetch -q --depth 1 origin" not in recipe
    for pin in spec["pins"]:
        assert f'{command} "${{{pin}}}"' in recipe
    assert path.read_bytes() == original
    assert "Fail Git HTTP fetches after 60 seconds below 1000 bytes/s" in changes


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    # Podman's runroot limit is host-wide, independent of pytest's long node names.
    monkeypatch.setattr(container, "root", lambda value: Path(value))
    monkeypatch.setattr(container, "inspect", lambda *args: IDENTITY)
    providers, _ = container._provider_wheels()
    monkeypatch.setattr(
        container, "_image_provider_identity", lambda *args: container._provider_identity(providers)
    )
    args = Namespace(
        command="exec",
        env="robocasa",
        engine="podman",
        root=str(tmp_path),
        gpu="6",
        runtime=None,
        remainder=["python", "-c", "print('prepared')"],
        base_image=None,
    )
    recipe, _ = container.render(
        container.project() / "third_party/vla-evaluation-harness", "robocasa"
    )
    proof = {
        "version": 2,
        "providers": providers,
        "providers_sha256": container._provider_identity(providers),
        "status": "BUILT",
        "environment": "robocasa",
        "engine": "podman",
        "image_id": IDENTITY,
        "harness_revision": container.REVISION,
        "recipe_sha256": container.digest(recipe),
        "source_pins": container.CATALOG["robocasa"]["pins"],
    }
    (tmp_path / "robocasa.json").write_text(json.dumps(proof))
    return args, proof


def test_exec_plan_keeps_host_simulator_outside_container(inputs):
    args, _ = inputs
    command, env, name = container.plan(args)
    assert command[command.index("--name") + 1] == name
    assert name.startswith("alphaapollo-robocasa-")
    assert IDENTITY in command
    assert "nvidia.com/gpu=6" in command
    assert "-p" not in command
    assert "alphaapollo.common.execution.robotics.worker" not in command
    mounts = [command[index + 1] for index, item in enumerate(command) if item == "--mount"]
    assert len(mounts) == 7
    assert "dst=/opt/alphaapollo/alphaapollo,ro" in mounts[0]
    assert "dst=/opt/alphaapollo/requirements,ro" in mounts[1]
    assert all("third_party" not in item for item in mounts)
    assert all(f"src={args.root}," not in item and "/storage" not in item for item in mounts)
    assert env["TMPDIR"] == str(Path(args.root) / "tmp")
    assert f"TORCH_HOME={args.root}/cache/torch" in command


@pytest.mark.parametrize("gpu", ["all", "5,6", "-1", "", "device=6"])
def test_gpu_selection_never_expands_to_unowned_devices(inputs, gpu):
    args, _ = inputs
    args.gpu = gpu
    with pytest.raises(ValueError, match="one nonnegative"):
        container.plan(args)


def test_legacy_runtime_explicitly_maps_one_physical_gpu(inputs):
    args, _ = inputs
    args.runtime = "/usr/bin/nvidia-container-runtime"
    command, _, _ = container.plan(args)
    assert "NVIDIA_VISIBLE_DEVICES=6" in command
    assert "CUDA_VISIBLE_DEVICES=0" in command
    assert "nvidia.com/gpu=6" not in command
    assert args.runtime in command


def test_receipt_tampering_fails_before_start(inputs):
    args, proof = inputs
    proof["recipe_sha256"] = "f" * 64
    (Path(args.root) / "robocasa.json").write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="receipt does not match"):
        container.plan(args)


@pytest.mark.parametrize("value", ["/", "/tmp/worker", "relative/path", "/data/" + "x" * 60])
def test_unsafe_or_unusable_data_root_rejected(value):
    with pytest.raises(ValueError):
        container.root(value)


def test_failed_build_cannot_leave_ready_receipt(inputs, monkeypatch):
    args, _ = inputs
    args.command = "build"
    actual = subprocess.run

    def execute(command, **kwargs):
        if command[0] == "git":
            return actual(command, **kwargs)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(container.subprocess, "run", execute)
    with pytest.raises(subprocess.CalledProcessError):
        container.build(args)
    assert not (Path(args.root) / "robocasa.json").exists()


@pytest.mark.parametrize("engine", ["podman", "docker"])
def test_build_binds_resolved_base_id_and_records_uncertified_image(inputs, monkeypatch, engine):
    args, _ = inputs
    args.command = "build"
    args.engine = engine
    args.base_image = "explicit-base:tag"
    actual = subprocess.run
    commands = []

    def execute(command, **kwargs):
        if command[0] == "git":
            return actual(command, **kwargs)
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(container.subprocess, "run", execute)
    container.build(args)
    proof = json.loads((Path(args.root) / "robocasa.json").read_text())
    assert proof["base_image_id"] == proof["image_id"] == IDENTITY
    assert proof["runtime_verified"] is False
    assert proof["version"] == 2
    assert proof["providers_sha256"] == container._provider_identity(proof["providers"])
    staged = Path(commands[0][-1]) / container.PROVIDER_DIRECTORY
    for record in proof["providers"]:
        assert (
            hashlib.sha256((staged / record["filename"]).read_bytes()).hexdigest()
            == record["sha256"]
        )
    assert json.loads((staged / "providers.json").read_text()) == proof["providers"]
    assert f"BASE_IMAGE={IDENTITY}" in commands[0]
    assert "BASE_IMAGE=explicit-base:tag" not in commands[0]
    if engine == "podman":
        assert commands[0][commands[0].index("--format") + 1] == "docker"
        assert "--layers" in commands[0]
    else:
        assert "--format" not in commands[0]
        assert "--layers" not in commands[0]


def test_cleanup_timeout_still_reaps_owned_engine_process(inputs, monkeypatch):
    args, _ = inputs
    events = []

    class Child:
        def wait(self, timeout=None):
            events.append(("wait", timeout))
            if timeout is None:
                raise KeyboardInterrupt
            return 0

        def poll(self):
            return None

        def terminate(self):
            events.append(("terminate", None))

    monkeypatch.setattr(container, "plan", lambda args: (["owned-engine"], {}, "owned-container"))
    monkeypatch.setattr(container.subprocess, "Popen", lambda *args, **kwargs: Child())

    def cleanup(command, **kwargs):
        assert command[-3:] == ["rm", "-f", "owned-container"]
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(container.subprocess, "run", cleanup)
    with pytest.raises(subprocess.TimeoutExpired):
        container.run(args)
    assert ("terminate", None) in events
    assert ("wait", 10) in events


def test_interrupt_removes_only_the_container_named_by_real_plan(inputs, monkeypatch):
    args, _ = inputs
    started, removed = [], []

    class Child:
        def wait(self, timeout=None):
            if timeout is None:
                raise KeyboardInterrupt
            return 0

        def poll(self):
            return 0

    def launch(command, **kwargs):
        started.append(command[command.index("--name") + 1])
        return Child()

    actual = subprocess.run

    def cleanup(command, **kwargs):
        if command[0] == "git":
            return actual(command, **kwargs)
        assert command[-3:-1] == ["rm", "-f"]
        removed.append(command[-1])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(container.subprocess, "run", cleanup)
    # check_output uses subprocess.Popen too; source validation was already
    # exercised by the real-recipe tests, so isolate only the container process.
    monkeypatch.setattr(container, "check", lambda *args: None)
    monkeypatch.setattr(container.subprocess, "Popen", launch)
    assert container.run(args) == 130
    assert len(started) == 1 and started == removed
    assert removed[0].startswith("alphaapollo-robocasa-")
    assert "verify" not in removed


def test_repeated_termination_cannot_interrupt_owned_container_cleanup(inputs, monkeypatch):
    args, _ = inputs
    original = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    events = []

    class Child:
        def wait(self, timeout=None):
            if timeout is None:
                signal.raise_signal(signal.SIGTERM)
            events.append("reaped")
            return 0

        def poll(self):
            return None

        def terminate(self):
            events.append("terminated")

    def cleanup(command, **kwargs):
        assert command[-3:] == ["rm", "-f", "owned-container"]
        for sig in original:
            assert signal.getsignal(sig) == signal.SIG_IGN
            signal.raise_signal(sig)
        events.append("removed")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(container, "plan", lambda args: (["owned-engine"], {}, "owned-container"))
    monkeypatch.setattr(container.subprocess, "Popen", lambda *args, **kwargs: Child())
    monkeypatch.setattr(container.subprocess, "run", cleanup)
    assert container.run(args) == 130
    assert events == ["removed", "terminated", "reaped"]
    assert {sig: signal.getsignal(sig) for sig in original} == original


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "value").write_text("complete pinned content")
    subprocess.run(["git", "-C", str(source), "add", "value"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    directory = tmp_path / "builds/mirrors"
    directory.mkdir(parents=True)
    repository = directory / "robocasa"
    subprocess.run(
        ["git", "clone", "--bare", "--no-hardlinks", "-q", str(source), str(repository)], check=True
    )
    origin = container.CATALOG["robocasa"]["mirrors"]["ROBOCASA365_REF"][1]
    subprocess.run(
        ["git", "-C", str(repository), "remote", "set-url", "origin", origin], check=True
    )
    robosuite = directory / "robosuite"
    subprocess.run(
        ["git", "clone", "--bare", "--no-hardlinks", "-q", str(source), str(robosuite)],
        check=True,
    )
    suite_origin = container.CATALOG["robocasa"]["mirrors"]["ROBOSUITE_REF"][1]
    subprocess.run(
        ["git", "-C", str(robosuite), "remote", "set-url", "origin", suite_origin], check=True
    )
    monkeypatch.setitem(
        container.CATALOG["robocasa"], "pins", {"ROBOCASA365_REF": commit, "ROBOSUITE_REF": commit}
    )
    return directory, repository, commit, origin


def test_mirror_validates_real_bare_objects_without_changing_origin(mirror, tmp_path):
    directory, repository, commit, origin = mirror
    original = (repository / "config").read_bytes()
    path, records = container.mirrors(str(directory), tmp_path, "robocasa")
    assert path == directory
    assert records == [
        {"name": "robocasa", "origin": origin, "commit": commit},
        {
            "name": "robosuite",
            "origin": container.CATALOG["robocasa"]["mirrors"]["ROBOSUITE_REF"][1],
            "commit": commit,
        },
    ]
    assert (repository / "config").read_bytes() == original


@pytest.mark.parametrize(
    "failure", ["missing", "origin", "commit", "promisor", "alternates", "blob", "escape"]
)
def test_mirror_rejects_invalid_or_incomplete_source(mirror, tmp_path, monkeypatch, failure):
    directory, repository, _, _ = mirror
    if failure == "missing":
        repository.rename(directory / "other")
    elif failure == "origin":
        subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "remote",
                "set-url",
                "origin",
                "https://example.invalid/untrusted.git",
            ],
            check=True,
        )
    elif failure == "commit":
        monkeypatch.setitem(container.CATALOG["robocasa"], "pins", {"ROBOCASA365_REF": "f" * 40})
    elif failure == "promisor":
        subprocess.run(
            ["git", "-C", str(repository), "config", "remote.origin.promisor", "true"], check=True
        )
    elif failure == "alternates":
        (repository / "objects/info/alternates").write_text(str(tmp_path / "source/.git/objects"))
    elif failure == "blob":
        blob = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "HEAD:value"], text=True
        ).strip()
        (repository / "objects" / blob[:2] / blob[2:]).unlink()
    elif failure == "escape":
        moved = tmp_path / "escaped"
        repository.rename(moved)
        repository.symlink_to(moved, target_is_directory=True)
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        container.mirrors(str(directory), tmp_path, "robocasa")


def test_mirror_rejects_runtime_cache_and_docker(mirror, inputs):
    args, _ = inputs
    args.command, args.engine, args.mirror = "build", "docker", str(mirror[0])
    with pytest.raises(ValueError, match="only by Podman"):
        container.build(args)
    with pytest.raises(ValueError, match="ROOT/builds/mirrors"):
        container.mirrors(str(Path(args.root) / "cache"), Path(args.root), "robocasa")


def test_mirror_rejects_internal_objects_symlink_even_when_host_git_can_read(mirror, tmp_path):
    directory, repository, commit, _ = mirror
    objects = repository / "objects"
    external = tmp_path / "external-objects"
    objects.rename(external)
    objects.symlink_to(external, target_is_directory=True)
    subprocess.run(
        ["git", "-C", str(repository), "cat-file", "-e", f"{commit}^{{commit}}"], check=True
    )
    with pytest.raises(ValueError, match="symbolic links"):
        container.mirrors(str(directory), tmp_path, "robocasa")


def test_mirror_closure_cannot_borrow_host_alternate_objects(mirror, tmp_path, monkeypatch):
    directory, repository, commit, _ = mirror
    blob = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD:value"], text=True
    ).strip()
    (repository / "objects" / blob[:2] / blob[2:]).unlink()
    monkeypatch.setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", str(tmp_path / "source/.git/objects"))
    subprocess.run(
        ["git", "-C", str(repository), "rev-list", "--objects", "--missing=error", commit],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with pytest.raises(subprocess.CalledProcessError):
        container.mirrors(str(directory), tmp_path, "robocasa")


def test_build_mirror_mounts_are_readonly_and_preserve_base_config(mirror, inputs, monkeypatch):
    args, _ = inputs
    args.command, args.mirror = "build", str(mirror[0])
    actual_run, actual_output = subprocess.run, subprocess.check_output
    commands = []

    def output(command, **kwargs):
        if command[0] == "git":
            return actual_output(command, **kwargs)
        commands.append(command)
        assert "--network" in command and "none" in command
        assert "NVIDIA_VISIBLE_DEVICES=void" in command
        return "[safe]\n\tdirectory = /existing\n"

    def execute(command, **kwargs):
        if command[0] == "git":
            return actual_run(command, **kwargs)
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(container.subprocess, "check_output", output)
    monkeypatch.setattr(container.subprocess, "run", execute)
    container.build(args)
    probe, cleanup, build = commands
    assert cleanup[-3:] == ["rm", "-f", probe[probe.index("--name") + 1]]
    volumes = [build[index + 1] for index, item in enumerate(build) if item == "--volume"]
    assert f"{mirror[0]}:/opt/alphaapollo/git-mirrors:ro" in volumes
    config = Path(next(value.split(":")[0] for value in volumes if ":/etc/gitconfig:" in value))
    contents = config.read_text()
    assert contents.startswith("[safe]\n\tdirectory = /existing\n")
    assert mirror[3] in contents and "file:///opt/alphaapollo/git-mirrors/robocasa" in contents
    proof = json.loads((Path(args.root) / "robocasa.json").read_text())
    assert proof["mirrors"][0]["commit"] == mirror[2]
    assert "safe" not in proof
    args.command, args.mirror = "exec", None
    command, _, _ = container.plan(args)
    assert not any(
        "/git-mirrors" in value or "/etc/gitconfig" in value or "/builds/" in value
        for value in command
    )


def test_base_config_probe_failure_still_removes_owned_container(tmp_path, monkeypatch):
    removed = []

    def fail(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    def cleanup(command, **kwargs):
        removed.append(command)

    monkeypatch.setattr(container.subprocess, "check_output", fail)
    monkeypatch.setattr(container.subprocess, "run", cleanup)
    with pytest.raises(subprocess.TimeoutExpired):
        container.gitconfig(["podman"], IDENTITY, {}, tmp_path, [])
    assert len(removed) == 1 and removed[0][-1].startswith("alphaapollo-gitconfig-")


@pytest.fixture
def asset_cache(tmp_path):
    source = tmp_path / "assets"
    for directory in ("textures", "fixtures", "objects", "generative_textures"):
        (source / directory).mkdir(parents=True)
        (source / directory / "payload.bin").write_bytes(directory.encode())
    return source


@pytest.fixture
def liberopro_asset_cache(tmp_path, monkeypatch):
    source = tmp_path / "liberopro-assets"
    files = {}
    oids = {}
    for relative, contents in (
        ("bddl_files/libero_goal_object/task.bddl", b"bddl"),
        ("init_files/libero_goal_object/task.pruned_init", b"states"),
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        files[relative] = hashlib.sha256(contents).hexdigest()
        oids[relative] = hashlib.sha1(
            f"blob {len(contents)}\0".encode("ascii") + contents
        ).hexdigest()
    revision = container.VERSIONS["liberopro-assets"]
    cache = source / ".cache" / "huggingface" / "trees" / f"{revision}.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"files": {key: {"blob_id": oid} for key, oid in oids.items()}}))
    tree_digest = hashlib.sha256(
        "".join(f"{key}\t{oids[key]}\n" for key in sorted(oids)).encode("utf-8")
    ).hexdigest()
    monkeypatch.setattr(
        container,
        "LIBEROPRO_ASSET_SCRIPT",
        container.LIBEROPRO_ASSET_SCRIPT.replace(
            container.VERSIONS["liberopro-asset-tree-sha256"], tree_digest
        ),
    )
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "hf_revision": "c86fc3b8293185a6f373677018ff3e37f8391602",
                "files": files,
            }
        )
    )
    return source


def _measure_liberopro_assets(source: Path) -> dict:
    output = subprocess.check_output(
        [sys.executable, "-I", "-S", "-c", container.LIBEROPRO_ASSET_SCRIPT, str(source)],
        text=True,
    )
    return {**json.loads(output), "benchmark": "liberopro"}


def test_asset_digest_covers_content_and_names(asset_cache):
    original = container.assets(str(asset_cache))
    file = asset_cache / "objects/payload.bin"
    file.write_bytes(b"changed")
    changed = container.assets(str(asset_cache))
    assert changed["sha256"] != original["sha256"]
    file.rename(file.with_name("renamed.bin"))
    assert container.assets(str(asset_cache))["sha256"] != changed["sha256"]
    assert original["files"] == 4
    assert original["path"] == str(asset_cache)


def test_liberopro_asset_digest_binds_manifest_and_payload(liberopro_asset_cache):
    original = _measure_liberopro_assets(liberopro_asset_cache)
    assert original["benchmark"] == "liberopro"
    assert original["files"] == 2

    manifest = liberopro_asset_cache / "manifest.json"
    value = json.loads(manifest.read_text())
    value["snapshot_note"] = "published-snapshot-1"
    manifest.write_text(json.dumps(value))
    assert _measure_liberopro_assets(liberopro_asset_cache)["sha256"] != original["sha256"]


def test_liberopro_asset_cache_rejects_forged_declared_manifest_id(
    liberopro_asset_cache,
):
    manifest = liberopro_asset_cache / "manifest.json"
    value = json.loads(manifest.read_text())
    value["manifest_id"] = "a" * 64
    manifest.write_text(json.dumps(value))

    with pytest.raises(subprocess.CalledProcessError):
        _measure_liberopro_assets(liberopro_asset_cache)


def test_liberopro_asset_cache_rejects_forged_published_file(liberopro_asset_cache):
    path = liberopro_asset_cache / "bddl_files/libero_goal_object/task.bddl"
    path.write_bytes(b"forged bddl")
    manifest = liberopro_asset_cache / "manifest.json"
    value = json.loads(manifest.read_text())
    value["files"]["bddl_files/libero_goal_object/task.bddl"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    manifest.write_text(json.dumps(value))

    with pytest.raises(subprocess.CalledProcessError):
        _measure_liberopro_assets(liberopro_asset_cache)


def test_liberopro_asset_cache_requires_pinned_tree(liberopro_asset_cache):
    cache = (
        liberopro_asset_cache
        / ".cache/huggingface/trees"
        / f"{container.VERSIONS['liberopro-assets']}.json"
    )
    cache.unlink()
    with pytest.raises(subprocess.CalledProcessError):
        _measure_liberopro_assets(liberopro_asset_cache)


def test_liberopro_asset_copy_keeps_verified_manifest(liberopro_asset_cache, tmp_path):
    destination = tmp_path / "copied"
    record = _measure_liberopro_assets(liberopro_asset_cache)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            container.LIBEROPRO_ASSET_SCRIPT,
            str(liberopro_asset_cache),
            str(destination),
            record["sha256"],
        ],
        check=True,
    )
    assert (destination / "manifest.json").read_bytes() == (
        liberopro_asset_cache / "manifest.json"
    ).read_bytes()
    assert (destination / "bddl_files/libero_goal_object/task.bddl").read_bytes() == b"bddl"
    tree = Path(".cache/huggingface/trees") / f"{container.VERSIONS['liberopro-assets']}.json"
    assert (destination / tree).read_bytes() == (liberopro_asset_cache / tree).read_bytes()


@pytest.mark.parametrize("invalid", ["relative", "missing", "empty", "link", "fifo", "file"])
def test_asset_cache_rejects_invalid_trees(asset_cache, invalid):
    supplied = asset_cache
    if invalid == "relative":
        supplied = Path("assets")
    elif invalid == "missing":
        supplied = asset_cache / "missing"
    elif invalid == "empty":
        (asset_cache / "objects/payload.bin").unlink()
    elif invalid == "link":
        (asset_cache / "link").symlink_to(asset_cache / "objects", target_is_directory=True)
    elif invalid == "fifo":
        import os

        os.mkfifo(asset_cache / "fifo")
    elif invalid == "file":
        (asset_cache / "objects/payload.bin").unlink()
        (asset_cache / "objects").rmdir()
        (asset_cache / "objects").write_bytes(b"not a directory")
    with pytest.raises(subprocess.CalledProcessError):
        container.assets(str(supplied))


@pytest.mark.parametrize("value", ["/data/cache:rw", "/data/cache\nother", "/data/cache\rother"])
def test_asset_cache_rejects_volume_separators(value):
    with pytest.raises(ValueError, match="separators"):
        container.assets(value)


@pytest.mark.parametrize("benchmark,engine", [("libero", "podman"), ("robocasa", "docker")])
def test_assets_reject_unsupported_builds_before_side_effects(inputs, benchmark, engine):
    args, _ = inputs
    args.env, args.engine, args.assets = benchmark, engine, "/absent"
    with pytest.raises(ValueError, match="only by RoboCasa/LIBERO-Pro Podman"):
        container.build(args)
    assert not (Path(args.root) / "builds").exists()


def test_liberopro_build_requires_prepared_assets_before_side_effects(inputs):
    args, _ = inputs
    args.command, args.env, args.assets = "build", "liberopro", None
    with pytest.raises(ValueError, match="require --assets"):
        container.build(args)
    assert not (Path(args.root) / "builds").exists()


def test_assets_build_mount_digest_and_receipt(inputs, asset_cache, monkeypatch):
    args, _ = inputs
    args.command, args.env, args.assets = "build", "robocasa", str(asset_cache)
    actual = subprocess.run
    commands = []

    def execute(command, **kwargs):
        if command[0] == "git" or command[0] == sys.executable:
            return actual(command, **kwargs)
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(container.subprocess, "run", execute)
    container.build(args)
    proof = json.loads((Path(args.root) / "robocasa.json").read_text())
    assert proof["assets"] == container.assets(str(asset_cache))
    assert proof["runtime_verified"] is False
    assert f"{asset_cache}:/opt/alphaapollo/asset-cache:ro" in commands[0]
    assert f"ROBOCASA_ASSETS_SHA256={proof['assets']['sha256']}" in commands[0]


def test_liberopro_build_mounts_pinned_snapshot(inputs, liberopro_asset_cache, monkeypatch):
    args, _ = inputs
    args.command, args.env, args.assets = "build", "liberopro", str(liberopro_asset_cache)
    actual = subprocess.run
    commands = []

    def execute(command, **kwargs):
        if command[0] == "git" or command[0] == sys.executable:
            return actual(command, **kwargs)
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(container.subprocess, "run", execute)
    container.build(args)
    proof = json.loads((Path(args.root) / "liberopro.json").read_text())
    assert proof["assets"] == container.assets(str(liberopro_asset_cache), "liberopro")
    assert f"{liberopro_asset_cache}:/opt/alphaapollo/asset-cache:ro" in commands[0]
    assert f"LIBEROPRO_ASSETS_SHA256={proof['assets']['sha256']}" in commands[0]


@pytest.mark.parametrize("representation", ["source", "rendered"])
def test_asset_copy_verifies_actual_payload_and_preserves_tracked_source(
    asset_cache, tmp_path, representation
):
    repository = tmp_path / "repository"
    destination = repository / "robocasa/models/assets"
    destination.mkdir(parents=True)
    tracked = destination / "README.md"
    tracked.write_text("official pinned source")
    (asset_cache / "README.md").write_text("cached file must not overwrite source")
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    record = container.assets(str(asset_cache))
    script = container.ASSET_SCRIPT
    if representation == "rendered":
        recipe, _ = container.render(
            container.project() / "third_party/vla-evaluation-harness", "robocasa"
        )
        line = next(line for line in recipe.splitlines() if line.lstrip().startswith("python -c "))
        script = shlex.split(line.rstrip().removesuffix("\\"))[2]
    command = [
        sys.executable,
        "-I",
        "-S",
        "-c",
        script,
        str(asset_cache),
        str(destination),
        record["sha256"],
    ]
    subprocess.run(command, check=True)
    assert tracked.read_text() == "official pinned source"
    for directory in ("textures", "fixtures", "objects", "generative_textures"):
        assert (destination / directory / "payload.bin").read_bytes() == directory.encode()
    (asset_cache / "objects/payload.bin").write_bytes(b"modified during build")
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode != 0
    assert "changed after build planning" in failed.stderr


def test_robocasa_asset_branch_follows_dependency_layers_and_keeps_default_downloader():
    checkout = container.project() / "third_party/vla-evaluation-harness"
    rendered, _ = container.render(checkout, "robocasa")
    original = (checkout / "docker/Dockerfile.robocasa365").read_text()
    assert rendered.index("ARG ROBOCASA_ASSETS_SHA256") > rendered.index("uv pip install")
    assert 'else echo "y" | python robocasa/scripts/download_kitchen_assets.py; fi' in rendered
    assert rendered.count("python robocasa/scripts/setup_macros.py") == 1
    assert "ARG ROBOCASA_ASSETS_SHA256" not in original


@pytest.mark.parametrize("benchmark", ["calvin", "robomme"])
def test_cli_rejects_unrelated_benchmarks(benchmark):
    with pytest.raises(SystemExit) as error:
        container.main(["build", "--env", benchmark, "--root", "/data/containers"])
    assert error.value.code == 2


def test_exec_requires_an_explicit_command(inputs):
    args, _ = inputs
    args.remainder = []
    with pytest.raises(ValueError, match="command after --"):
        container.plan(args)


def test_host_network_is_explicit_for_loopback_model_services(inputs):
    args, _ = inputs
    command, _, _ = container.plan(args)
    assert "--network" not in command
    args.network = "host"
    command, _, _ = container.plan(args)
    assert command[command.index("--network") + 1] == "host"
    assert "-p" not in command


def test_container_direct_file_reaches_own_validation_without_apollo_import(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            container.__file__,
            "exec",
            "--env",
            "libero",
            "--root",
            str(tmp_path),
            "--runtime",
            "invalid-without-gpu",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--runtime requires an explicit --gpu" in result.stderr
    assert "ModuleNotFoundError" not in result.stderr


@pytest.mark.parametrize(
    "name,numpy",
    [("libero", "1.26.4"), ("liberopro", "1.26.4"), ("vlabench", "1.25.0"), ("robocasa", "2.2.5")],
)
def test_render_installs_only_explicit_providers_with_existing_numpy(name, numpy):
    providers, _ = container._provider_wheels()
    recipe, _ = container.render(container.project() / "third_party/vla-evaluation-harness", name)
    install = next(line for line in recipe.splitlines() if "sha256sum --check" in line)
    for record in providers:
        assert record["sha256"] in install
        assert "--reinstall-package " + record["distribution"] in install
        assert f"/opt/alphaapollo/provider-wheels/{record['filename']}" in install
    assert f"numpy=={numpy}" in install
    assert install.count("uv pip install") == 1
    assert f'{container.PROVIDER_LABEL}="{container._provider_identity(providers)}"' in recipe
    assert "rm -rf /workspace/.alpha-provider-wheels && git" in recipe


@pytest.mark.parametrize("failure", ["absent", "missing", "digest", "metadata", "revision"])
def test_provider_rejection_precedes_build_side_effects(
    inputs, approved_providers, monkeypatch, failure
):
    args, proof = inputs
    args.command = "build"
    manifest = json.loads(approved_providers.read_text())
    if failure == "absent":
        monkeypatch.delenv(container.PROVIDER_MANIFEST_ENV)
    elif failure == "missing":
        del manifest["components"]["diana"]
    elif failure == "digest":
        Path(manifest["components"]["core"]["wheel"]).write_bytes(b"changed")
    elif failure == "metadata":
        manifest["components"]["core"] = manifest["components"]["diana"]
    else:
        manifest["components"]["core"]["revision"] = "main"
    approved_providers.write_text(json.dumps(manifest))

    def unexpected(*args, **kwargs):
        pytest.fail("invalid providers must not invoke any subprocess")

    monkeypatch.setattr(container.subprocess, "run", unexpected)
    monkeypatch.setattr(container.subprocess, "check_output", unexpected)
    with pytest.raises(ValueError):
        container.build(args)
    assert not (Path(args.root) / "builds").exists()
    assert json.loads((Path(args.root) / "robocasa.json").read_text()) == proof


def test_legacy_image_receipt_requires_provider_rebuild(inputs, monkeypatch):
    args, proof = inputs
    del proof["providers"]
    (Path(args.root) / "robocasa.json").write_text(json.dumps(proof))
    monkeypatch.setattr(container, "inspect", lambda *args: pytest.fail("must not inspect image"))
    with pytest.raises(ValueError, match="approved provider wheels; rebuild"):
        container.plan(args)


def test_provider_receipt_and_image_label_must_agree(inputs, monkeypatch):
    args, proof = inputs
    monkeypatch.setattr(container, "_image_provider_identity", lambda *args: "f" * 64)
    with pytest.raises(ValueError, match="image provider identity does not match"):
        container.plan(args)
    proof["providers"][0]["sha256"] = "c" * 64
    (Path(args.root) / "robocasa.json").write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="receipt does not match"):
        container.plan(args)


def test_exec_uses_image_providers_without_original_host_wheels(
    inputs, approved_providers, monkeypatch
):
    args, _ = inputs
    for entry in json.loads(approved_providers.read_text())["components"].values():
        Path(entry["wheel"]).unlink()
    monkeypatch.delenv(container.PROVIDER_MANIFEST_ENV)
    command, _, _ = container.plan(args)
    assert IDENTITY in command


def test_provider_bytes_changed_during_staging_never_reach_engine(inputs, monkeypatch):
    args, _ = inputs
    args.command = "build"
    actual = container.shutil.copyfile

    def corrupt(source, destination):
        actual(source, destination)
        Path(destination).write_bytes(b"modified after approval")

    monkeypatch.setattr(container.shutil, "copyfile", corrupt)
    monkeypatch.setattr(container, "engine", lambda *args: pytest.fail("must not invoke engine"))
    with pytest.raises(ValueError, match="changed during staging"):
        container.build(args)

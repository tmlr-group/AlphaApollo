# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Build the harness-derived RoboCasa image and execute explicit commands.

The pinned upstream Dockerfile owns simulator dependencies. This module records
the small compatibility edits, keeps real Git identities, and owns containers.
It does not start a policy server or change controller/tool semantics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import uuid
from pathlib import Path

VERSIONS = json.loads(Path(__file__).with_name("versions.json").read_text(encoding="utf-8"))
REVISION = VERSIONS["vla-evaluation-harness"]
SOURCES = "/opt/alphaapollo/sources"
CATALOG = {
    "robocasa": {
        "recipe": "robocasa365",
        "conda": "robocasa365",
        "pins": {
            "ROBOCASA365_REF": VERSIONS["robocasa"],
            "ROBOSUITE_REF": VERSIONS["robosuite"],
        },
        "sources": {"robocasa": "/app/robocasa365", "robosuite": "/app/robosuite"},
        "mirrors": {
            "ROBOCASA365_REF": ("robocasa", "https://github.com/robocasa/robocasa.git"),
            "ROBOSUITE_REF": ("robosuite", "https://github.com/ARISE-Initiative/robosuite.git"),
        },
    },
}


# One stdlib program measures the host cache and verifies the bytes copied in
# the image. Keeping it self-contained also supports the uninstalled CLI.
ASSET_SCRIPT = r"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

source = Path(sys.argv[1])
if not source.is_absolute() or source.resolve() != source or not source.is_dir():
    raise ValueError("--assets must be an existing absolute directory without symlinks")
files = []
for directory, dirs, names in os.walk(source, followlinks=False):
    for name in dirs + names:
        path = Path(directory) / name
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"asset cache contains a link or special file: {path}")
        if name == ".git":
            raise ValueError(f"asset cache contains Git metadata: {path}")
    files.extend(Path(directory) / name for name in names)
for required in ("textures", "fixtures", "objects", "generative_textures"):
    if not (source / required).is_dir() or not any(
        path.relative_to(source).parts[0] == required for path in files
    ):
        raise ValueError(f"asset cache requires nonempty {required}/")
destination = Path(sys.argv[2]) if len(sys.argv) > 2 else None
tracked = set()
if destination is not None:
    repository = destination.parents[2]
    prefix = destination.relative_to(repository)
    tracked = {
        Path(os.fsdecode(name)).relative_to(prefix)
        for name in subprocess.check_output(
            ["git", "-C", str(repository), "ls-files", "-z", "--", str(prefix)]
        ).split(b"\0") if name
    }
tree = hashlib.sha256()
size = 0
for path in sorted(files, key=lambda path: path.relative_to(source).as_posix()):
    relative = path.relative_to(source)
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"asset cache changed to a symlink: {path}")
    target = path
    if destination is not None and relative not in tracked:
        target = destination / relative
        if target.resolve() != target:
            raise ValueError(f"asset destination contains a symlink: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    content = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            content.update(block)
            size += len(block)
    tree.update(os.fsencode(relative.as_posix()) + b"\0" + content.digest())
result = {"path": str(source), "sha256": tree.hexdigest(), "files": len(files), "bytes": size}
if destination is not None:
    if result["sha256"] != sys.argv[3]:
        raise ValueError("asset cache content changed after build planning")
    subprocess.run(["git", "-C", str(repository), "diff", "--exit-code", "HEAD"], check=True)
print(json.dumps(result))
"""


def assets(value: str) -> dict:
    """Validate and hash every cache file before invoking the image builder."""
    path = Path(value)
    if any(char in value for char in (":", "\n", "\r")):
        raise ValueError("--assets path cannot contain Podman volume separators or newlines")
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "-S", "-c", ASSET_SCRIPT, str(path)], text=True
        )
    )


def project() -> Path:
    return Path(__file__).resolve().parents[4]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def check(checkout: Path) -> None:
    """Reject wrong, dirty, or incomplete upstream source before side effects."""
    actual = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=normal"], text=True
    ).strip()
    if actual != REVISION or dirty or not (checkout / "src/vla_eval").is_dir():
        raise ValueError(f"harness must be a clean checkout at {REVISION}")


def replace(text: str, old: str, new: str, *, count: int = 1) -> str:
    if text.count(old) != count:
        raise ValueError(f"upstream recipe changed: expected {count} occurrences of {old!r}")
    return text.replace(old, new)


def render(checkout: Path, environment: str) -> tuple[str, list[str]]:
    """Derive a recipe from upstream; exact edits fail closed when it changes."""
    spec = CATALOG[environment]
    source = (checkout / f"docker/Dockerfile.{spec['recipe']}").read_text()
    recipe, changes = source, []
    for location in ("/app/robosuite/.git", "/app/robocasa365/.git"):
        recipe = replace(recipe, f"rm -rf {location}", "true")
    changes.append("Retain the simulator repositories' original .git directories")
    download = (
        "RUN cd /app/robocasa365 \\\n"
        "    && python robocasa/scripts/setup_macros.py \\\n"
        '    && echo "y" | python robocasa/scripts/download_kitchen_assets.py'
    )
    script = shlex.quote(f"exec({ASSET_SCRIPT!r})")
    cached = (
        "ARG ROBOCASA_ASSETS_SHA256\n"
        "RUN cd /app/robocasa365 \\\n"
        "    && python robocasa/scripts/setup_macros.py \\\n"
        '    && if [ -n "$ROBOCASA_ASSETS_SHA256" ]; then \\\n'
        f"        python -c {script} /opt/alphaapollo/asset-cache \\\n"
        '            /app/robocasa365/robocasa/models/assets "$ROBOCASA_ASSETS_SHA256"; \\\n'
        '       else echo "y" | python robocasa/scripts/download_kitchen_assets.py; fi'
    )
    recipe = replace(recipe, download, cached)
    changes.append("Allow a read-only, content-verified RoboCasa asset cache for Podman builds")
    recipe = replace(
        recipe,
        "git fetch -q --depth 1 origin",
        "git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 fetch -q --depth 1 origin",
        count=len(spec["pins"]),
    )
    changes.append("Fail Git HTTP fetches after 60 seconds below 1000 bytes/s")
    marker = (
        f'ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "{spec["conda"]}", "vla-eval"]'
    )
    recipe = replace(recipe, marker, "# AlphaApollo provides the explicit command entrypoint.")
    lines = recipe.splitlines()
    commands = [line for line in lines if line.startswith("CMD ")]
    if len(commands) != 1:
        raise ValueError("upstream recipe must have one CMD")
    recipe = replace(recipe, commands[0], "")
    sources = {**spec["sources"], "vla-evaluation-harness": "/workspace"}
    links = " && ".join(f"ln -s {path} {SOURCES}/{name}" for name, path in sources.items())
    recipe += (
        "\n# Thin AlphaApollo compatibility layer; upstream owns simulator dependencies.\n"
        "COPY . /workspace/\n"
        "RUN git -C /workspace restore .dockerignore && "
        'test -z "$(git -C /workspace status --porcelain --untracked-files=normal)"\n'
        'RUN uv pip install --no-cache-dir "pydantic>=2.7,<3" '
        '"hydra-core>=1.3,<2" "omegaconf>=2.3,<3" "pyyaml>=6,<7" "pillow>=10,<12" '
        '"openai>=1.23.6,<3"\n'
        'RUN uv pip install --no-cache-dir "pyarrow>=15,<26"\n'
        "RUN uv pip install --no-cache-dir "
        f"'openpi-client @ git+https://github.com/robocasa-benchmark/openpi.git@{VERSIONS['robocasa-openpi']}"
        "#subdirectory=packages/openpi-client' 'numpy==2.2.5'\n"
        f"RUN mkdir -p {SOURCES} && {links}\n"
        f"ENV ALPHAAPOLLO_ROBOTICS_SOURCES={SOURCES} PYTHONPATH=/opt/alphaapollo "
        "PYTHONDONTWRITEBYTECODE=1\n"
        f"ENV LD_LIBRARY_PATH=/opt/conda/envs/{spec['conda']}/lib:${{LD_LIBRARY_PATH}}\n"
        f'ENTRYPOINT ["/opt/conda/envs/{spec["conda"]}/bin/python"]\n'
    )
    changes.append(
        "Add only AlphaApollo runtime dependencies, source aliases and Python entrypoint"
    )
    changes.append("Prefer the conda runtime libraries while preserving base library paths")
    return recipe, changes


def root(value: str | Path) -> Path:
    supplied = Path(value).expanduser()
    if not supplied.is_absolute():
        raise ValueError("--root must be an absolute data directory")
    path = supplied.resolve()
    if (
        not path.is_absolute()
        or path == Path(path.anchor)
        or path == Path.home()
        or Path("/tmp").resolve() in (path, *path.parents)
    ):
        raise ValueError("--root must be a dedicated absolute data directory outside /tmp")
    if len(os.fsencode(path / "run")) > 50:
        raise ValueError(
            "--root is too long: Podman runroot must fit within 50 bytes; choose a short data path"
        )
    return path


def engine(name: str, directory: Path) -> list[str]:
    if name == "docker":
        return ["docker"]
    return [
        "podman",
        "--root",
        str(directory / "storage"),
        "--runroot",
        str(directory / "run"),
        "--tmpdir",
        str(directory / "tmp"),
        "--cgroup-manager",
        "cgroupfs",
    ]


def environment(directory: Path) -> dict[str, str]:
    values = dict(os.environ)
    for name in ("tmp", "cache", "config"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    values.update(
        TMPDIR=str(directory / "tmp"),
        TMP=str(directory / "tmp"),
        TEMP=str(directory / "tmp"),
        XDG_CACHE_HOME=str(directory / "cache"),
        XDG_CONFIG_HOME=str(directory / "config"),
    )
    return values


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def inspect(command: list[str], image: str, env: dict[str, str]) -> str:
    value = subprocess.check_output(
        [*command, "image", "inspect", "--format", "{{.Id}}", image], text=True, env=env
    ).strip()
    if re.fullmatch(r"[0-9a-f]{64}", value):
        value = f"sha256:{value}"
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
        raise ValueError("container engine returned an invalid immutable image ID")
    return value


def mirrors(value: str, directory: Path, benchmark: str) -> tuple[Path, list[dict]]:
    """Validate complete genuine repositories without trusting remote rewrites."""
    supplied = Path(value)
    permitted = directory / "builds/mirrors"
    path = supplied.resolve()
    if not supplied.is_absolute() or not path.is_relative_to(permitted) or not path.is_dir():
        raise ValueError(
            "--mirror must be an existing absolute directory under ROOT/builds/mirrors"
        )
    # Validate the mounted repository itself, without host object databases,
    # replacement objects or user-level includes supplying missing content.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
    )
    records = []
    for argument, commit in CATALOG[benchmark]["pins"].items():
        name, origin = CATALOG[benchmark]["mirrors"][argument]
        repository = (path / name).resolve()
        if not repository.is_relative_to(path) or not repository.is_dir():
            raise ValueError(f"missing or escaped mirror: {name}")
        # Git may resolve objects/config/refs on the host through links that
        # cannot exist in the build's deliberately narrower read-only mount.
        if any(item.is_symlink() for item in repository.rglob("*")):
            raise ValueError(f"mirror {name} must not contain symbolic links")
        command = ["git", "-C", str(repository)]
        bare = subprocess.check_output(
            [*command, "rev-parse", "--is-bare-repository"], text=True, env=env
        ).strip()
        actual = subprocess.check_output(
            [*command, "config", "--local", "--get", "remote.origin.url"], text=True, env=env
        ).strip()
        partial = subprocess.run(
            [
                *command,
                "config",
                "--local",
                "--get-regexp",
                r"^(extensions\.partialclone|remote\..*\.promisor)$",
            ],
            capture_output=True,
            env=env,
        )
        alternates = repository / "objects/info/alternates"
        if (
            bare != "true"
            or actual != origin
            or partial.returncode != 1
            or any((repository / "objects/pack").glob("*.promisor"))
            or (alternates.exists() and alternates.read_text().strip())
        ):
            raise ValueError(
                f"mirror {name} must be bare, complete, self-contained and use its official origin"
            )
        subprocess.run(
            [*command, "cat-file", "-e", f"{commit}^{{commit}}"],
            check=True,
            capture_output=True,
            env=env,
        )
        subprocess.run(
            [*command, "rev-list", "--objects", "--missing=error", commit],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )
        records.append({"name": name, "origin": origin, "commit": commit})
    return path, records


def gitconfig(
    command: list[str], base: str, env: dict[str, str], staging: Path, records: list[dict]
) -> Path:
    """Preserve the base image's configuration and add build-only transport rules."""
    name = f"alphaapollo-gitconfig-{uuid.uuid4().hex[:12]}"
    try:
        previous = subprocess.check_output(
            [
                *command,
                "run",
                "--rm",
                "--name",
                name,
                "--network",
                "none",
                "-e",
                "NVIDIA_VISIBLE_DEVICES=void",
                "-e",
                "CUDA_VISIBLE_DEVICES=-1",
                "--entrypoint",
                "/bin/sh",
                base,
                "-c",
                "if test -f /etc/gitconfig; then cat /etc/gitconfig; fi",
            ],
            text=True,
            env=env,
            timeout=30,
        )
    finally:
        subprocess.run(
            [*command, "rm", "-f", name], env=env, capture_output=True, timeout=30, check=False
        )
    contents = previous + '\n[protocol "file"]\n\tallow = always\n'
    for record in records:
        contents += (
            f'[url "file:///opt/alphaapollo/git-mirrors/{record["name"]}"]\n'
            f"\tinsteadOf = {record['origin']}\n"
        )
    path = staging / "gitconfig"
    path.write_text(contents)
    path.chmod(0o600)
    return path


def build(args: argparse.Namespace) -> None:
    directory = root(args.root)
    mirror = getattr(args, "mirror", None)
    if mirror and args.engine != "podman":
        raise ValueError("--mirror is currently supported only by Podman builds")
    cache = getattr(args, "assets", None)
    if cache is not None and (args.env != "robocasa" or args.engine != "podman"):
        raise ValueError("--assets is supported only by RoboCasa Podman builds")
    asset_record = assets(cache) if cache is not None else None
    mirror_path, mirror_records = mirrors(mirror, directory, args.env) if mirror else (None, [])
    checkout = project() / "third_party/vla-evaluation-harness"
    check(checkout)
    recipe, changes = render(checkout, args.env)
    env = environment(directory)
    receipt = directory / f"{args.env}.json"
    receipt.unlink(missing_ok=True)
    staging = directory / "builds" / f"{args.env}-{uuid.uuid4().hex}"
    staging.mkdir(parents=True)
    context = staging / "context"
    subprocess.run(
        ["git", "clone", "--no-hardlinks", "--quiet", str(checkout), str(context)],
        check=True,
        env=env,
    )
    subprocess.run(
        ["git", "-C", str(context), "checkout", "--detach", REVISION], check=True, env=env
    )
    # The upstream whitelist excludes Git. Copy the actual checkout once; the
    # final image restores this one local context edit before source validation.
    (context / ".dockerignore").write_text("")
    dockerfile = staging / "Dockerfile"
    dockerfile.write_text(recipe)
    command = engine(args.engine, directory)
    base = args.base_image or "ghcr.io/allenai/vla-evaluation-harness/base:latest"
    try:
        base_id = inspect(command, base, env)
    except subprocess.CalledProcessError:
        subprocess.run([*command, "pull", base], check=True, env=env)
        base_id = inspect(command, base, env)
    tag = f"localhost/alphaapollo-{args.env}:{digest(recipe)[:16]}"
    invocation = [*command, "build", "-t", tag, "-f", str(dockerfile)]
    if args.engine == "podman":
        # OCI output drops Dockerfile SHELL; these recipes activate conda there.
        invocation.extend(["--format", "docker", "--layers"])
    if mirror_path is not None:
        config = gitconfig(command, base_id, env, staging, mirror_records)
        invocation.extend(
            [
                "--volume",
                f"{mirror_path}:/opt/alphaapollo/git-mirrors:ro",
                "--volume",
                f"{config}:/etc/gitconfig:ro",
            ]
        )
    if asset_record is not None:
        invocation.extend(
            [
                "--volume",
                f"{asset_record['path']}:/opt/alphaapollo/asset-cache:ro",
                "--build-arg",
                f"ROBOCASA_ASSETS_SHA256={asset_record['sha256']}",
            ]
        )
    for key, value in CATALOG[args.env]["pins"].items():
        invocation.extend(["--build-arg", f"{key}={value}"])
    invocation.extend(["--build-arg", f"BASE_IMAGE={base_id}"])
    invocation.append(str(context))
    subprocess.run(invocation, check=True, env=env)
    identity = inspect(command, tag, env)
    write(
        receipt,
        {
            "version": 1,
            "status": "BUILT",
            "environment": args.env,
            "engine": args.engine,
            "image_id": identity,
            "tag": tag,
            "harness_revision": REVISION,
            "recipe_sha256": digest(recipe),
            "recipe": str(dockerfile),
            "changes": changes,
            "source_pins": CATALOG[args.env]["pins"],
            "command": invocation,
            "base_image": base,
            "base_image_id": base_id,
            "mirrors": mirror_records,
            "assets": asset_record,
            "runtime_verified": False,
        },
    )
    print(json.dumps({"receipt": str(receipt), "image_id": identity, "runtime_verified": False}))


def plan(args: argparse.Namespace) -> tuple[list[str], dict[str, str], str]:
    directory = root(args.root)
    spec = CATALOG[args.env]
    if args.gpu is not None and not re.fullmatch(r"[0-9]+", str(args.gpu)):
        raise ValueError("--gpu must name one nonnegative device index, never all or a list")
    if getattr(args, "network", None) not in {None, "host"}:
        raise ValueError("--network must be host when explicitly selected")
    if not args.remainder:
        raise ValueError("exec requires a command after --")
    check(project() / "third_party/vla-evaluation-harness")
    receipt = json.loads((directory / f"{args.env}.json").read_text())
    recipe, _ = render(project() / "third_party/vla-evaluation-harness", args.env)
    if (
        receipt.get("status") != "BUILT"
        or receipt.get("environment") != args.env
        or receipt.get("engine") != args.engine
        or receipt.get("harness_revision") != REVISION
        or receipt.get("recipe_sha256") != digest(recipe)
        or receipt.get("source_pins") != spec["pins"]
    ):
        raise ValueError("container receipt does not match this source/recipe/engine; rebuild")
    env = environment(directory)
    base = engine(args.engine, directory)
    identity = receipt.get("image_id", "")
    if (
        not re.fullmatch(r"sha256:[0-9a-f]{64}", identity)
        or inspect(base, identity, env) != identity
    ):
        raise ValueError("recorded immutable image is unavailable")
    package = project() / "alphaapollo"
    if not (package / "__init__.py").is_file():
        raise ValueError("AlphaApollo package source is incomplete")
    requirements = project() / "requirements"
    if not requirements.is_dir():
        raise ValueError("AlphaApollo verifier scripts are unavailable")
    name = f"alphaapollo-{args.env}-{uuid.uuid4().hex[:12]}"
    command = [
        *base,
        "run",
        "--rm",
        "--name",
        name,
        "--mount",
        f"type=bind,src={package},dst=/opt/alphaapollo/alphaapollo,ro",
        "--mount",
        f"type=bind,src={requirements},dst=/opt/alphaapollo/requirements,ro",
        "-e",
        f"TMPDIR={directory}/tmp",
        "-e",
        f"TMP={directory}/tmp",
        "-e",
        f"TEMP={directory}/tmp",
        "-e",
        f"XDG_CACHE_HOME={directory}/cache",
        "-e",
        f"XDG_CONFIG_HOME={directory}/cache/config",
        "-e",
        f"PYTHONPYCACHEPREFIX={directory}/cache/pycache",
        "-e",
        f"MPLCONFIGDIR={directory}/cache/matplotlib",
        "-e",
        f"NUMBA_CACHE_DIR={directory}/cache/numba",
        "-e",
        f"CUDA_CACHE_PATH={directory}/cache/cuda",
        "-e",
        f"HF_HOME={directory}/cache/huggingface",
        "-e",
        f"TORCH_HOME={directory}/cache/torch",
    ]
    if getattr(args, "network", None) is not None:
        command.extend(["--network", args.network])
    for folder in ("tmp", "cache", "data", "outputs", "verify"):
        path = directory / folder
        path.mkdir(parents=True, exist_ok=True)
        command.extend(["--mount", f"type=bind,src={path},dst={path}"])
    if args.gpu is None:
        command.extend(["-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "CUDA_VISIBLE_DEVICES=-1"])
    elif args.engine == "docker":
        command.extend(["--gpus", f"device={args.gpu}"])
        if args.runtime:
            command.extend(["--runtime", args.runtime])
    elif args.runtime:
        command.extend(
            [
                "--runtime",
                args.runtime,
                "-e",
                f"NVIDIA_VISIBLE_DEVICES={args.gpu}",
                "-e",
                "NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility",
            ]
        )
    else:
        command.extend(["--device", f"nvidia.com/gpu={args.gpu}"])
    if args.gpu is not None:
        command.extend(["-e", "CUDA_VISIBLE_DEVICES=0"])
    command.extend(
        [
            "--entrypoint",
            "/opt/conda/bin/conda",
            identity,
            "run",
            "--no-capture-output",
            "-n",
            spec["conda"],
            *args.remainder,
        ]
    )
    return command, env, name


def run(args: argparse.Namespace) -> int:
    command, env, name = plan(args)
    base = engine(args.engine, root(args.root))
    child = subprocess.Popen(command, env=env)

    def cancel(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return child.wait()
    except KeyboardInterrupt:
        return 130
    finally:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        try:
            try:
                subprocess.run(
                    [*base, "rm", "-f", name], env=env, capture_output=True, timeout=30, check=False
                )
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "exec"))
    parser.add_argument("--env", choices=tuple(CATALOG), required=True)
    parser.add_argument("--engine", choices=("podman", "docker"), default="podman")
    parser.add_argument("--root", required=True)
    parser.add_argument("--gpu")
    parser.add_argument("--network", choices=("host",), help="Reach host-loopback model services")
    parser.add_argument("--runtime", help="Explicit OCI runtime for legacy Podman GPU integration")
    parser.add_argument("--base-image", help="Explicit harness base image for builds")
    parser.add_argument(
        "--mirror", help="Podman build-only bare Git mirrors under ROOT/builds/mirrors"
    )
    parser.add_argument(
        "--assets", help="RoboCasa Podman build-only absolute asset cache directory"
    )
    values = list(sys.argv[1:] if argv is None else argv)
    separator = values.index("--") if "--" in values else len(values)
    args = parser.parse_args(values[:separator])
    args.remainder = values[separator + 1 :]
    allowed = {
        "build": {"base_image", "mirror", "assets"},
        "exec": {"gpu", "runtime", "network"},
    }[args.command]
    for field in {"gpu", "runtime", "network", "base_image", "mirror", "assets"} - allowed:
        if getattr(args, field) is not None:
            parser.error(f"{args.command} does not accept --{field.replace('_', '-')}")
    if args.runtime is not None and args.gpu is None:
        parser.error("--runtime requires an explicit --gpu")
    if args.command != "exec" and args.remainder:
        parser.error("only exec accepts a command after --")
    try:
        if args.command == "build":
            build(args)
            return 0
        return run(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"containers: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

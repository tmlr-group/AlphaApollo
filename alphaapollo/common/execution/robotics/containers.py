# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Build harness-derived robotics images and execute explicit commands.

The pinned upstream Dockerfile owns simulator dependencies. This module records
the small compatibility edits, keeps real Git identities, and owns containers.
It does not start a policy server or change controller/tool semantics.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import uuid
import zipfile
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path

VERSIONS = json.loads(Path(__file__).with_name("versions.json").read_text(encoding="utf-8"))
REVISION = VERSIONS["vla-evaluation-harness"]
SOURCES = "/opt/alphaapollo/sources"
CATALOG = {
    "vlabench": {
        "recipe": "vlabench",
        "conda": "vlabench",
        "pins": {
            "VLABENCH_REF": VERSIONS["vlabench"],
            "RRT_ALGORITHMS_REF": VERSIONS["rrt-algorithms"],
        },
        "sources": {"vlabench": "/app/VLABench", "rrt-algorithms": "/app/rrt-algorithms"},
        "mirrors": {
            "VLABENCH_REF": ("vlabench", "https://github.com/OpenMOSS/VLABench.git"),
            "RRT_ALGORITHMS_REF": (
                "rrt-algorithms",
                "https://github.com/motion-planning/rrt-algorithms.git",
            ),
        },
    },
    "libero": {
        "recipe": "libero",
        "conda": "libero",
        "pins": {"LIBERO_REF": VERSIONS["libero"]},
        "sources": {"libero": "/app/libero"},
        "mirrors": {
            "LIBERO_REF": ("libero", "https://github.com/Lifelong-Robot-Learning/LIBERO.git")
        },
    },
    "liberopro": {
        "recipe": "libero_pro",
        "conda": "libero",
        "pins": {"LIBERO_PRO_REF": VERSIONS["liberopro"]},
        "sources": {"liberopro": "/app/libero-pro"},
        "mirrors": {"LIBERO_PRO_REF": ("liberopro", "https://github.com/Zxy-MLlab/LIBERO-PRO.git")},
    },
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

LIBEROPRO_ASSETS = "/opt/alphaapollo/liberopro-assets"


# One stdlib program measures the host cache and verifies the bytes copied in
# the image. Keeping it self-contained also supports the uninstalled CLI.
ASSET_SCRIPT = r"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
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


LIBEROPRO_ASSET_SCRIPT = r"""
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

source = Path(sys.argv[1])
if not source.is_absolute() or source.resolve() != source or not source.is_dir():
    raise ValueError("--assets must be an existing absolute directory without symlinks")
manifest_path = source / "manifest.json"
if (
    manifest_path.is_symlink()
    or not manifest_path.is_file()
    or manifest_path.resolve() != manifest_path
):
    raise ValueError("LIBERO-Pro manifest must be a regular file inside --assets")
manifest_bytes = manifest_path.read_bytes()
manifest = json.loads(manifest_bytes)
if not isinstance(manifest, dict) or manifest.get("hf_revision") != "__LIBEROPRO_ASSET_REVISION__":
    raise ValueError("LIBERO-Pro manifest does not use the pinned HF revision")
files = manifest.get("files")
if not isinstance(files, dict) or not files:
    raise ValueError("LIBERO-Pro manifest requires a nonempty files mapping")
tree_relative = Path(".cache/huggingface/trees/__LIBEROPRO_ASSET_REVISION__.json")
tree_path = source / tree_relative
if tree_path.is_symlink() or not tree_path.is_file() or tree_path.resolve() != tree_path:
    raise ValueError("LIBERO-Pro assets require the verified pinned HF tree cache")
tree_bytes = tree_path.read_bytes()
cached = json.loads(tree_bytes)
cached_files = cached.get("files") if isinstance(cached, dict) else None
if not isinstance(cached_files, dict) or not cached_files:
    raise ValueError("LIBERO-Pro HF tree cache has no files mapping")
oids = {}
for relative, entry in cached_files.items():
    candidate = Path(relative) if isinstance(relative, str) else None
    oid = entry.get("blob_id") if isinstance(entry, dict) else None
    if (
        candidate is None or candidate.is_absolute() or not candidate.parts
        or ".." in candidate.parts or "\\" in relative
        or not isinstance(oid, str) or not oid
    ):
        raise ValueError("LIBERO-Pro HF tree cache contains an invalid path or blob identity")
    oids[relative] = oid
tree_digest = hashlib.sha256(
    "".join(f"{key}\t{oids[key]}\n" for key in sorted(oids)).encode("utf-8")
).hexdigest()
if tree_digest != "__LIBEROPRO_TREE_SHA256__":
    raise ValueError("LIBERO-Pro HF tree cache disagrees with the pinned published tree")
destination = Path(sys.argv[2]) if len(sys.argv) > 2 else None
tree = hashlib.sha256()
tree.update(b"manifest.json\0" + hashlib.sha256(manifest_bytes).digest())
tree.update(os.fsencode(tree_relative.as_posix()) + b"\0" + hashlib.sha256(tree_bytes).digest())
size = 0
roots = set()
selected_suites = set()
for relative, expected in sorted(files.items()):
    if (
        not isinstance(relative, str)
        or not relative
        or relative != relative.strip()
        or not isinstance(expected, str)
        or len(expected) != 64
        or any(character not in "0123456789abcdef" for character in expected)
    ):
        raise ValueError("LIBERO-Pro manifest entries must be path/digest strings")
    candidate = Path(relative)
    if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
        raise ValueError(f"unsafe LIBERO-Pro asset path: {relative}")
    roots.add(candidate.parts[0])
    if len(candidate.parts) >= 3 and candidate.parts[0] in {"bddl_files", "init_files"}:
        selected_suites.add(candidate.parts[1])
    path = source / candidate
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise ValueError(f"missing or linked LIBERO-Pro asset: {relative}")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"LIBERO-Pro asset digest mismatch: {relative}")
    oid = hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    if oids.get(relative) != oid:
        raise ValueError(f"LIBERO-Pro asset differs from the pinned HF tree: {relative}")
    tree.update(os.fsencode(candidate.as_posix()) + b"\0" + bytes.fromhex(digest))
    size += path.stat().st_size
    if destination is not None:
        target = destination / candidate
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
manifest_id = hashlib.sha256(
    "".join(f"{key}\t{files[key]}\n" for key in sorted(files)).encode()
).hexdigest()
if manifest.get("manifest_id") not in (None, manifest_id):
    raise ValueError("LIBERO-Pro manifest_id disagrees with its canonical files mapping")
if not {"bddl_files", "init_files"} <= roots:
    raise ValueError("LIBERO-Pro assets require bddl_files/ and init_files/")
for suite in selected_suites:
    for folder, extension in (("bddl_files", ".bddl"), ("init_files", ".pruned_init")):
        prefix = f"{folder}/{suite}/"
        published = {path for path in oids if path.startswith(prefix) and path.endswith(extension)}
        included = {path for path in files if path.startswith(prefix) and path.endswith(extension)}
        if not published or included != published:
            raise ValueError(f"LIBERO-Pro cell {suite} is incomplete in {folder}/")
result = {"path": str(source), "sha256": tree.hexdigest(), "files": len(files), "bytes": size}
if destination is not None:
    if result["sha256"] != sys.argv[3]:
        raise ValueError("LIBERO-Pro assets changed after build planning")
    (destination / "manifest.json").write_bytes(manifest_bytes)
    target_cache = destination / tree_relative
    target_cache.parent.mkdir(parents=True, exist_ok=True)
    target_cache.write_bytes(tree_bytes)
print(json.dumps(result))
""".replace("__LIBEROPRO_ASSET_REVISION__", VERSIONS["liberopro-assets"]).replace(
    "__LIBEROPRO_TREE_SHA256__", VERSIONS["liberopro-asset-tree-sha256"]
)


def assets(value: str, benchmark: str = "robocasa") -> dict:
    """Validate and hash every cache file before invoking the image builder."""
    if benchmark not in {"robocasa", "liberopro"}:
        raise ValueError(f"unsupported robotics asset cache: {benchmark!r}")
    path = Path(value)
    if any(char in value for char in (":", "\n", "\r")):
        raise ValueError("--assets path cannot contain Podman volume separators or newlines")
    script = LIBEROPRO_ASSET_SCRIPT if benchmark == "liberopro" else ASSET_SCRIPT
    record = json.loads(
        subprocess.check_output([sys.executable, "-I", "-S", "-c", script, str(path)], text=True)
    )
    record["benchmark"] = benchmark
    return record


def project() -> Path:
    return Path(__file__).resolve().parents[4]


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


PROVIDER_MANIFEST_ENV = "ALPHAAPOLLO_ROBOTICS_PROVIDER_MANIFEST"
PROVIDER_LABEL = "org.alphaapollo.providers.sha256"
PROVIDER_DIRECTORY = ".alpha-provider-wheels"
PROVIDER_DISTRIBUTIONS = {"core": "alphacore", "cli": "alphacore-cli", "diana": "alphadiana"}


def _validate_provider_records(records: object) -> list[dict[str, str]]:
    if not isinstance(records, list) or len(records) != len(PROVIDER_DISTRIBUTIONS):
        raise ValueError(
            "container receipt has no approved provider wheels; rebuild with "
            + PROVIDER_MANIFEST_ENV
        )
    for record, (component, distribution) in zip(
        records, PROVIDER_DISTRIBUTIONS.items(), strict=True
    ):
        if (
            not isinstance(record, dict)
            or record.get("component") != component
            or record.get("distribution") != distribution
            or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")))
            or not re.fullmatch(r"[0-9a-f]{40}", str(record.get("revision", "")))
            or not re.fullmatch(r"[A-Za-z0-9_.!+-]+", str(record.get("version", "")))
            or record.get("filename")
            != (
                distribution.replace("-", "_")
                + "-"
                + str(record.get("version"))
                + "-py3-none-any.whl"
            )
        ):
            raise ValueError("container provider receipt is invalid; rebuild from approved wheels")
    return records


def _provider_wheels() -> tuple[list[dict[str, str]], list[Path]]:
    """Read caller-approved artifacts; never resolve an Alpha distribution by name."""
    value = os.environ.get(PROVIDER_MANIFEST_ENV)
    if not value:
        raise ValueError(f"set {PROVIDER_MANIFEST_ENV} to an approved wheel manifest before build")
    manifest_path = Path(value).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    components = manifest.get("components") if isinstance(manifest, dict) else None
    if not isinstance(components, dict):
        raise ValueError("provider manifest requires a components mapping")
    records, paths = [], []
    for component, distribution in PROVIDER_DISTRIBUTIONS.items():
        entry = components.get(component)
        if not isinstance(entry, dict) or not isinstance(entry.get("wheel"), str):
            raise ValueError(f"provider manifest requires the approved {component} wheel")
        path = Path(entry["wheel"]).expanduser()
        if not path.is_absolute():
            path = manifest_path.parent / path
        path = path.resolve()
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != entry.get("sha256"):
            raise ValueError(f"approved {component} wheel SHA256 mismatch: {path}")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                metadata_paths = [
                    name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
                ]
                if len(metadata_paths) != 1:
                    raise ValueError(f"{component} wheel must contain one METADATA file")
                metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
        except zipfile.BadZipFile as exc:
            raise ValueError(f"invalid {component} wheel: {path}") from exc
        name = re.sub(r"[-_.]+", "-", metadata.get("Name", "")).lower()
        if name != distribution:
            raise ValueError(f"{component} wheel declares {name!r}, expected {distribution!r}")
        records.append(
            {
                "component": component,
                "distribution": distribution,
                "version": metadata.get("Version", ""),
                "revision": entry.get("revision"),
                "sha256": entry["sha256"],
                "filename": path.name,
            }
        )
        paths.append(path)
    return _validate_provider_records(records), paths


def _provider_identity(records: list[dict[str, str]]) -> str:
    return digest(json.dumps(records, sort_keys=True, separators=(",", ":")))


def _provider_recipe(records: list[dict[str, str]], environment: str) -> str:
    _validate_provider_records(records)
    wheels = [f"/opt/alphaapollo/provider-wheels/{record['filename']}" for record in records]
    # Resolve ordinary dependencies together with the exact local Alpha artifacts.
    # Retain the simulator's existing NumPy ABI rather than upgrading it for datasets.
    numpy = {"libero": "1.26.4", "liberopro": "1.26.4", "vlabench": "1.25.0", "robocasa": "2.2.5"}[
        environment
    ]
    requirements = [
        wheels[0] + "[robotics,robotics-media]",
        wheels[1],
        wheels[2] + "[robotics]",
        "numpy==" + numpy,
    ]
    reinstall = " ".join("--reinstall-package " + name for name in PROVIDER_DISTRIBUTIONS.values())
    checks = " && ".join(
        "printf '%s\\n' " + shlex.quote(record["sha256"] + "  " + wheel) + " | sha256sum --check -"
        for record, wheel in zip(records, wheels, strict=True)
    )
    return (
        "# Approved provider records: " + json.dumps(records, sort_keys=True) + "\n"
        f"COPY {PROVIDER_DIRECTORY}/ /opt/alphaapollo/provider-wheels/\n"
        f"RUN {checks} && uv pip install --no-cache-dir {reinstall} "
        + " ".join(shlex.quote(value) for value in requirements)
        + "\n"
        + f'LABEL {PROVIDER_LABEL}="{_provider_identity(records)}"\n'
    )


def _image_provider_identity(command: list[str], image: str, env: dict[str, str]) -> str:
    return subprocess.check_output(
        [
            *command,
            "image",
            "inspect",
            "--format",
            '{{ index .Config.Labels "' + PROVIDER_LABEL + '" }}',
            image,
        ],
        text=True,
        env=env,
    ).strip()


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


def render(
    checkout: Path, environment: str, providers: list[dict[str, str]] | None = None
) -> tuple[str, list[str]]:
    """Derive a recipe from upstream; exact edits fail closed when it changes."""
    if providers is None:
        providers, _ = _provider_wheels()
    provider_recipe = _provider_recipe(providers, environment)
    spec = CATALOG[environment]
    source = (checkout / f"docker/Dockerfile.{spec['recipe']}").read_text()
    recipe, changes = source, []
    if environment in {"libero", "liberopro"}:
        recipe = replace(recipe, "python=3.8", "python=3.11")
        recipe = replace(
            recipe,
            "numpy==1.22.4 mujoco==3.2.3",
            "numpy==1.26.4 mujoco==2.3.7",
        )
        changes.append("Use the Python 3.11, NumPy 1.26 and MuJoCo 2.3 LIBERO runtime")
    for location in {
        "libero": ("/app/libero/.git",),
        "liberopro": ("/app/libero-pro/.git",),
        "robocasa": ("/app/robosuite/.git", "/app/robocasa365/.git"),
        "vlabench": ("/app/rrt-algorithms/.git", "/app/VLABench/.git"),
    }[environment]:
        recipe = replace(recipe, f"rm -rf {location}", "true")
    changes.append("Retain the simulator repositories' original .git directories")
    if environment == "vlabench":
        # Upstream explicitly swallows a failed download. An image built without
        # the assets cannot exercise this benchmark, so preserve the failure.
        recipe = replace(
            recipe,
            "python scripts/download_assets.py || \\\n"
            '    echo "WARNING: Asset download failed — may need manual download"',
            "python scripts/download_assets.py",
        )
        changes.append("Fail the VLABench image build when asset download fails")
    if environment == "robocasa":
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
        changes.append("Allow a read-only, content-verified RoboCasa asset cache")
    elif environment == "liberopro":
        recipe = replace(
            recipe,
            "/app/libero-pro/libero/libero/bddl_files",
            f"{LIBEROPRO_ASSETS}/bddl_files",
        )
        recipe = replace(
            recipe,
            "/app/libero-pro/libero/libero/init_files",
            f"{LIBEROPRO_ASSETS}/init_files",
        )
        script = shlex.quote(f"exec({LIBEROPRO_ASSET_SCRIPT!r})")
        recipe += (
            "\nARG LIBEROPRO_ASSETS_SHA256\n"
            f"RUN python -c {script} /opt/alphaapollo/asset-cache "
            f'{LIBEROPRO_ASSETS} "$LIBEROPRO_ASSETS_SHA256"\n'
            f"ENV ALPHAAPOLLO_LIBEROPRO_ASSETS={LIBEROPRO_ASSETS}\n"
        )
        changes.append("Install only LIBERO-Pro assets verified against the pinned HF tree")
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
    expected_commands = 0 if environment == "vlabench" else 1
    if len(commands) != expected_commands:
        raise ValueError(f"upstream recipe must have {expected_commands} CMD instructions")
    if commands:
        recipe = replace(recipe, commands[0], "")
    sources = {**spec["sources"], "vla-evaluation-harness": "/workspace"}
    links = " && ".join(f"ln -s {path} {SOURCES}/{name}" for name, path in sources.items())
    if environment == "robocasa":
        openpi_client = (
            "RUN uv pip install --no-cache-dir "
            "'openpi-client @ git+https://github.com/robocasa-benchmark/openpi.git@"
            f"{VERSIONS['robocasa-openpi']}"
            "#subdirectory=packages/openpi-client' 'numpy==2.2.5'\n"
        )
    elif environment == "vlabench":
        # The client package needs neither simulator submodule. The pinned fork
        # references a LIBERO commit that its submodule remote no longer serves.
        # Scope Git's skip policy to this install and retain VCS provenance.
        openpi_client = (
            "RUN GIT_CONFIG_COUNT=2 "
            "GIT_CONFIG_KEY_0=submodule.third_party/aloha.update GIT_CONFIG_VALUE_0=none "
            "GIT_CONFIG_KEY_1=submodule.third_party/libero.update GIT_CONFIG_VALUE_1=none "
            "uv pip install --no-cache-dir "
            "'openpi-client @ git+https://github.com/Shiduo-zh/openpi.git@"
            f"{VERSIONS['vlabench-openpi']}#subdirectory=packages/openpi-client' 'numpy==1.25.0'\n"
        )
        changes.append("Skip unused OpenPI simulator submodules while installing the pinned client")
    else:
        openpi_client = (
            "RUN uv pip install --no-cache-dir "
            "'openpi-client @ git+https://github.com/Physical-Intelligence/openpi.git@"
            f"{VERSIONS['openpi']}#subdirectory=packages/openpi-client'\n"
        )
    recipe += (
        "\n# Thin AlphaApollo compatibility layer; upstream owns simulator dependencies.\n"
        "COPY . /workspace/\n"
        f"RUN rm -rf /workspace/{PROVIDER_DIRECTORY} && "
        "git -C /workspace restore .dockerignore && "
        'test -z "$(git -C /workspace status --porcelain --untracked-files=normal)"\n'
        'RUN uv pip install --no-cache-dir "pydantic>=2.7,<3" '
        '"hydra-core>=1.3,<2" "omegaconf>=2.3,<3" "pyyaml>=6,<7" "pillow>=10,<12" '
        '"openai>=1.23.6,<3"\n'
        'RUN uv pip install --no-cache-dir "pyarrow>=15,<26"\n'
        + openpi_client
        + provider_recipe
        + f"RUN mkdir -p {SOURCES} && {links}\n"
        f"ENV ALPHAAPOLLO_ROBOTICS_SOURCES={SOURCES} PYTHONPATH=/opt/alphaapollo "
        "PYTHONDONTWRITEBYTECODE=1\n"
        f"ENV LD_LIBRARY_PATH=/opt/conda/envs/{spec['conda']}/lib:${{LD_LIBRARY_PATH}}\n"
        f'ENTRYPOINT ["/opt/conda/envs/{spec["conda"]}/bin/python"]\n'
    )
    changes.append("Add approved Core/CLI/Diana wheels, runtime dependencies and source aliases")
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


def write(path: Path, value: dict | list) -> None:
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


def build(args: ContainerInvocation) -> None:
    directory = root(args.root)
    mirror = getattr(args, "mirror", None)
    if mirror and args.engine != "podman":
        raise ValueError("--mirror is currently supported only by Podman builds")
    cache = getattr(args, "assets", None)
    if cache is not None and (args.env not in {"robocasa", "liberopro"} or args.engine != "podman"):
        raise ValueError("--assets is supported only by RoboCasa/LIBERO-Pro Podman builds")
    if args.env == "liberopro" and cache is None:
        raise ValueError("LIBERO-Pro builds require --assets with a prepared pinned snapshot")
    providers, provider_paths = _provider_wheels()
    asset_record = assets(cache, args.env) if cache is not None else None
    mirror_path, mirror_records = mirrors(mirror, directory, args.env) if mirror else (None, [])
    checkout = project() / "third_party/vla-evaluation-harness"
    check(checkout)
    recipe, changes = render(checkout, args.env, providers)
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
    provider_directory = context / PROVIDER_DIRECTORY
    provider_directory.mkdir()
    for record, path in zip(providers, provider_paths, strict=True):
        target = provider_directory / record["filename"]
        shutil.copyfile(path, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"approved provider wheel changed during staging: {path}")
    write(provider_directory / "providers.json", providers)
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
        asset_argument = (
            "LIBEROPRO_ASSETS_SHA256" if args.env == "liberopro" else "ROBOCASA_ASSETS_SHA256"
        )
        invocation.extend(
            [
                "--volume",
                f"{asset_record['path']}:/opt/alphaapollo/asset-cache:ro",
                "--build-arg",
                f"{asset_argument}={asset_record['sha256']}",
            ]
        )
    for key, value in CATALOG[args.env]["pins"].items():
        invocation.extend(["--build-arg", f"{key}={value}"])
    invocation.extend(["--build-arg", f"BASE_IMAGE={base_id}"])
    invocation.append(str(context))
    subprocess.run(invocation, check=True, env=env)
    identity = inspect(command, tag, env)
    if _image_provider_identity(command, identity, env) != _provider_identity(providers):
        raise ValueError("built image does not declare the approved provider identity")
    write(
        receipt,
        {
            "version": 2,
            "providers": providers,
            "providers_sha256": _provider_identity(providers),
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


def plan(args: ContainerInvocation) -> tuple[list[str], dict[str, str], str]:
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
    providers = _validate_provider_records(receipt.get("providers"))
    recipe, _ = render(project() / "third_party/vla-evaluation-harness", args.env, providers)
    if (
        receipt.get("version") != 2
        or receipt.get("providers_sha256") != _provider_identity(providers)
        or receipt.get("status") != "BUILT"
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
    if _image_provider_identity(base, identity, env) != receipt["providers_sha256"]:
        raise ValueError("image provider identity does not match its receipt; rebuild")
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


def run(args: ContainerInvocation) -> int:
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


SERVING_API_VERSION = 1


@dataclass(frozen=True)
class ContainerInvocation:
    """Explicit input to the existing environment image and container operations."""

    command: str
    env: str
    root: str
    engine: str = "podman"
    gpu: str | None = None
    network: str | None = None
    runtime: str | None = None
    base_image: str | None = None
    mirror: str | None = None
    assets: str | None = None
    remainder: tuple[str, ...] = ()


def environment_names() -> tuple[str, ...]:
    """Return the application-owned environment catalog names."""
    return tuple(CATALOG)


def validate_invocation(request: ContainerInvocation) -> None:
    """Reject unsupported combinations before acquiring container resources."""
    if request.command not in {"build", "exec"}:
        raise ValueError("command must be build or exec")
    if request.env not in CATALOG:
        raise ValueError(f"unknown robotics environment: {request.env}")
    if request.engine not in {"podman", "docker"}:
        raise ValueError("engine must be podman or docker")
    if request.network not in {None, "host"}:
        raise ValueError("network must be host or None")
    allowed = {
        "build": {"base_image", "mirror", "assets"},
        "exec": {"gpu", "runtime", "network"},
    }[request.command]
    for field in {"gpu", "runtime", "network", "base_image", "mirror", "assets"} - allowed:
        if getattr(request, field) is not None:
            raise ValueError(f"{request.command} does not accept --{field.replace('_', '-')}")
    if request.runtime is not None and request.gpu is None:
        raise ValueError("--runtime requires an explicit --gpu")
    if request.command != "exec" and request.remainder:
        raise ValueError("only exec accepts a command after --")


def execute_invocation(request: ContainerInvocation) -> int:
    """Execute the validated existing operation; preserve failures for presentation."""
    validate_invocation(request)
    if request.command == "build":
        build(request)
        return 0
    return run(request)


def main(argv=None):
    """Forward the historical command to its independent Core presentation owner."""
    import runpy

    bootstrap_path = Path(__file__).resolve().parents[3] / "_installed_bootstrap.py"
    runpy.run_path(str(bootstrap_path))["installed_package"]("alphacore_cli")
    from alphacore_cli.robotics_containers import main as command

    return command(argv, operation=sys.modules[__name__])


if __name__ == "__main__":
    raise SystemExit(main())

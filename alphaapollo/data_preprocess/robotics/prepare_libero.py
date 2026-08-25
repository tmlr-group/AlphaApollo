"""Prepare official LIBERO task metadata with AlphaApollo's dataset contracts.

The canonical checkout path generates one row per Task and Initial State from
LIBERO's official ``get_benchmark_dict()`` API. Demonstration paths are optional
provenance. Preparation does not read Demonstration trajectories or start a
Simulator. ``core.py`` and ``io.py`` own identity validation, public/private
separation, manifests, integrity checks, and atomic writes.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import quote

from alphaapollo.data_preprocess.core import (
    BuildRequest,
    ExistingPolicy,
    NormalizeContext,
    OutputFormat,
    PreparedDataset,
    PreparedExample,
    canonical_json,
    prepare_dataset,
    raw_digest,
    task_uid,
)
from alphaapollo.data_preprocess.io import default_root

__all__ = ["LIBERO_SUITES", "prepare_from_checkout"]


BUILDER_NAME = "libero"
BUILDER_VERSION = "7"
_LIBERO_SOURCE_URI = "https://github.com/Lifelong-Robot-Learning/LIBERO"
_LIBERO_IMPORT_LOCK = threading.Lock()
LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_90",
    "libero_10",
)

_DEFAULT_SPLIT = {
    "libero_spatial": "test",
    "libero_object": "test",
    "libero_goal": "test",
    "libero_90": "train",
    "libero_10": "test",
}


def _nonempty_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"LIBERO {field} must be a non-empty string")
    return value.strip()


def _nonnegative_integer(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"LIBERO {field} must be a non-negative integer")
    if isinstance(value, int):
        converted = value
    elif isinstance(value, str) and value.strip().isdigit():
        converted = int(value.strip())
    else:
        raise ValueError(f"LIBERO {field} must be a non-negative integer")
    if converted < 0:
        raise ValueError(f"LIBERO {field} must be a non-negative integer")
    return converted


def _suite_name(value: Any) -> str:
    suite = _nonempty_string(value, field="suite")
    if suite not in LIBERO_SUITES:
        raise ValueError(
            f"unsupported LIBERO suite {suite!r}; expected one of {list(LIBERO_SUITES)}"
        )
    return suite


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _libero_import_root(checkout_path: Path) -> Path:
    """Find the import root containing ``libero/libero/benchmark``."""

    for candidate in (checkout_path, *checkout_path.parents):
        if (candidate / "libero" / "libero" / "benchmark").is_dir():
            return candidate
    raise ValueError(
        f"checkout_path {str(checkout_path)!r} does not contain the official "
        "LIBERO package (expected libero/libero/benchmark)"
    )


@contextmanager
def _checkout_config(import_root: Path) -> Iterator[None]:
    """Give one LIBERO checkout a deterministic, non-interactive config."""

    package_root = import_root / "libero" / "libero"
    previous = os.environ.get("LIBERO_CONFIG_PATH")
    with tempfile.TemporaryDirectory(prefix=".alphaapollo-libero-config-") as config_root:
        # Demonstration HDF5s are a separate optional download. LIBERO warns on
        # every get_libero_path() call when their configured directory is
        # absent, even when only BDDL and Initial States are requested. Point
        # that optional key at an existing empty directory so a full metadata
        # preparation does not emit one misleading warning per Task.
        datasets_root = Path(config_root) / "datasets"
        datasets_root.mkdir()
        config = {
            "benchmark_root": str(package_root),
            "bddl_files": str(package_root / "bddl_files"),
            "init_states": str(package_root / "init_files"),
            "datasets": str(datasets_root),
            "assets": str(package_root / "assets"),
        }
        config_path = Path(config_root) / "config.yaml"
        config_path.write_text(canonical_json(config) + "\n", encoding="utf-8")
        os.environ["LIBERO_CONFIG_PATH"] = config_root
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("LIBERO_CONFIG_PATH", None)
            else:
                os.environ["LIBERO_CONFIG_PATH"] = previous


@contextmanager
def _initial_state_load_compat(benchmark_module: Any) -> Iterator[None]:
    """Allow the pinned official NumPy state files under PyTorch 2.6+.

    LIBERO's benchmark API calls ``torch.load(path)`` without an explicit
    ``weights_only`` argument. PyTorch 2.6 changed that default to ``True``,
    while LIBERO's committed ``*.pruned_init`` files contain plain NumPy
    arrays. Keep the safer loader enabled and allow only the NumPy globals
    needed to reconstruct those arrays. The allowance is scoped to the
    serialized LIBERO import session and is restored before returning.

    Older PyTorch versions and lightweight benchmark stubs may expose no
    ``safe_globals`` context manager. Their historical loader behavior is
    left untouched.
    """

    torch_module = getattr(benchmark_module, "torch", None)
    serialization = getattr(torch_module, "serialization", None)
    safe_globals = getattr(serialization, "safe_globals", None)
    if not callable(safe_globals):
        yield
        return

    import numpy as np

    try:
        numpy_multiarray = importlib.import_module("numpy._core.multiarray")
    except ImportError:  # NumPy 1.x
        numpy_multiarray = importlib.import_module("numpy.core.multiarray")
    reconstruct = numpy_multiarray._reconstruct
    reconstruct_entry: Any = reconstruct
    if getattr(reconstruct, "__module__", None) != "numpy.core.multiarray":
        # NumPy 2 moved the implementation to numpy._core, but the pinned
        # checkpoint records the historical module name. PyTorch accepts an
        # explicit serialized name for exactly this compatibility case.
        reconstruct_entry = (reconstruct, "numpy.core.multiarray._reconstruct")
    allowed = [
        reconstruct_entry,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.float64)),
    ]
    with safe_globals(allowed):
        yield


@contextmanager
def _benchmark_api(
    checkout_path: Path | str,
) -> Iterator[Any]:
    """Yield the benchmark API isolated to one explicit official checkout.

    LIBERO is an optional dependency and is intentionally imported only for the
    canonical checkout path. Any already-imported ``libero`` modules are
    temporarily removed so an installed package from a different checkout
    cannot satisfy the request by accident. The lock covers the complete import
    session: checkout selection temporarily changes process-global import and
    configuration state, so two sessions must not overlap.
    """

    with _LIBERO_IMPORT_LOCK:
        yield from _benchmark_api_locked(checkout_path)


def _module_uses_checkout(module: Any, import_root: Path) -> bool:
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, (str, os.PathLike)) and _within(Path(module_file), import_root):
        return True
    module_path = getattr(module, "__path__", ())
    try:
        return any(
            isinstance(entry, (str, os.PathLike)) and _within(Path(entry), import_root)
            for entry in module_path
        )
    except TypeError:
        return False


def _require_no_preloaded_checkout_dependencies(import_root: Path) -> None:
    for name, module in sorted(sys.modules.items()):
        if name == "libero" or name.startswith("libero."):
            continue
        if module is not None and _module_uses_checkout(module, import_root):
            raise RuntimeError(
                "cannot isolate the explicit LIBERO checkout because non-LIBERO module "
                f"{name!r} is already loaded from it"
            )


def _benchmark_api_locked(
    checkout_path: Path | str,
) -> Iterator[Any]:
    """Run one benchmark import session while ``_LIBERO_IMPORT_LOCK`` is held."""

    root = Path(checkout_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"checkout_path must be an existing directory, got {root}")
    import_root = _libero_import_root(root)
    _require_no_preloaded_checkout_dependencies(import_root)
    previous_path = list(sys.path)
    previous_dont_write_bytecode = sys.dont_write_bytecode
    previous_pycache_prefix = sys.pycache_prefix
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "libero" or name.startswith("libero.")
    }
    with tempfile.TemporaryDirectory(prefix=".alphaapollo-libero-pycache-") as pycache_root:
        try:
            # A clean cache prefix prevents both reading stale checkout bytecode
            # and writing new __pycache__ files into the selected checkout.
            sys.dont_write_bytecode = True
            sys.pycache_prefix = pycache_root
            for name in saved_modules:
                sys.modules.pop(name, None)
            # The seeded namespace below is the only path authority needed for
            # ``libero.*``. Do not expose the checkout root as a general import
            # location: ignored root-level modules could otherwise shadow real
            # runtime dependencies such as torch.
            sys.path[:] = [
                entry
                for entry in sys.path
                if not isinstance(entry, (str, os.PathLike))
                or not _within(Path(entry or os.curdir), import_root)
            ]
            namespace_path = [str(import_root / "libero")]
            namespace = ModuleType("libero")
            namespace.__path__ = namespace_path
            namespace.__package__ = "libero"
            namespace.__spec__ = importlib.machinery.ModuleSpec(
                "libero",
                loader=None,
                is_package=True,
            )
            namespace.__spec__.submodule_search_locations = namespace_path
            sys.modules["libero"] = namespace
            with _checkout_config(import_root):
                try:
                    module = importlib.import_module("libero.libero.benchmark")
                except ImportError as exc:
                    raise RuntimeError(
                        f"could not import the official LIBERO benchmark API from {root}: {exc}"
                    ) from exc
                module_file = getattr(module, "__file__", None)
                if module_file is None or not _within(Path(module_file), import_root):
                    raise RuntimeError(
                        f"LIBERO benchmark API was not loaded from checkout_path {root}"
                    )
                get_benchmark_dict = getattr(module, "get_benchmark_dict", None)
                if not callable(get_benchmark_dict):
                    raise RuntimeError("the LIBERO checkout exposes no get_benchmark_dict API")
                with _initial_state_load_compat(module):
                    yield get_benchmark_dict
        finally:
            for name in list(sys.modules):
                if name == "libero" or name.startswith("libero."):
                    sys.modules.pop(name, None)
            sys.modules.update(saved_modules)
            sys.path[:] = previous_path
            sys.pycache_prefix = previous_pycache_prefix
            sys.dont_write_bytecode = previous_dont_write_bytecode


def _git_output(repo_root: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *arguments],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", b"")
        detail = os.fsdecode(stderr).strip() if stderr else str(exc)
        raise RuntimeError(f"could not inspect LIBERO checkout with Git: {detail}") from exc
    return result.stdout


def _verify_git_source_tree(repo_root: Path, import_root: Path) -> None:
    package_relative = (import_root / "libero").relative_to(repo_root)
    index_entries = _git_output(
        repo_root,
        "ls-files",
        "-v",
        "-z",
        "--",
        str(package_relative),
    ).split(b"\0")
    for entry in (item for item in index_entries if item):
        marker = chr(entry[0])
        if marker == "S" or marker.islower():
            raise ValueError(
                "LIBERO Git checkout uses assume-unchanged or skip-worktree index flags; "
                "cannot verify its files against HEAD"
            )

    status = _git_output(
        repo_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=no",
        "--ignore-submodules=none",
        "-z",
        "--",
        str(package_relative),
    )
    if status:
        raise ValueError(
            "LIBERO Git source tree has tracked or submodule changes; preparation "
            "requires content matching HEAD"
        )

    for ignored_arguments in ((), ("--ignored",)):
        extras = _git_output(
            repo_root,
            "ls-files",
            "--others",
            *ignored_arguments,
            "--exclude-standard",
            "-z",
            "--",
            str(package_relative),
        )
        for raw_relative in (item for item in extras.split(b"\0") if item):
            relative = Path(os.fsdecode(raw_relative))
            if relative.suffix == ".pyc" and "__pycache__" in relative.parts:
                # Explicit checkout imports use a temporary pycache prefix, so
                # adjacent cache files cannot affect the selected benchmark API.
                continue
            raise ValueError(
                "LIBERO Git checkout contains an untracked or ignored file inside "
                f"its source or asset tree: {relative}"
            )


def _resolve_checkout_revision(
    checkout_path: Path,
    source_revision: str | None,
) -> str:
    import_root = _libero_import_root(checkout_path)
    if not (import_root / ".git").exists():
        if source_revision is None:
            raise ValueError(
                "canonical LIBERO preparation requires an explicit source_revision "
                "when checkout_path is not a Git checkout"
            )
        return _nonempty_string(source_revision, field="source_revision")

    repo_root = Path(
        os.fsdecode(_git_output(import_root, "rev-parse", "--show-toplevel")).strip()
    ).resolve()
    if repo_root != import_root:
        raise ValueError(
            "checkout_path must identify the LIBERO Git worktree, not a copy inside "
            "another repository"
        )
    head_revision = os.fsdecode(
        _git_output(repo_root, "rev-parse", "--verify", "HEAD^{commit}")
    ).strip()
    if source_revision is not None:
        requested_revision = _nonempty_string(source_revision, field="source_revision")
        try:
            resolved_requested = os.fsdecode(
                _git_output(
                    repo_root,
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    f"{requested_revision}^{{commit}}",
                )
            ).strip()
        except RuntimeError as exc:
            raise ValueError(
                f"LIBERO source_revision {requested_revision!r} is not a commit in checkout_path"
            ) from exc
        if resolved_requested != head_revision:
            raise ValueError(
                "LIBERO source_revision does not match checkout_path HEAD: "
                f"expected {head_revision}, got {resolved_requested}"
            )

    _verify_git_source_tree(repo_root, import_root)
    return head_revision


def _benchmark_factory(benchmarks: Mapping[str, Any], suite: str) -> Any:
    for name, factory in benchmarks.items():
        if str(name).lower() == suite.lower():
            return factory
    raise ValueError(f"LIBERO suite {suite!r} is not registered in this checkout")


def _official_task_string(task: Any, attribute: str) -> str:
    value = getattr(task, attribute, None)
    return _nonempty_string(value, field=f"official task {attribute}")


def _canonical_rows(
    get_benchmark_dict: Any,
    *,
    suite: str,
    task_order_index: int,
) -> list[dict[str, Any]]:
    """Generate input rows directly from official LIBERO task metadata."""

    benchmarks = get_benchmark_dict()
    if not isinstance(benchmarks, Mapping):
        raise RuntimeError("LIBERO get_benchmark_dict() must return a mapping")
    factory = _benchmark_factory(benchmarks, suite)
    if not callable(factory):
        raise RuntimeError(f"LIBERO suite factory for {suite!r} is not callable")
    try:
        benchmark = factory(task_order_index)
    except Exception as exc:
        raise ValueError(
            f"LIBERO task_order_index {task_order_index} is not available in suite {suite!r}: {exc}"
        ) from exc
    get_num_tasks = getattr(benchmark, "get_num_tasks", None)
    get_task = getattr(benchmark, "get_task", None)
    get_init_states = getattr(benchmark, "get_task_init_states", None)
    if not all(callable(item) for item in (get_num_tasks, get_task, get_init_states)):
        raise RuntimeError(
            f"LIBERO suite {suite!r} does not expose the required benchmark metadata API"
        )
    try:
        task_count = int(get_num_tasks())
    except Exception as exc:
        raise ValueError(f"LIBERO suite {suite!r} did not report a task count: {exc}") from exc
    if task_count <= 0:
        raise ValueError(f"LIBERO suite {suite!r} has no tasks")

    rows: list[dict[str, Any]] = []
    for task_index in range(task_count):
        try:
            task = get_task(task_index)
        except Exception as exc:
            raise ValueError(
                f"LIBERO task_index {task_index} is not available in suite {suite!r} "
                f"under task_order_index {task_order_index}: {exc}"
            ) from exc
        task_fields: dict[str, str] = {
            "task_name": _official_task_string(task, "name"),
            "language": _official_task_string(task, "language"),
            "problem_folder": _official_task_string(task, "problem_folder"),
            "bddl_file": _official_task_string(task, "bddl_file"),
            "init_states_file": _official_task_string(task, "init_states_file"),
        }
        problem = getattr(task, "problem", None)
        if problem is not None:
            task_fields["problem"] = _nonempty_string(problem, field="official task problem")
        try:
            initial_states = get_init_states(task_index)
            initial_state_count = len(initial_states)
        except Exception as exc:
            raise ValueError(
                f"LIBERO initial states are unavailable for suite {suite!r}, "
                f"task_index {task_index}: {exc}"
            ) from exc
        if initial_state_count <= 0:
            raise ValueError(
                f"LIBERO task_index {task_index} in suite {suite!r} has no initial states"
            )

        demonstration_path: str | None = None
        get_demonstration = getattr(benchmark, "get_task_demonstration", None)
        if callable(get_demonstration):
            try:
                demonstration_path = _nonempty_string(
                    get_demonstration(task_index),
                    field="official demonstration path",
                )
            except (AssertionError, FileNotFoundError, IndexError, OSError):
                # Demonstrations are provenance, not required execution input.
                demonstration_path = None

        for initial_state_index in range(initial_state_count):
            row: dict[str, Any] = {
                # A canonical row is one task and one initial state, so those
                # fields alone identify it. Stating the id here keeps identity
                # independent of whether the demonstration HDF5s happen to be
                # downloaded: LIBERO ships datasets separately, and folding an
                # optional provenance field into task_uid would stop prepared
                # builds from joining across machines.
                "source_record_id": _compose_identity(
                    [
                        suite,
                        str(task_order_index),
                        str(task_index),
                        task_fields["task_name"],
                        str(initial_state_index),
                    ]
                ),
                "suite": suite,
                "task_order_index": task_order_index,
                "task_index": task_index,
                "task_name": task_fields["task_name"],
                "language": task_fields["language"],
                "problem_folder": task_fields["problem_folder"],
                "bddl_file": task_fields["bddl_file"],
                "init_states_file": task_fields["init_states_file"],
                "initial_state_index": initial_state_index,
            }
            if "problem" in task_fields:
                row["problem"] = task_fields["problem"]
            if demonstration_path is not None:
                row["demonstration_path"] = demonstration_path
            rows.append(row)
    return rows


def _compose_identity(parts: Sequence[str]) -> str:
    """Join identity components without allowing delimiter collisions."""

    return ":".join(quote(part, safe="") for part in parts)


def _canonical_normalizer(
    *,
    suite: str,
    environment_version: str,
    source_revision: str,
    dataset_license: str,
    original_content_owner: str,
    original_content_license: str,
):
    """Map rows generated by ``_canonical_rows`` into the shared row contract."""

    def normalize(raw: Mapping[str, Any], context: NormalizeContext) -> PreparedExample:
        row_suite = _suite_name(raw.get("suite"))
        if row_suite != suite:
            raise ValueError(f"canonical LIBERO row suite {row_suite!r} does not match {suite!r}")
        record_id = _nonempty_string(raw.get("source_record_id"), field="source_record_id")
        instruction = _nonempty_string(raw.get("language"), field="task instruction")
        task_name = _nonempty_string(raw.get("task_name"), field="task name")
        problem_folder = _nonempty_string(raw.get("problem_folder"), field="problem folder")
        bddl_file = _nonempty_string(raw.get("bddl_file"), field="BDDL file")
        init_states_file = _nonempty_string(
            raw.get("init_states_file"), field="initial-states file"
        )
        task_order_index = _nonnegative_integer(
            raw.get("task_order_index"), field="task_order_index"
        )
        task_index = _nonnegative_integer(raw.get("task_index"), field="task_index")
        initial_state_index = _nonnegative_integer(
            raw.get("initial_state_index"), field="initial_state_index"
        )
        demonstration_path = raw.get("demonstration_path")
        if demonstration_path is not None:
            demonstration_path = _nonempty_string(demonstration_path, field="demonstration path")

        backend_metadata: dict[str, Any] = {
            "suite": row_suite,
            "task_order_index": task_order_index,
            "task_index": task_index,
            "task_name": task_name,
            "problem_folder": problem_folder,
            "bddl_file": bddl_file,
            "init_states_file": init_states_file,
            "initial_state_index": initial_state_index,
        }
        if demonstration_path is not None:
            backend_metadata["demonstration_path"] = demonstration_path

        source_metadata: dict[str, Any] = {}
        if "problem" in raw:
            source_metadata["problem"] = _nonempty_string(
                raw["problem"], field="official task problem"
            )

        return PreparedExample(
            task_uid=task_uid(context.source_id, record_id),
            source_id=context.source_id,
            source_record_id=record_id,
            source_order=context.source_order,
            split=context.split,
            group_id=row_suite,
            statement=instruction,
            domain="robotics",
            answer="environment",
            answer_type="none",
            env_payload={
                "benchmark": "libero",
                "environment_version": environment_version,
                **backend_metadata,
            },
            extra={
                "source_instruction_key": "language",
                "source_id_key": "source_record_id",
                "source_suite_key": "suite",
                "source_demo_id_key": (
                    "demonstration_path" if demonstration_path is not None else None
                ),
                "source_fields": sorted(raw),
                "source_metadata": source_metadata,
            },
            grader_id="environment_success",
            source_uri=_LIBERO_SOURCE_URI,
            source_revision=source_revision,
            dataset_license=dataset_license,
            original_content_owner=original_content_owner,
            original_content_license=original_content_license,
            raw_digest=raw_digest(raw),
            builder_version=context.builder_version,
        )

    return normalize


def prepare_from_checkout(
    *,
    checkout_path: Path | str,
    suite: str,
    environment_version: str,
    source_revision: str | None = None,
    task_order_index: int = 0,
    dataset_name: str | None = None,
    output_root: Path | None = None,
    dataset_version: str = "v1",
    split: str | None = None,
    output_format: OutputFormat | str = OutputFormat.PARQUET,
    if_exists: ExistingPolicy | str = ExistingPolicy.REUSE,
    dataset_license: str = "unverified",
    original_content_owner: str = "unverified",
    original_content_license: str = "unverified",
) -> PreparedDataset:
    """Prepare rows generated directly from an official LIBERO checkout.

    Task name, language, BDDL, Initial-State count, and optional Demonstration
    path all come from ``get_benchmark_dict()``. The Simulator is never started.
    """

    if checkout_path is None:
        raise ValueError("canonical LIBERO preparation requires checkout_path")
    checkout_root = Path(checkout_path).expanduser().resolve()
    if not checkout_root.is_dir():
        raise ValueError(f"checkout_path must be an existing directory, got {checkout_root}")
    normalized_suite = _suite_name(suite)
    environment_version = _nonempty_string(
        environment_version,
        field="environment_version",
    )
    task_order_index = _nonnegative_integer(task_order_index, field="task_order_index")
    split_name = (
        _DEFAULT_SPLIT[normalized_suite]
        if split is None
        else _nonempty_string(split, field="split")
    )
    dataset_license = _nonempty_string(dataset_license, field="dataset_license")
    original_content_owner = _nonempty_string(
        original_content_owner,
        field="original_content_owner",
    )
    original_content_license = _nonempty_string(
        original_content_license,
        field="original_content_license",
    )
    resolved_revision = _resolve_checkout_revision(checkout_root, source_revision)
    source_id = dataset_name or normalized_suite
    source_name = (
        "libero://checkout/"
        f"{quote(resolved_revision, safe='')}/"
        f"{quote(normalized_suite, safe='')}/"
        f"{task_order_index}"
    )
    request = BuildRequest(
        dataset_name=source_id,
        dataset_version=dataset_version,
        data_source=source_name,
        revision=resolved_revision,
        splits=(split_name,),
        output_root=output_root or default_root(),
        output_format=OutputFormat(output_format),
        if_exists=ExistingPolicy(if_exists),
    )

    # The import session covers row generation only. Everything after it --
    # normalization, file writes, the manifest, the atomic commit, and the lazy
    # pyarrow/datasets imports -- runs with the ordinary sys.path and no
    # pycache prefix pointing at a directory this scope is about to delete.
    with _benchmark_api(checkout_root) as get_benchmark_dict:
        rows = _canonical_rows(
            get_benchmark_dict,
            suite=normalized_suite,
            task_order_index=task_order_index,
        )

    return prepare_dataset(
        request,
        _canonical_normalizer(
            suite=normalized_suite,
            environment_version=environment_version,
            source_revision=resolved_revision,
            dataset_license=dataset_license,
            original_content_owner=original_content_owner,
            original_content_license=original_content_license,
        ),
        builder_name=BUILDER_NAME,
        builder_version=BUILDER_VERSION,
        build_options={
            "source_mode": "canonical",
            "suite": normalized_suite,
            "task_order_index": task_order_index,
            "environment_version": environment_version,
            "source_revision": resolved_revision,
            "checkout_validation": "rows-generated-from-checkout",
            "dataset_license": dataset_license,
            "original_content_owner": original_content_owner,
            "original_content_license": original_content_license,
        },
        source_rows={split_name: rows},
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkout-path",
        type=Path,
        required=True,
        help="Official LIBERO checkout used as the canonical Dataset source.",
    )
    parser.add_argument("--suite", required=True, choices=LIBERO_SUITES)
    parser.add_argument(
        "--environment-version",
        required=True,
        help="Official LIBERO checkout or release identity used to execute these tasks.",
    )
    parser.add_argument(
        "--dataset-name",
        help="Prepared Dataset name; defaults to the selected LIBERO suite.",
    )
    parser.add_argument("--dataset-version", default="v1")
    parser.add_argument(
        "--source-revision",
        help="Checkout revision; when omitted, a Git checkout's HEAD is used.",
    )
    parser.add_argument(
        "--task-order-index",
        type=int,
        default=0,
        help="Official LIBERO task-order index; defaults to 0.",
    )
    parser.add_argument(
        "--splits",
        help="Prepared split name; defaults to train for libero_90 and test otherwise.",
    )
    parser.add_argument("--output-root", type=Path, default=default_root())
    parser.add_argument(
        "--format", choices=[item.value for item in OutputFormat], default="parquet"
    )
    parser.add_argument(
        "--if-exists", choices=[item.value for item in ExistingPolicy], default="reuse"
    )
    parser.add_argument("--dataset-license", default="unverified")
    parser.add_argument("--original-content-owner", default="unverified")
    parser.add_argument("--original-content-license", default="unverified")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    splits = (
        None
        if args.splits is None
        else tuple(split.strip() for split in args.splits.split(",") if split.strip())
    )
    if args.splits is not None and len(splits or ()) != 1:
        _parser().error("LIBERO checkout preparation accepts exactly one --splits value")
    prepared = prepare_from_checkout(
        checkout_path=args.checkout_path,
        suite=args.suite,
        environment_version=args.environment_version,
        source_revision=args.source_revision,
        task_order_index=args.task_order_index,
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
        split=(splits or (None,))[0],
        output_root=args.output_root,
        output_format=args.format,
        if_exists=args.if_exists,
        dataset_license=args.dataset_license,
        original_content_owner=args.original_content_owner,
        original_content_license=args.original_content_license,
    )
    print(prepared.root)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the module CLI
    raise SystemExit(main())

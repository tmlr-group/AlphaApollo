"""Load a caller-supplied AFlow checkout without owning runtime semantics."""

from __future__ import annotations

import asyncio
import importlib
import sys
import types
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import RLock

from alphahebe.prompt_search.sampling import MessageLLM

_OFFICIAL_IMPORT_LOCK = RLock()


class AFlowAdapterError(RuntimeError):
    """The trusted upstream checkout or one of its proposals is incompatible."""


@dataclass(frozen=True, slots=True)
class AFlowUpstream:
    """Loaded official AFlow types plus a digest of their source."""

    optimizer_module: types.ModuleType
    optimizer_type: type
    graph_utils_type: type
    format_error_type: type[Exception]
    source_digest: str


class _TrackedAsyncio:
    """Delegate asyncio while retaining every loop created by upstream AFlow."""

    def __init__(self, delegate: types.ModuleType) -> None:
        self._delegate = delegate
        self._current_loop: asyncio.AbstractEventLoop | None = None
        self.created_loops: list[asyncio.AbstractEventLoop] = []

    def new_event_loop(self) -> asyncio.AbstractEventLoop:
        loop = self._delegate.new_event_loop()
        self.created_loops.append(loop)
        return loop

    def set_event_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._current_loop = loop

    def get_event_loop(self) -> asyncio.AbstractEventLoop:
        if self._current_loop is None:
            return self._delegate.get_event_loop()
        return self._current_loop

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._delegate, name)


@contextmanager
def _official_modules(root: Path):
    """Import the script-based upstream ``scripts`` package in isolation."""

    root = root.expanduser().resolve()
    package = root / "scripts"
    if not package.is_dir():
        raise AFlowAdapterError(f"aflow_root has no scripts directory: {root}")

    with _OFFICIAL_IMPORT_LOCK:
        previous_path = list(sys.path)
        previous = {
            name: module
            for name, module in sys.modules.items()
            if name == "scripts" or name.startswith("scripts.")
        }
        for name in list(previous):
            sys.modules.pop(name, None)
        sys.path.insert(0, str(root))
        official_package = types.ModuleType("scripts")
        official_package.__path__ = [str(package)]
        official_package.__package__ = "scripts"
        sys.modules["scripts"] = official_package

        # Evaluation and graph execution are injected by the application bridge.
        evaluator_stub = types.ModuleType("scripts.evaluator")
        evaluator_stub.DatasetType = str
        evaluator_stub.Evaluator = object
        sys.modules["scripts.evaluator"] = evaluator_stub
        sanitizer_stub = types.ModuleType("scripts.utils.sanitize")
        sanitizer_stub.sanitize = lambda **_: ""
        sys.modules["scripts.utils.sanitize"] = sanitizer_stub
        try:
            yield
        finally:
            for name in list(sys.modules):
                if name == "scripts" or name.startswith("scripts."):
                    sys.modules.pop(name, None)
            sys.modules.update(previous)
            sys.path[:] = previous_path


def load_upstream_aflow(root: str | Path) -> AFlowUpstream:
    """Load official controller types from one immutable source snapshot."""

    if not isinstance(root, (str, Path)):
        raise TypeError("aflow_root must be a path")
    source = Path(root).expanduser().resolve()
    source_digest = _aflow_source_digest(source)
    with _official_modules(source):
        try:
            optimizer = importlib.import_module("scripts.optimizer")
            formatter = importlib.import_module("scripts.formatter")
            graph_utils = importlib.import_module("scripts.optimizer_utils.graph_utils")
            if _aflow_source_digest(source) != source_digest:
                raise AFlowAdapterError("AFlow source changed while it was being loaded")
            return AFlowUpstream(
                optimizer_module=optimizer,
                optimizer_type=optimizer.Optimizer,
                graph_utils_type=graph_utils.GraphUtils,
                format_error_type=formatter.FormatError,
                source_digest=source_digest,
            )
        except (ImportError, AttributeError) as exc:
            raise AFlowAdapterError(f"could not load official AFlow components: {exc}") from exc


def _aflow_source_digest(root: Path) -> str:
    scripts = root / "scripts"
    if not scripts.is_dir():
        raise AFlowAdapterError(f"aflow_root has no scripts directory: {root}")
    files = sorted(path for path in scripts.rglob("*.py") if path.is_file())
    if not files:
        raise AFlowAdapterError(f"aflow_root has no Python sources beneath: {scripts}")
    digest = sha256()
    try:
        for path in files:
            relative = path.relative_to(root).as_posix().encode("utf-8")
            content = path.read_bytes()
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
    except OSError as exc:
        raise AFlowAdapterError(f"could not fingerprint AFlow source: {exc}") from exc
    return digest.hexdigest()


class _AFlowMessageLLM:
    def __init__(self, llm: MessageLLM, format_error_type: type[Exception]) -> None:
        if not isinstance(llm, MessageLLM):
            raise TypeError("optimizer_llm must implement propose(messages)")
        self._llm = llm
        self._format_error_type = format_error_type

    async def __call__(self, prompt: str) -> str:
        return self._llm.propose([{"role": "user", "content": prompt}])

    async def call_with_format(self, prompt: str, formatter) -> Mapping[str, str]:  # noqa: ANN001
        raw = await self(formatter.prepare_prompt(prompt))
        valid, parsed = formatter.validate_response(raw)
        if not valid or not isinstance(parsed, Mapping):
            message = formatter.format_error_message()
            raise self._format_error_type(f"{message}. Raw response: {raw}")
        return parsed


class BoundedExperienceUtils:
    """Preserve upstream experience semantics while bounding regeneration."""

    def __init__(self, upstream, proposal_attempt_limit: int) -> None:  # noqa: ANN001
        if isinstance(proposal_attempt_limit, bool) or not isinstance(proposal_attempt_limit, int):
            raise TypeError("proposal_attempt_limit must be an integer")
        if proposal_attempt_limit <= 0:
            raise ValueError("proposal_attempt_limit must be positive")
        self._upstream = upstream
        self._limit = proposal_attempt_limit
        self._rejections = 0

    def load_experience(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        return self._upstream.load_experience(*args, **kwargs)

    def format_experience(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        return self._upstream.format_experience(*args, **kwargs)

    def check_modification(self, *args, **kwargs) -> bool:  # noqa: ANN002, ANN003
        accepted = bool(self._upstream.check_modification(*args, **kwargs))
        if accepted:
            self._rejections = 0
            return True
        self._rejections += 1
        if self._rejections >= self._limit:
            raise AFlowAdapterError(f"AFlow exhausted {self._limit} duplicate proposal attempts")
        return False

    def create_experience_data(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        return self._upstream.create_experience_data(*args, **kwargs)

    def update_experience(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        return self._upstream.update_experience(*args, **kwargs)


def instantiate_official_optimizer(
    upstream: AFlowUpstream,
    *,
    optimizer_llm: MessageLLM,
    workspace: Path,
    dataset: str,
    question_type: str,
    operators: Sequence[str],
    sample: int,
    initial_round: int,
    max_rounds: int,
    validation_rounds: int,
    check_convergence: bool,
):
    """Construct official AFlow with provider identity supplied by its bridge."""

    bridge = _AFlowMessageLLM(optimizer_llm, upstream.format_error_type)
    module = upstream.optimizer_module
    original_factory = module.create_llm_instance
    module.create_llm_instance = lambda _config: bridge
    try:
        return upstream.optimizer_type(
            dataset=dataset,
            question_type=question_type,
            opt_llm_config=None,
            exec_llm_config=None,
            operators=list(operators),
            sample=sample,
            check_convergence=check_convergence,
            optimized_path=str(workspace),
            initial_round=initial_round,
            max_rounds=max_rounds,
            validation_rounds=validation_rounds,
        )
    finally:
        module.create_llm_instance = original_factory


def run_official_optimizer(upstream: AFlowUpstream, optimizer, mode: str) -> None:  # noqa: ANN001
    """Run upstream optimization without leaking its event-loop lifecycle."""

    module = upstream.optimizer_module
    original_asyncio = getattr(module, "asyncio", None)
    if original_asyncio is not asyncio:
        raise AFlowAdapterError("official AFlow optimizer has an unsupported asyncio binding")

    tracked_asyncio = _TrackedAsyncio(asyncio)
    module.asyncio = tracked_asyncio
    try:
        optimizer.optimize(mode)
    finally:
        module.asyncio = original_asyncio
        for loop in tracked_asyncio.created_loops:
            if not loop.is_closed():
                loop.close()


__all__ = [
    "AFlowAdapterError",
    "AFlowUpstream",
    "BoundedExperienceUtils",
    "instantiate_official_optimizer",
    "load_upstream_aflow",
    "run_official_optimizer",
]

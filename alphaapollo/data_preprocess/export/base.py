"""Export targets: prepared records out, a consumer's row shape in a file.

The mirror image of ``sources``. A source adapter turns some upstream format into
``PreparedTask``; an export target turns ``PreparedTask`` into whatever a particular
consumer reads. Together they make the package a pipeline with a pluggable end on
each side, so a new benchmark and a new trainer are both one registry entry.

A target owns its own options — a prompt for verl, a chat template for SFT — because
those are consumer policy, not properties of a problem. Nothing here imports from
Reasoning or Learning: targets emit plain dicts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from alphaapollo.data_preprocess.records import PreparedTask

__all__ = [
    "ExportTarget",
    "prompt_digest",
    "render_prompt_messages",
    "render_user_prompt",
    "write_jsonl",
    "write_parquet",
]


def render_user_prompt(task: PreparedTask, user_template: str) -> str:
    """The source's own prompt when it ships one, otherwise the caller's template."""

    return task.public.prompt or user_template.format(statement=task.public.statement)


def prompt_digest(system_prompt: str | None, user_prompt: str) -> str:
    """Identify the instruction an export actually rendered.

    The prompt is not dataset content, so it is not in the record, which makes it
    invisible afterwards unless the export says which one it used. Hashing the rendered
    text rather than its inputs keeps the digest an identity of the result: a template
    that a source prompt overrode never took part, so it must not move the value.
    """

    from alphaapollo.common.prompts import prompt_digest as common_prompt_digest

    return common_prompt_digest(system_prompt, user_prompt)


def render_prompt_messages(
    task: PreparedTask,
    *,
    system_prompt: str | None = None,
    user_template: str = "{statement}",
    prompt_ref: str | None = None,
) -> tuple[list[dict[str, str]], dict[str, str | int]]:
    """Render one export prompt from either inline fields or a complete shared resource."""

    provenance: dict[str, str | int] = {}
    if prompt_ref is not None:
        if system_prompt is not None or user_template != "{statement}":
            raise ValueError(
                "prompt_ref cannot be combined with system_prompt or a custom user_template"
            )
        from alphaapollo.common.prompts import resolve_prompt

        spec = resolve_prompt(prompt_ref)
        fields = spec.variables["user_template"]
        supported = {"problem", "statement"}
        unsupported = sorted(fields - supported)
        if unsupported:
            raise ValueError(
                f"prompt {prompt_ref!r} needs variables unavailable during dataset export: "
                f"{unsupported}"
            )
        available = {
            "problem": task.public.prompt or task.public.statement,
            "statement": task.public.statement,
        }
        values = {name: available[name] for name in fields}
        user_content = spec.render_user(**values)
        system_prompt = spec.system
        provenance.update(prompt_ref=spec.prompt_ref, prompt_version=spec.version)
    else:
        user_content = render_user_prompt(task, user_template)

    messages = [{"role": "user", "content": user_content}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})
    provenance["prompt_digest"] = prompt_digest(system_prompt, user_content)
    return messages, provenance


@runtime_checkable
class ExportTarget(Protocol):
    """What the CLI needs from any output format."""

    target_id: ClassVar[str]
    file_suffix: ClassVar[str]
    # True when the output puts ground truth beside the model-visible input. Such a
    # file is a consumer's input, never something to build a prompt from.
    emits_private: ClassVar[bool]

    def rows(self, tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]: ...

    def write(self, rows: Sequence[Mapping[str, Any]], destination: Path) -> Path: ...


def write_jsonl(rows: Sequence[Mapping[str, Any]], destination: Path) -> Path:
    from alphaapollo.data_preprocess.identity import canonical_json

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(f"{canonical_json(dict(row))}\n" for row in rows), encoding="utf-8"
    )
    return destination


def write_parquet(rows: Sequence[Mapping[str, Any]], destination: Path) -> Path:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "writing Parquet needs pyarrow; "
            "install it with `pip install 'alphaapollo[data-parquet]'`"
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([dict(row) for row in rows]), destination)
    return destination

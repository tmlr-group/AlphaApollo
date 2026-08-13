"""``python -m alphaapollo.data_preprocess`` — build, validate, list, inspect, export."""

from __future__ import annotations

import argparse
import filecmp
import sys
import tempfile
from pathlib import Path

from alphaapollo.data_preprocess.benchmarks import list_sources
from alphaapollo.data_preprocess.export import build_target, list_targets, target_options
from alphaapollo.data_preprocess.persist.store import (
    DEFAULT_VERSION,
    MANIFEST_FILE,
    PRIVATE_FILE,
    PUBLIC_FILE,
    build_tasks,
    default_root,
    read_prepared,
    write_dataset,
)
from alphaapollo.data_preprocess.validate import (
    has_errors,
    validate_dataset_dir,
    validate_tasks,
)

__all__ = ["main"]


def _report(issues: list, *, quiet_when_clean: bool = True) -> bool:
    for issue in issues:
        print(issue, file=sys.stderr if issue.level == "error" else sys.stdout)
    if not issues and quiet_when_clean:
        print("no issues")
    return has_errors(issues)


def _check_determinism(source_id: str, version: str) -> bool:
    """Two builds into separate trees must be byte-identical."""

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        first = write_dataset(source_id, Path(a), version=version)
        second = write_dataset(source_id, Path(b), version=version)
        names = [PUBLIC_FILE, PRIVATE_FILE, MANIFEST_FILE]
        match, mismatch, errors = filecmp.cmpfiles(first, second, names, shallow=False)
        if mismatch or errors:
            print(f"non-deterministic build: {sorted(mismatch + errors)}", file=sys.stderr)
            return True
        print(f"deterministic across two builds ({len(match)} files)")
    return False


def _cmd_build(args: argparse.Namespace) -> int:
    root = Path(args.out) if args.out else default_root()
    failed = False
    for source_id in args.sources or list_sources():
        tasks = build_tasks(source_id)
        issues = validate_tasks(tasks)
        failed |= _report(issues, quiet_when_clean=False)
        if has_errors(issues):
            print(f"{source_id}: refusing to write, validation failed", file=sys.stderr)
            continue
        target = write_dataset(source_id, root, version=args.version, tasks=tasks)
        print(f"{source_id}: wrote {len(tasks)} records to {target}")
        written = validate_dataset_dir(source_id, args.version, root)
        failed |= _report(written, quiet_when_clean=False)
        if args.check_determinism:
            failed |= _check_determinism(source_id, args.version)
    return 1 if failed else 0


def _cmd_validate(args: argparse.Namespace) -> int:
    root = Path(args.out) if args.out else default_root()
    failed = False
    for source_id in args.sources or list_sources():
        print(f"== {source_id}")
        failed |= _report(validate_tasks(build_tasks(source_id)))
        try:
            written = validate_dataset_dir(source_id, args.version, root)
        except FileNotFoundError:
            print("  no written dataset; validated the in-memory build only")
            continue
        failed |= _report(written)
    return 1 if failed else 0


def _cmd_list(_: argparse.Namespace) -> int:
    print("sources:")
    for source_id in list_sources():
        print(f"  {source_id}")
    print("export targets:")
    for target_id in list_targets():
        print(f"  {target_id}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    root = Path(args.out) if args.out else None
    for task in read_prepared(args.source, args.version, root):
        if args.task_uid and task.identity.task_uid != args.task_uid:
            continue
        ident = task.identity
        print(f"{ident.task_uid}  #{ident.source_order}  id={ident.source_record_id}")
        print(f"  statement: {task.public.statement[:100]}...")
        print(f"  grader:    {task.grading.grader_id} {dict(task.grading.answer_space)}")
        if args.reveal_answer:
            print(f"  answer:    {task.private.answer}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    root = Path(args.out) if args.out else None
    options = {spec.name: getattr(args, spec.name) for spec in target_options(args.target)}
    target = build_target(args.target, **options)
    tasks = read_prepared(args.source, args.version, root)
    rows = target.rows(tasks)
    if not rows:
        print(f"{args.source}: target {args.target!r} produced no rows", file=sys.stderr)
        return 1
    destination = Path(args.destination)
    if destination.suffix != target.file_suffix:
        destination = destination / f"{args.source}{target.file_suffix}"
    written = target.write(rows, destination)
    print(f"{args.source}: wrote {len(rows)} {args.target} rows to {written}")
    if getattr(target, "emits_private", False):
        print(
            f"  note: {written.name} carries ground truth; it is a consumer's input, "
            "not a file to build prompts from",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alphaapollo.data_preprocess")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument(
        "--out", help="dataset root; defaults to the git-ignored package data directory"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="convert registered sources into prepared records")
    build.add_argument("sources", nargs="*")
    build.add_argument("--check-determinism", action="store_true")
    build.set_defaults(func=_cmd_build)

    validate = sub.add_parser("validate", help="re-run validation over sources and written data")
    validate.add_argument("sources", nargs="*")
    validate.set_defaults(func=_cmd_validate)

    sub.add_parser("list", help="list registered sources and export targets").set_defaults(
        func=_cmd_list
    )

    inspect = sub.add_parser("inspect", help="print prepared records")
    inspect.add_argument("source")
    inspect.add_argument("--task-uid")
    # Off by default: the whole point of the split is that reading gold is a deliberate act.
    inspect.add_argument("--reveal-answer", action="store_true")
    inspect.set_defaults(func=_cmd_inspect)

    export = sub.add_parser("export", help="render prepared records for a consumer")
    # One subcommand per registered target, each carrying only the options it declares.
    targets = export.add_subparsers(dest="target", required=True)
    for target_id in list_targets():
        target_parser = targets.add_parser(target_id, help=f"export as {target_id}")
        target_parser.add_argument("source")
        target_parser.add_argument("destination", help="output file, or a directory to name one in")
        for spec in target_options(target_id):
            flag = f"--{spec.name.replace('_', '-')}"
            if isinstance(spec.default, bool):
                # A boolean option is a switch; asking for `--include-answer true` would
                # also make "false" a truthy string.
                target_parser.add_argument(
                    flag,
                    dest=spec.name,
                    action="store_false" if spec.default else "store_true",
                    default=spec.default,
                )
            else:
                target_parser.add_argument(
                    flag, dest=spec.name, required=spec.required, default=spec.default
                )
        target_parser.set_defaults(func=_cmd_export)

    args = parser.parse_args(argv)
    return int(args.func(args))

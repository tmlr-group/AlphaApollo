"""Bind prepared studies to the source checkout that owns the native runner."""

from pathlib import Path

from examples.bio.minicell.assets import require, sha


def bootstrap(checkout):
    checkout = Path(checkout).resolve()
    actual = Path(__file__).resolve().parents[4]
    require(checkout == actual, "checkout differs from the imported native runtime")
    import alphaapollo

    require(
        Path(alphaapollo.__file__).resolve().is_relative_to(checkout),
        "an imported alphaapollo package shadows the selected checkout",
    )
    return checkout


def source_identity(checkout):
    checkout = bootstrap(checkout)
    files = set()
    for relative in ("alphaapollo/common", "examples/bio", "config"):
        for path in (checkout / relative).rglob("*"):
            if (
                path.is_file()
                and path.suffix in {".py", ".json", ".txt", ".yaml", ".yml"}
                and "__pycache__" not in path.parts
            ):
                files.add(path)
    return {path.relative_to(checkout).as_posix(): sha(path) for path in sorted(files)}


def verify_scripts(recipe):
    actual = source_identity(recipe["study"]["checkout"])
    require(recipe["runtime_files"] == actual, "executable source files changed after preparation")

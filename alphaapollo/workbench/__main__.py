"""Compatibility launcher; the canonical command is alpha-workbench."""

import sys


def main():
    try:
        from alphacore_gui.__main__ import main as launch
    except ModuleNotFoundError as exc:
        if exc.name != "alphacore_gui":
            raise
        message = (
            "The workbench moved to the independent alphacore-gui package. "
            "Install alphaapollo[web], then run alpha-workbench with the same arguments."
        )
        help_requested = "--help" in sys.argv[1:] or "-h" in sys.argv[1:]
        print(message, file=sys.stdout if help_requested else sys.stderr)
        return 0 if help_requested else 2
    return launch()


if __name__ == "__main__":
    raise SystemExit(main())

"""Legacy launcher for the Core-owned Megatron command application."""

import sys
from importlib import import_module


def _extra_args(parser):
    return import_module("alphacore_cli.pretraining").extra_args(parser)


def main_entry():
    for argument in sys.argv[1:]:
        if argument.split("=", 1)[0] in {"--converter", "--load-hf"}:
            raise ValueError(
                f"{argument.split('=', 1)[0]} is not supported by the training entry: "
                "the old --converter option never performed export and --load-hf "
                "was blocked by the Megatron bridge API. Use alpha-checkpoint-mapping "
                "for explicit checkpoint conversion."
            )
    return import_module("alphacore_cli.pretraining").main_entry()


if __name__ == "__main__":
    main_entry()

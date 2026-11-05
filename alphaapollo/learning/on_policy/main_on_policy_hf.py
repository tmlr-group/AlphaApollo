"""Legacy launcher for the independent Core training command."""

from importlib import import_module
from pathlib import Path

from alphaapollo.integrations.hebe.legacy_cli import invoke_hydra


def main_entry(config):
    return import_module("alphacore_cli.hf_training").main_entry(config)


def main(config=None):
    if config is not None:
        return main_entry(config)
    command = import_module("alphacore_cli.hf_training").main
    return invoke_hydra(command, Path(__file__).parent)


if __name__ == "__main__":
    raise SystemExit(main())

"""Legacy public cache helpers and Core command forwarding."""

from importlib import import_module


def __getattr__(name):
    if name in {"parse_args", "_json_object"}:
        return getattr(import_module("alphacore_cli.improvement.dpo_reference"), name)
    return getattr(import_module("alphahebe.integrations.verl.prepare_dpo_reference"), name)


def main(argv=None):
    return import_module("alphacore_cli.improvement.dpo_reference").main(argv)


if __name__ == "__main__":
    main()

"""Compatibility exports for Core's viewer and Apollo's validated evidence exporter."""

from alphacore_cli import trajectory_viewer as _viewer
from alphacore_cli.trajectory_viewer import main as main

from alphaapollo.workflows.setup.robotics.export import (
    export_robotics_bundle as export_robotics_bundle,
)


def __getattr__(name):
    return getattr(_viewer, name)


if __name__ == "__main__":
    raise SystemExit(main())

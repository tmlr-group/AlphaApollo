"""Compatibility import for the independent Core workbench transport."""

try:
    from alphacore_gui.http import ASSETS, Handler, WorkbenchServer
except ModuleNotFoundError as exc:
    if exc.name == "alphacore_gui":
        raise ModuleNotFoundError(
            "The workbench transport moved to alphacore-gui; install alphaapollo[web]."
        ) from exc
    raise

__all__ = ["ASSETS", "Handler", "WorkbenchServer"]

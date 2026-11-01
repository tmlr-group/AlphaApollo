"""Compatibility entry point for the packaged SAM3 perception service.

Prefer ``alphaapollo-sam3`` after installing AlphaApollo with [robotics-services].
The original script arguments and public build_server/main imports remain available.
"""

from alphaapollo.common.execution.tools.robotics.serving.sam3 import build_server, main

__all__ = ["build_server", "main"]

if __name__ == "__main__":
    main()

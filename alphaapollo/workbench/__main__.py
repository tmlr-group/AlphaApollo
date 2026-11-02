"""Start the optional single-user Alpha workbench on loopback."""

import argparse
import json
import signal
import threading
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry", type=Path, required=True, help="operator-owned project/profile/history JSON"
    )
    parser.add_argument(
        "--state", type=Path, required=True, help="private durable task directory, outside Git"
    )
    parser.add_argument(
        "--port", type=int, default=0, help="loopback port; default selects a free port"
    )
    args = parser.parse_args()
    from .http import WorkbenchServer
    from .service import TaskService

    service = TaskService(args.registry, args.state)
    server = None
    try:
        server = WorkbenchServer(service, args.port)

        def stop(*_):
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print(
            json.dumps(
                {"url": server.origin, "api_version": 1, "asset_sha256": server.asset_digest}
            ),
            flush=True,
        )
        server.serve_forever(poll_interval=0.1)
    finally:
        if server:
            server.server_close()
        service.shutdown()


if __name__ == "__main__":
    main()

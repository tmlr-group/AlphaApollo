"""Standalone installed-wheel workbench smoke; no source imports or live model."""

import argparse
import importlib.metadata
import json
import sys
import sysconfig
import threading
from http.client import HTTPConnection
from importlib.resources import files
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import alphacore_gui.http as transport

    import alphaapollo.task_service.service as service
    import alphaapollo.workbench.http as http

    expected = Path(sysconfig.get_path("purelib")).resolve()
    origins = {}
    for module in (http, service, transport):
        origin = Path(module.__file__).resolve()
        owner = "alphacore_gui" if module is transport else "alphaapollo"
        if not origin.is_relative_to(expected / owner):
            raise RuntimeError("workbench import did not originate in installed site-packages")
        origins[module.__name__] = str(origin)
    direct = json.loads(
        importlib.metadata.distribution("alphaapollo").read_text("direct_url.json") or "{}"
    )
    if direct.get("dir_info", {}).get("editable"):
        raise RuntimeError("workbench smoke refuses editable installations")
    for name, _ in http.ASSETS.values():
        if not files("alphacore_gui").joinpath("web", name).read_bytes():
            raise RuntimeError("missing packaged frontend assets")
    args.output.mkdir(parents=True, exist_ok=False)
    registry = args.output / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "version": 1,
                "projects": [{"id": "smoke", "name": "Wheel smoke", "profiles": [], "runs": []}],
            }
        )
    )
    backend = service.TaskService(registry, args.output / "state")
    server = http.WorkbenchServer(backend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        client.request("GET", "/")
        response = client.getresponse()
        assert response.status == 200 and b"Alpha" in response.read()
        cookie = response.getheader("Set-Cookie").split(";", 1)[0]
        client.request("GET", "/api/v1/bootstrap", headers={"Cookie": cookie})
        response = client.getresponse()
        data = json.loads(response.read())
        assert response.status == 200 and data["api_version"] == 1
        for path, (name, mime) in http.ASSETS.items():
            client.request("GET", path)
            response = client.getresponse()
            assert response.status == 200
            assert response.getheader("Content-Type").split(";")[0] == mime
            assert response.read() == files("alphacore_gui").joinpath("web", name).read_bytes()
        client.close()
        report = {
            "passed": True,
            "python": sys.executable,
            "origins": origins,
            "editable": False,
            "asset_sha256": data["asset_sha256"],
            "api_version": 1,
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        backend.shutdown()


if __name__ == "__main__":
    main()

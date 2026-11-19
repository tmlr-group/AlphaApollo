"""Opt-in single-consumer TLS bridge to an existing FlashInfer qpool worker.

This transports immutable jobs/results only. It does not allocate GPUs, score,
release leases, transfer environments, or retry model generation.
"""

import argparse
import fcntl
import hmac
import json
import os
import re
import ssl
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from queue_state import atomic, digest

MAX_BODY = 128 * 1024 * 1024


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("Conflicting immutable queue record")
    else:
        atomic(path, value)


class QueueBridge:
    def __init__(self, inboxes, outbox, receipts):
        self.inboxes = [Path(p) for p in inboxes]
        if not self.inboxes or any(not p.is_dir() for p in self.inboxes):
            raise ValueError("Supply existing inbox directories themselves, not their parents")
        self.outbox, self.receipts = Path(outbox), Path(receipts)

    def pending(self):
        found = {}
        for folder in self.inboxes:
            for path in folder.glob("*.json"):
                if (self.outbox / path.name).exists():
                    continue
                payload = read(path)
                if digest(payload) != path.stem:
                    raise ValueError("Job filename does not match payload digest")
                if path.stem in found and found[path.stem]["payload"] != payload:
                    raise ValueError("Conflicting duplicate job")
                found[path.stem] = {
                    "key": path.stem,
                    "payload": payload,
                    "mtime": path.stat().st_mtime,
                }
        return sorted(found.values(), key=lambda j: (j["mtime"], j["key"]))

    def accept(self, delivery):
        if not isinstance(delivery, dict):
            raise ValueError("Expected result envelope")
        key, answer = delivery["key"], delivery["answer"]
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("Invalid job key")
        if not isinstance(answer, dict) or answer.get("status") not in ("complete", "blocked"):
            raise ValueError("Invalid result status")
        if answer["status"] == "complete" and not isinstance(answer.get("result"), dict):
            raise ValueError("Missing scorer result")
        path = self.outbox / (key + ".json")
        if not path.exists() and key not in {j["key"] for j in self.pending()}:
            raise ValueError("Result has no queued request")
        # Receipt first: a crash between writes is safe to replay, never overwrite a result.
        immutable(self.receipts / path.name, {"key": key, "answer": answer})
        immutable(path, answer)
        return {"accepted": key}


def handler(bridge, token):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(60)

        def log_message(self, *args):
            pass

        def authorized(self):
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token)

        def send_json(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.authorized():
                self.send_error(403)
                return
            if self.path != "/next":
                self.send_error(404)
                return
            try:
                jobs = bridge.pending()
                self.send_json(jobs[0] if jobs else None)
            except (ValueError, OSError, KeyError):
                self.send_error(409, "Invalid queue state")

        def do_POST(self):
            if not self.authorized():
                self.send_error(403)
                return
            if self.path != "/result":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    self.send_error(413)
                    return
                self.send_json(bridge.accept(json.loads(self.rfile.read(length))))
            except (ValueError, OSError, KeyError, TypeError):
                self.send_error(409, "Conflicting or invalid queue result")

    return Handler


def transfer_once(call, root):
    job = call("/next")
    if job is None:
        return None
    key, payload = job["key"], job["payload"]
    if digest(payload) != key:
        raise ValueError("Transport changed the job identity")
    immutable(root / "inbox" / (key + ".json"), payload)
    result = root / "outbox" / (key + ".json")
    if result.exists():
        receipt = call("/result", {"key": key, "answer": read(result)})
        if receipt != {"accepted": key}:
            raise ValueError("Remote did not acknowledge the exact job")
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serve", "pull"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = read(args.config)
    os.umask(0o077)
    root = Path(config["state_directory"])
    root.mkdir(parents=True, exist_ok=True)
    token = Path(config["token_file"]).read_text().strip()
    if len(token) < 32:
        raise ValueError("Use a dedicated random transport token of at least 32 characters")
    with (root / (args.mode + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "serve":
            bridge = QueueBridge(config["inboxes"], config["outbox"], root / "received")
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(config["certificate"], config["private_key"])
            with HTTPServer(
                (config["bind_host"], config["port"]), handler(bridge, token)
            ) as server:
                server.socket = context.wrap_socket(server.socket, server_side=True)
                server.serve_forever()
        else:
            url = config["url"].rstrip("/")
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username:
                raise ValueError("An HTTPS endpoint without embedded credentials is required")
            context = ssl.create_default_context(cafile=config["ca_file"])

            def call(path, data=None):
                request = urllib.request.Request(
                    url + path,
                    data=None if data is None else json.dumps(data).encode(),
                    headers={
                        "Authorization": "Bearer " + token,
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(request, context=context, timeout=60) as response:
                    body = response.read(MAX_BODY + 1)
                    if len(body) > MAX_BODY:
                        raise ValueError("Oversized queue response")
                    return json.loads(body)

            while True:
                try:
                    key = transfer_once(call, root)
                    state = {"time": time.time(), "job": key}
                except Exception as error:
                    state = {"time": time.time(), "error": type(error).__name__ + ": " + str(error)}
                atomic(root / "transport-state.json", state)
                time.sleep(3)


if __name__ == "__main__":
    main()

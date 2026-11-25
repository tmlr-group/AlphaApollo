"""A loopback OpenAI-compatible gateway for the synthetic frozen ranking smoke."""

import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

MODEL = "synthetic-frozen-ranking"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"count": 100, "max_model_len": 262144}')
            return
        if self.path != "/v1/chat/completions" or request["model"] != MODEL:
            self.send_error(400, "unexpected synthetic gateway request")
            return

        messages = request["messages"]
        prompt = json.dumps([message for message in messages if message["role"] == "user"])
        actions = ["query_state"]
        if "query_database" in prompt:
            actions.append("query_database")
        actions.append("finalize")
        step = sum(message["role"] == "tool" for message in messages)
        if step > len(actions):
            self.send_error(400, "unexpected action after finalization")
            return
        if step == len(actions):
            finish = "stop"
            delta = {"role": "assistant", "content": "Complete"}
        else:
            finish = "tool_calls"
            delta = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": f"fixture-{step}",
                        "type": "function",
                        "function": {
                            "name": "apollo_action",
                            "arguments": json.dumps({"action": actions[step]}),
                        },
                    }
                ],
            }

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for choices in (
            [{"index": 0, "delta": delta, "finish_reason": None}],
            [{"index": 0, "delta": {}, "finish_reason": finish}],
            [],
        ):
            event = {
                "id": f"fixture-{step}",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": MODEL,
                "choices": choices,
            }
            if not choices:
                event["usage"] = {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                }
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@contextmanager
def start_gateway():
    with ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            worker.join()

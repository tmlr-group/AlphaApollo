"""Call this episode's robot tools from a program.

    from robot import observe, locate, move, grasp, release, wait

Each function takes the arguments of the tool with the same name and returns the
same result the tool returns, as a dict. Every call is one robot action: it counts
toward the episode's step limit exactly like calling the tool directly. Results
that come with camera images carry their file paths under "images"; the images
themselves are files in /workspace/obs/.

A call raises RobotStop, which ends the program with a non-zero exit code, when the
episode has ended or the program has used up the robot actions of one bash call.
A request the harness refuses raises RobotError.

From a shell:  python -m robot <tool> --json '<arguments>'
               python -m robot --help        python -m robot <tool> --help
"""

# This file is mounted read-only into the episode container as /opt/robot/robot.py.
# It uses the standard library only and holds no control logic: a call is sent to
# the harness over a Unix socket and the answer is returned.

import inspect
import json
import math
import os
import socket
import sys

SOCKET_PATH = os.environ.get("ROBOT_SOCKET", "/run/robot.sock")
_TOOLS_PATH = os.environ.get("ROBOT_TOOLS") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "tools.json"
)
_MAX_REPLY_BYTES = 1 << 20
_RULES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules.txt")


def _header():
    """This docstring, plus the rules the harness enforces in this episode (none by default)."""

    try:
        with open(_RULES_PATH, encoding="utf-8") as handle:
            rules = handle.read().strip()
    except OSError:
        return __doc__
    return __doc__.rstrip() + "\n\n" + rules + "\n"


_HEADER = _header()
# Refusals after which a program cannot do anything useful with the robot.
_STOP_CODES = frozenset(
    {
        "episode_ended",
        "action_limit",
        "no_active_call",
        "deadline_exhausted",
        "stopped_after_failure",
    }
)

__all__ = ["RobotError", "RobotStop", "above", "call", "distance", "top_down_pose", "tools"]


class RobotError(RuntimeError):
    """The harness refused a request; ``code`` names the reason."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class RobotStop(SystemExit):
    """The robot is no longer available to this program; the program ends."""

    def __init__(self, code, message):
        super().__init__(message)
        self.reason = code


def call(tool, /, **arguments):
    """Call one robot tool by name and return its result as a dict."""

    try:
        request = json.dumps({"tool": tool, "arguments": arguments}, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise RobotError(
            "invalid_request", f"arguments must be finite JSON values: {error}"
        ) from None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(SOCKET_PATH)
            connection.sendall(request.encode("utf-8") + b"\n")
            raw = b""
            while not raw.endswith(b"\n") and len(raw) <= _MAX_REPLY_BYTES:
                chunk = connection.recv(65536)
                if not chunk:
                    break
                raw += chunk
    except OSError as error:
        raise RobotStop("no_channel", f"robot channel is unavailable: {error}") from None
    try:
        reply = json.loads(raw.decode("utf-8"))
        if not isinstance(reply, dict) or not isinstance(reply.get("ok"), bool):
            raise ValueError("unexpected reply")
    except ValueError:
        raise RobotStop("no_channel", "robot channel returned no usable reply") from None
    if not reply["ok"]:
        code, message = str(reply.get("code")), str(reply.get("message"))
        raise (RobotStop if code in _STOP_CODES else RobotError)(code, message)
    result = reply.get("result")
    if not isinstance(result, dict):
        result = {"value": result}
    if reply.get("images"):
        result["images"] = list(reply["images"])
    return result


def _load_tools():
    try:
        with open(_TOOLS_PATH, encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return []
    return [tool for tool in loaded if isinstance(tool, dict) and isinstance(tool.get("name"), str)]


def _parameters(tool):
    schema = tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {}
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = [name for name in schema.get("required", ()) if name in properties]
    return properties, required


def _signature(tool):
    properties, required = _parameters(tool)
    names = required + [name for name in properties if name not in required]
    return inspect.Signature(
        [
            inspect.Parameter(
                name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                **({} if name in required else {"default": None}),
            )
            for name in names
            if name.isidentifier()
        ]
    )


def _document(tool):
    properties, required = _parameters(tool)
    lines = [str(tool.get("description", "")).strip(), "", "Parameters:"]
    for name, schema in properties.items():
        mark = "required" if name in required else "optional"
        lines.append(f"  {name} ({mark}): {json.dumps(schema, sort_keys=True)}")
    if not properties:
        lines.append("  none")
    return "\n".join(lines)


def _function(tool):
    name, signature = tool["name"], _signature(tool)

    def function(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        return call(
            name, **{key: value for key, value in bound.arguments.items() if value is not None}
        )

    function.__name__ = function.__qualname__ = name
    function.__signature__ = signature
    function.__doc__ = _document(tool)
    return function


tools = {}
for _tool in _load_tools():
    if _tool["name"].isidentifier() and _tool["name"] not in globals():
        tools[_tool["name"]] = globals()[_tool["name"]] = _function(_tool)
        __all__.append(_tool["name"])


# -- small geometry helpers (pure; they do not talk to the robot) -------------
def above(point, height):
    """The point (or pose) raised by ``height`` metres along world z."""

    values = [float(value) for value in point]
    values[2] += float(height)
    return values


def distance(a, b):
    """Straight-line distance in metres between two points (or pose positions)."""

    return math.dist([float(v) for v in a[:3]], [float(v) for v in b[:3]])


def top_down_pose(point, yaw=0.0):
    """A pose [x, y, z, roll, pitch, yaw] at ``point`` with the fingers pointing straight down."""

    return [float(point[0]), float(point[1]), float(point[2]), 0.0, math.pi / 2, float(yaw)]


def _usage():
    lines = [_HEADER.rstrip(), "", "Tools available in this episode:"]
    if not tools:
        lines.append("  (none)")
    for name, function in tools.items():
        lines.append(f"  {name}{inspect.signature(function)}")
    lines += ["", "Helpers: above(point, height), distance(a, b), top_down_pose(point, yaw=0.0)"]
    return "\n".join(lines)


# help(robot) shows this text, then every tool function with its description.
__doc__ = _usage()


def _main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0
    name, rest = argv[0], argv[1:]
    if rest and rest[0] in ("-h", "--help"):
        if name not in tools:
            print(f"unknown tool: {name}", file=sys.stderr)
            return 2
        print(f"{name}{inspect.signature(tools[name])}\n\n{tools[name].__doc__}")
        return 0
    if rest and (len(rest) != 2 or rest[0] != "--json"):
        print("usage: python -m robot <tool> --json '<arguments>'", file=sys.stderr)
        return 2
    try:
        arguments = json.loads(rest[1]) if rest else {}
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be a JSON object")
    except ValueError as error:
        print(f"invalid --json: {error}", file=sys.stderr)
        return 2
    try:
        result = call(name, **arguments)
    except RobotError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))

"""A bounded Python subset for branching on public robot tool receipts."""

from __future__ import annotations

import ast
import json
import math
import operator
from collections.abc import Callable
from typing import Any

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_NODES = (
    ast.Module,
    ast.Assign,
    ast.Name,
    ast.Store,
    ast.Load,
    ast.Expr,
    ast.If,
    ast.Compare,
    ast.Subscript,
    ast.Call,
    ast.keyword,
    ast.Constant,
    ast.List,
    ast.Dict,
    ast.UnaryOp,
    ast.USub,
    ast.Not,
    ast.BinOp,
    *_BINARY,
    *_COMPARE,
)


def run_policy_program(source: str, tools: frozenset[str], call: Callable) -> None:
    """Interpret data and calls only. Validate the entire tree before moving."""
    if not isinstance(source, str) or not source.strip() or len(source) > 4096:
        raise ValueError("program must contain 1..4096 characters")
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    if len(nodes) > 256:
        raise ValueError("program exceeds 256 syntax nodes")
    if sum(isinstance(n, ast.Call) for n in nodes) > 8:
        raise ValueError("program exceeds eight tool calls")
    for n in nodes:
        if not isinstance(n, _NODES):
            raise ValueError(f"unsupported policy syntax: {type(n).__name__}")
        if isinstance(n, ast.Call) and (
            not isinstance(n.func, ast.Name)
            or n.func.id not in tools
            or n.args
            or any(k.arg is None for k in n.keywords)
            or len({k.arg for k in n.keywords}) != len(n.keywords)
        ):
            raise ValueError("use granted tool names and explicit keyword arguments")
        if isinstance(n, ast.Assign) and (
            len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name)
        ):
            raise ValueError("assign each result to a single name")
        if isinstance(n, ast.Constant) and type(n.value) not in (int, float, bool, str, type(None)):
            raise ValueError("use JSON values")
        if isinstance(n, ast.Dict) and any(
            not isinstance(k, ast.Constant) or not isinstance(k.value, str) for k in n.keys
        ):
            raise ValueError("use literal string keys for objects")
        if isinstance(n, ast.Compare) and len(n.ops) != 1:
            raise ValueError("use a single comparison per condition")
    values: dict[str, Any] = {}

    def number(value):
        if type(value) not in (int, float) or abs(value) > 1e12 or not math.isfinite(value):
            raise ValueError("arithmetic requires finite numbers within ±1e12")
        return value

    def bounded(value):
        # Bound shared subtrees before callers can duplicate them again.
        if len(json.dumps(value, allow_nan=False)) > 32768:
            raise ValueError("policy value exceeds 32 KiB")
        return value

    def evaluate(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return values[n.id]
        if isinstance(n, ast.List):
            return bounded([evaluate(e) for e in n.elts])
        if isinstance(n, ast.Dict):
            return bounded({k.value: evaluate(v) for k, v in zip(n.keys, n.values, strict=True)})
        if isinstance(n, ast.Subscript):
            return evaluate(n.value)[evaluate(n.slice)]
        if isinstance(n, ast.BinOp):
            return number(_BINARY[type(n.op)](number(evaluate(n.left)), number(evaluate(n.right))))
        if isinstance(n, ast.UnaryOp):
            value = evaluate(n.operand)
            return not value if isinstance(n.op, ast.Not) else -number(value)
        if isinstance(n, ast.Compare):
            return _COMPARE[type(n.ops[0])](evaluate(n.left), evaluate(n.comparators[0]))
        if isinstance(n, ast.Call):
            return call(n.func.id, bounded({k.arg: evaluate(k.value) for k in n.keywords}))
        raise ValueError("unsupported expression")

    def statements(body):
        for stmt in body:
            if isinstance(stmt, ast.If):
                statements(stmt.body if evaluate(stmt.test) else stmt.orelse)
            elif isinstance(stmt, ast.Assign):
                values[stmt.targets[0].id] = evaluate(stmt.value)
            else:
                evaluate(stmt.value)

    statements(tree.body)

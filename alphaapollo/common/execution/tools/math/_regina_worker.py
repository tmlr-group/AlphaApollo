# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""One-request Regina subprocess worker.

The parent process owns timeouts and cleanup.  This worker owns the optional
Regina import and translates only the allowlisted semantic operations declared
in :mod:`alphaapollo.common.execution.tools.math.regina`.
"""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Iterator, Mapping
from typing import Any

from alphaapollo.common.execution.tools.math.regina import (
    _MAX_CROSSINGS,
    REGINA_ADAPTER_VERSION,
    REGINA_SCHEMA_VERSION,
    KnotState,
    ReginaProtocolError,
    _canonical_digest,
    validate_move,
)


def _state_from_link(link: Any) -> KnotState:
    pd = [list(crossing) for crossing in link.pdData()]
    return KnotState.build(
        pd,
        zero_crossing_components=int(link.countTrivialComponents()),
        component_count=int(link.countComponents()),
    )


def _reconstruct(state: KnotState, regina: Any) -> Any:
    try:
        link = regina.Link.fromPD([list(crossing) for crossing in state.pd])
        for _ in range(state.zero_crossing_components):
            link.insertLink(regina.ExampleLink.unknot())
    except Exception as exc:  # Regina exposes extension-defined exception classes.
        raise ReginaProtocolError("Regina could not reconstruct state.pd") from exc
    actual = _state_from_link(link)
    if (
        actual.crossing_count != state.crossing_count
        or actual.component_count != state.component_count
        or actual.zero_crossing_components != state.zero_crossing_components
    ):
        raise ReginaProtocolError("state metadata does not match trusted Regina reconstruction")
    if bool(link.pdAmbiguous()):
        raise ReginaProtocolError(
            "state.pd is orientation-ambiguous; this adapter accepts only reconstructable "
            "single-component knot states"
        )
    return link


def _existing_state_candidates(link: Any) -> Iterator[dict[str, Any]]:
    for crossing_index in range(link.size()):
        crossing = link.crossing(crossing_index)
        if link.hasR1(crossing):
            yield {"operation": "R1_REMOVE", "crossing_index": crossing_index}
        if link.hasR2(crossing):
            yield {"operation": "R2_REMOVE", "crossing_index": crossing_index}
        for side in (0, 1):
            if link.hasR3(crossing, side):
                yield {"operation": "R3", "crossing_index": crossing_index, "side": side}


def _r1_add_candidates(link: Any) -> Iterator[dict[str, Any]]:
    arc_ids = list(range(2 * link.size()))
    if link.countTrivialComponents() > 0:
        arc_ids.append(-1)
    for arc_id in arc_ids:
        arc = link.strand(arc_id)
        for side in (0, 1):
            for sign in (-1, 1):
                if link.hasR1(arc, side, sign):
                    yield {
                        "operation": "R1_ADD",
                        "arc_id": arc_id,
                        "side": side,
                        "sign": sign,
                    }


def _r2_add_candidates(link: Any) -> Iterator[dict[str, Any]]:
    arc_ids = list(range(2 * link.size()))
    if link.countTrivialComponents() > 0:
        arc_ids.append(-1)
    for upper_arc_id in arc_ids:
        upper_arc = link.strand(upper_arc_id)
        for upper_side in (0, 1):
            for lower_arc_id in arc_ids:
                lower_arc = link.strand(lower_arc_id)
                for lower_side in (0, 1):
                    if link.hasR2(upper_arc, upper_side, lower_arc, lower_side):
                        yield {
                            "operation": "R2_ADD",
                            "upper_arc_id": upper_arc_id,
                            "upper_side": upper_side,
                            "lower_arc_id": lower_arc_id,
                            "lower_side": lower_side,
                        }


def _round_robin(
    streams: list[Iterator[dict[str, Any]]],
) -> Iterator[dict[str, Any]]:
    """Interleave finite/lazy move families without materializing Regina search."""

    pending = list(streams)
    while pending:
        next_round: list[Iterator[dict[str, Any]]] = []
        for stream in pending:
            try:
                yield next(stream)
            except StopIteration:
                continue
            next_round.append(stream)
        pending = next_round


def _move_candidates(
    link: Any,
    *,
    include_additions: bool,
    maximum_increase: int,
) -> Iterator[dict[str, Any]]:
    existing = _existing_state_candidates(link)
    if not include_additions or maximum_increase < 1:
        yield from existing
        return
    streams = [existing]
    if link.size() + 1 <= _MAX_CROSSINGS:
        streams.append(_r1_add_candidates(link))
    if maximum_increase >= 2 and link.size() + 2 <= _MAX_CROSSINGS:
        streams.append(_r2_add_candidates(link))
    yield from _round_robin(streams)


def _apply_move(link: Any, move: Mapping[str, Any]) -> bool:
    operation = move["operation"]
    if operation == "R1_REMOVE":
        index = move["crossing_index"]
        return index < link.size() and bool(link.r1(link.crossing(index)))
    if operation == "R2_REMOVE":
        index = move["crossing_index"]
        return index < link.size() and bool(link.r2(link.crossing(index)))
    if operation == "R3":
        index = move["crossing_index"]
        return index < link.size() and bool(link.r3(link.crossing(index), move["side"]))
    if operation == "R1_ADD":
        arc_id = move["arc_id"]
        if arc_id >= 2 * link.size() or (arc_id == -1 and link.countTrivialComponents() == 0):
            return False
        return bool(link.r1(link.strand(arc_id), move["side"], move["sign"]))
    if operation == "R2_ADD":
        upper_id = move["upper_arc_id"]
        lower_id = move["lower_arc_id"]
        maximum = 2 * link.size()
        if upper_id >= maximum or lower_id >= maximum:
            return False
        if (upper_id == -1 or lower_id == -1) and link.countTrivialComponents() == 0:
            return False
        return bool(
            link.r2(
                link.strand(upper_id),
                move["upper_side"],
                link.strand(lower_id),
                move["lower_side"],
            )
        )
    raise ReginaProtocolError(f"unsupported move operation: {operation}")


def _diagnostics(link: Any) -> dict[str, Any]:
    oriented_gauss: list[str] | None = None
    if link.size() > 0 and link.countComponents() == 1:
        try:
            oriented_gauss = [str(token) for token in link.orientedGaussData()]
        except Exception:  # The code is optional diagnostic data for unsupported diagrams.
            oriented_gauss = None
    return {
        "pd_ambiguous": bool(link.pdAmbiguous()),
        "oriented_gauss": oriented_gauss,
    }


def _inspect(link: Any, state: KnotState) -> dict[str, Any]:
    return {
        # Move locators are state-local. Preserve the exact supplied PD tuple
        # order instead of returning Regina's possibly reordered pdData(); a
        # locator enumerated on one order must never be paired with another.
        "state": state.to_dict(),
        "diagnostics": _diagnostics(link),
    }


def _enumerate(link: Any, state: KnotState, payload: Mapping[str, Any]) -> dict[str, Any]:
    limit = payload.get("limit")
    include_additions = payload.get("include_additions")
    maximum_increase = payload.get("max_temporary_crossing_increase")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ReginaProtocolError("limit must be a positive integer")
    if not isinstance(include_additions, bool):
        raise ReginaProtocolError("include_additions must be a boolean")
    if isinstance(maximum_increase, bool) or not isinstance(maximum_increase, int):
        raise ReginaProtocolError("max_temporary_crossing_increase must be an integer")
    if maximum_increase < 0:
        raise ReginaProtocolError("max_temporary_crossing_increase cannot be negative")

    moves: list[dict[str, Any]] = []
    truncated = False
    for move in _move_candidates(
        link,
        include_additions=include_additions,
        maximum_increase=maximum_increase,
    ):
        if len(moves) == limit:
            truncated = True
            break
        moves.append(move)
    return {
        "state": state.to_dict(),
        "moves": moves,
        "truncated": truncated,
        "limit": limit,
        "include_additions": include_additions,
    }


def _apply(link: Any, state: KnotState, payload: Mapping[str, Any]) -> dict[str, Any]:
    move = validate_move(payload.get("move"))
    maximum_increase = payload.get("max_temporary_crossing_increase")
    if isinstance(maximum_increase, bool) or not isinstance(maximum_increase, int):
        raise ReginaProtocolError("max_temporary_crossing_increase must be an integer")
    if maximum_increase < 0:
        raise ReginaProtocolError("max_temporary_crossing_increase cannot be negative")
    increase = {"R1_ADD": 1, "R2_ADD": 2}.get(move["operation"], 0)
    if increase > maximum_increase:
        raise ReginaProtocolError("move exceeds the system-owned temporary crossing bound")
    if link.size() + increase > _MAX_CROSSINGS:
        raise ReginaProtocolError("move exceeds the maximum 16-crossing state bound")
    if not _apply_move(link, move):
        raise ReginaProtocolError("the selected state-local move is not legal")
    after = _state_from_link(link)
    return {
        "move": move,
        "after_state": after.to_dict(),
        "receipt": {
            "operation": move["operation"],
            "before_digest": state.digest,
            "after_digest": after.digest,
            "crossing_delta": after.crossing_count - state.crossing_count,
        },
    }


def handle_request(payload: object, regina: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ReginaProtocolError("worker request must be an object")
    raw = dict(payload)
    allowed = {
        "action",
        "state",
        "include_additions",
        "limit",
        "move",
        "max_temporary_crossing_increase",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ReginaProtocolError(f"worker request contains unknown fields: {unknown}")
    state = KnotState.from_mapping(raw.get("state"))
    link = _reconstruct(state, regina)
    action = raw.get("action")
    if action == "inspect":
        operation_result = _inspect(link, state)
    elif action == "enumerate":
        operation_result = _enumerate(link, state, raw)
    elif action == "apply":
        operation_result = _apply(link, state, raw)
    else:
        raise ReginaProtocolError("worker action must be inspect, enumerate, or apply")
    return {
        "schema_version": REGINA_SCHEMA_VERSION,
        "adapter_version": REGINA_ADAPTER_VERSION,
        "regina_version": str(regina.versionString()),
        "invocation_mode": "subprocess",
        "input_digest": _canonical_digest({**raw, "state": state.to_dict()}),
        "output_digest": _canonical_digest(operation_result),
        **operation_result,
    }


class _ReginaImportFailure(RuntimeError):
    def __init__(self, category: str, message: str) -> None:
        self.category = category
        super().__init__(message)


def _load_regina() -> Any:
    try:
        return importlib.import_module("regina")
    except ModuleNotFoundError as exc:
        if exc.name == "regina":
            raise _ReginaImportFailure(
                "installation",
                "Regina is unavailable; install the optional 'math-regina' extra",
            ) from exc
        raise _ReginaImportFailure(
            "startup",
            "Regina could not load in the selected Python; reinstall the optional "
            "'math-regina' extra and verify its Python ABI and runtime libraries",
        ) from exc
    except Exception as exc:
        raise _ReginaImportFailure(
            "startup",
            "Regina could not load in the selected Python; reinstall the optional "
            "'math-regina' extra and verify its Python ABI and runtime libraries",
        ) from exc


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        envelope = {
            "ok": False,
            "error": {"category": "protocol", "message": "worker input is not valid JSON"},
        }
        status = 1
    else:
        try:
            regina = _load_regina()
            result = handle_request(payload, regina)
        except _ReginaImportFailure as exc:
            envelope = {
                "ok": False,
                "error": {"category": exc.category, "message": str(exc)},
            }
            status = 1
        except ReginaProtocolError as exc:
            envelope = {
                "ok": False,
                "error": {"category": "validation", "message": str(exc)},
            }
            status = 1
        except Exception:
            envelope = {
                "ok": False,
                "error": {"category": "execution", "message": "Regina operation failed"},
            }
            status = 1
        else:
            envelope = {"ok": True, "result": result}
            status = 0
    json.dump(envelope, sys.stdout, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    sys.stdout.write("\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

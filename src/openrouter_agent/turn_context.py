from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ._utils import get_field


def normalize_input_to_array(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    return [value]


def build_turn_context(
    number_of_turns: int = 0,
    tool_call: Any = None,
    turn_request: Any = None,
    *,
    tool_call_status: Optional[str] = None,
    accumulated_yielded_events: Optional[Sequence[Any]] = None,
    task: Any = None,
) -> Dict[str, Any]:
    """Build a turn context. Keys whose value is None are omitted.

    The keyword-only fields are for task check calls: the checked task's
    lifecycle status, its retained yields/logs (oldest first), and a handle to
    read, steer, or cancel it.
    """
    ctx: Dict[str, Any] = {"number_of_turns": number_of_turns}
    if tool_call is not None:
        ctx["tool_call"] = tool_call
    if turn_request is not None:
        ctx["turn_request"] = turn_request
    if tool_call_status is not None:
        ctx["tool_call_status"] = tool_call_status
    if accumulated_yielded_events is not None:
        ctx["accumulated_yielded_events"] = list(accumulated_yielded_events)
    if task is not None:
        ctx["task"] = task
    return ctx


def is_input_item(value: Any) -> bool:
    """Whether a value looks like one item of a Responses `input` array: a mapping
    or model carrying a string `type` or `role`."""
    if value is None or isinstance(value, (str, bytes, type)):
        return False
    return isinstance(get_field(value, "type"), str) or isinstance(get_field(value, "role"), str)


def output_to_input_items(output: Any) -> List[Any]:
    """Convert a response's output into input items for the next request."""
    items = output if isinstance(output, list) else [output]
    return [item for item in items if is_input_item(item)]

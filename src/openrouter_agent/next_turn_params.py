from __future__ import annotations

import warnings
from typing import Any, Dict, Mapping, Sequence

from pydantic import BaseModel

from ._utils import maybe_await
from .conversation_state import parsed_tool_input
from .tool_types import ParsedToolCall, Tool, get_tool_function, is_client_tool

NEXT_TURN_KEYS = (
    "input",
    "tool_choice",
    "model",
    "models",
    "temperature",
    "max_output_tokens",
    "top_p",
    "top_k",
    "instructions",
)

#: camelCase spellings accepted in requests and in a tool's `next_turn_params`.
_CAMEL_KEYS = {
    "tool_choice": "toolChoice",
    "max_output_tokens": "maxOutputTokens",
    "top_p": "topP",
    "top_k": "topK",
}
_SNAKE_KEYS = {camel: snake for snake, camel in _CAMEL_KEYS.items()}


def build_next_turn_params_context(request: Mapping[str, Any]) -> Dict[str, Any]:
    """Current values of every settable parameter. Every key is always present."""
    defaults: Dict[str, Any] = {"input": [], "model": "", "models": []}
    context: Dict[str, Any] = {}
    for key in NEXT_TURN_KEYS:
        value = request.get(key)
        if value is None and key in _CAMEL_KEYS:
            value = request.get(_CAMEL_KEYS[key])
        context[key] = defaults.get(key) if value is None else value
    return context


def _js_type_name(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "object"


async def execute_next_turn_params_functions(
    tool_calls: Sequence[ParsedToolCall], tools: Sequence[Tool], request: Mapping[str, Any]
) -> Dict[str, Any]:
    """Run `next_turn_params` for the called tools, in `tools` order.

    Later functions see values computed by earlier ones. Returned keys are
    snake_case, whichever spelling the tool used.
    """
    context = build_next_turn_params_context(request)
    computed: Dict[str, Any] = {}
    for tool in tools:
        if not is_client_tool(tool):
            continue
        function = get_tool_function(tool)
        fns = function.get("next_turn_params")
        if not fns:
            continue
        name = function.get("name")
        for call in tool_calls:
            if call.name != name:
                continue
            if not isinstance(call.arguments, (Mapping, BaseModel)):
                raise ValueError(
                    f"Tool call arguments for {name} must be an object, got {_js_type_name(call.arguments)}"
                )
            arguments = parsed_tool_input(tool, call.arguments)
            for raw_key, fn in fns.items():
                if not callable(fn):
                    continue
                key = _SNAKE_KEYS.get(raw_key, raw_key)
                if key not in NEXT_TURN_KEYS:
                    warnings.warn(
                        f'Invalid next_turn_params key "{raw_key}" in tool "{name}". '
                        f"Valid keys: {', '.join(NEXT_TURN_KEYS)}",
                        stacklevel=2,
                    )
                    continue
                computed[key] = context[key] = await maybe_await(fn(arguments, context))
    return computed


def apply_next_turn_params_to_request(request: Mapping[str, Any], params: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a copy of `request` with `params` applied. A None value unsets the field."""
    updated = dict(request)
    for raw_key, value in params.items():
        key = _SNAKE_KEYS.get(raw_key, raw_key)
        # Drop both spellings so the request never carries two values for one field.
        updated.pop(key, None)
        if key in _CAMEL_KEYS:
            updated.pop(_CAMEL_KEYS[key], None)
        if value is not None:
            updated[key] = value
    return updated

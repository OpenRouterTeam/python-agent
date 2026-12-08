from __future__ import annotations

import warnings
from typing import Any, Dict, Mapping, Sequence

from ._utils import _CAMEL_MAP, maybe_await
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


def build_next_turn_params_context(request: Mapping[str, Any]) -> Dict[str, Any]:
    """The current values a `next_turn_params` function may read and replace.
    Missing fields get upstream's defaults (`[]`, `""`, or `None`)."""

    def value_or(key: str, default: Any) -> Any:
        value = request.get(key)
        return default if value is None else value

    return {
        "input": value_or("input", []),
        "tool_choice": request.get("tool_choice"),
        "model": value_or("model", ""),
        "models": value_or("models", []),
        "temperature": request.get("temperature"),
        "max_output_tokens": request.get("max_output_tokens"),
        "top_p": request.get("top_p"),
        "top_k": request.get("top_k"),
        "instructions": request.get("instructions"),
    }


async def execute_next_turn_params_functions(
    tool_calls: Sequence[ParsedToolCall], tools: Sequence[Tool], request: Mapping[str, Any]
) -> Dict[str, Any]:
    """Run each called tool's `next_turn_params` functions, in `tools` order and
    once per call. Later functions see values computed by earlier ones."""
    context = build_next_turn_params_context(request)
    computed: Dict[str, Any] = {}
    for matching in tools:
        if not is_client_tool(matching):
            continue
        fn_def = get_tool_function(matching)
        fns = fn_def.get("next_turn_params") or {}
        if not fns:
            continue
        name = fn_def.get("name")
        for call in (c for c in tool_calls if c.name == name):
            if not isinstance(call.arguments, Mapping):
                type_name = "array" if isinstance(call.arguments, list) else type(call.arguments).__name__
                if isinstance(call.arguments, str):
                    type_name = "string"
                raise TypeError(f"Tool call arguments for {name} must be an object, got {type_name}")
            arguments = parsed_tool_input(matching, call.arguments)
            for raw_key, fn in fns.items():
                if not callable(fn):
                    continue
                # Upstream's camelCase spellings (`toolChoice`, `maxOutputTokens`,
                # `topP`, `topK`) are accepted as aliases of the snake_case keys.
                key = _CAMEL_MAP.get(raw_key, raw_key)
                if key not in NEXT_TURN_KEYS:
                    warnings.warn(
                        f'Invalid next_turn_params key "{raw_key}" in tool "{name}". '
                        f"Valid keys: {', '.join(NEXT_TURN_KEYS)}",
                        stacklevel=2,
                    )
                    continue
                computed[key] = await maybe_await(fn(arguments, context))
                context[key] = computed[key]
    return computed


def apply_next_turn_params_to_request(request: Mapping[str, Any], params: Mapping[str, Any]) -> Dict[str, Any]:
    updated = dict(request)
    for key, value in params.items():
        if value is None:
            updated.pop(key, None)
        else:
            updated[key] = value
    return updated

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from .async_params import CLIENT_ONLY_FIELDS
from .hooks_resolve import resolve_hooks
from .model_result import ModelResult
from .tool_check import build_task_tool_api_definition, needs_task_tool
from .tool_executor import convert_tools_to_api_format
from .tool_set_types import strip_tool_set_snapshot_metadata
from .tool_types import Tool, get_tool_function, is_server_tool


def call_model(client: Any, request: Mapping[str, Any], options: Optional[Mapping[str, Any]] = None) -> ModelResult:
    """Start a run and return a `ModelResult` that can be consumed in several ways.

    See `CallModelInput` for the request keys handled by the engine; everything else is
    sent to the Responses API. The run starts on first consumption.
    """
    final_request: Dict[Any, Any] = dict(request)
    strip_tool_set_snapshot_metadata(final_request)
    engine_options = {key: final_request.pop(key) for key in CLIENT_ONLY_FIELDS if key in final_request}

    # Filter before conversion and registration, so an inactive tool is neither shown to
    # the model nor callable by it.
    tools: Optional[List[Tool]] = final_request.pop("tools", None)
    active = engine_options.pop("active_tools", None)
    if tools is not None and active is not None:
        active_names = set(active)
        tools = [t for t in tools if is_server_tool(t) or get_tool_function(t).get("name") in active_names]
    if not tools:
        # Several providers reject `tools: []`.
        tools = None
    else:
        api_tools = convert_tools_to_api_format(tools)
        checkins = (engine_options.get("async_tools") or {}).get("checkins")
        if checkins is not False and needs_task_tool(tools):
            api_tools.append(build_task_tool_api_definition())
        final_request["tools"] = api_tools

    response_options = dict(options or {})
    response_options["headers"] = {
        **(response_options.pop("http_headers", None) or {}),
        **(response_options.get("headers") or {}),
        "x-openrouter-callmodel": "true",
    }
    engine_options["hooks"] = resolve_hooks(engine_options.get("hooks"))
    return ModelResult(
        {
            **engine_options,
            "client": client,
            "request": final_request,
            "options": response_options,
            "tools": tools,
        }
    )

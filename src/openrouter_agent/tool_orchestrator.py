"""Standalone tool loop. Mirrors upstream `tool-orchestrator.ts`.

Neither upstream nor this port runs `call_model` through it: `ModelResult` drives
its own loop. It is kept, unexported, because upstream still ships and tests it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ._utils import get_field, maybe_await
from .next_turn_params import apply_next_turn_params_to_request, execute_next_turn_params_functions
from .stream_transformers import extract_tool_calls_from_response, response_has_tool_calls
from .tool_executor import execute_tool, find_tool_by_name, is_async_tool_invocation
from .tool_types import (
    ParsedToolCall,
    Tool,
    get_tool_function,
    is_auto_resolvable_tool,
    is_long_running_tool,
    is_mcp_tool,
)
from .turn_context import build_turn_context

ToolResult = Dict[str, Any]


@dataclass(frozen=True)
class ToolOrchestrationResult:
    final_response: Any
    all_responses: List[Any]
    tool_execution_results: List[ToolResult]
    conversation_input: Any


async def execute_tool_loop(
    send_request: Callable[[Any, Sequence[Any]], Any],
    initial_input: Any,
    initial_request: Mapping[str, Any],
    tools: Sequence[Tool],
    api_tools: Sequence[Any],
    *,
    on_preliminary_result: Optional[Callable[[str, Any], Any]] = None,
) -> ToolOrchestrationResult:
    """Repeat request, tool execution, and request until the model stops calling tools."""
    results: List[ToolResult] = []
    conversation_input = initial_input
    request: Dict[str, Any] = dict(initial_request)
    response = await maybe_await(send_request(conversation_input, api_tools))
    responses = [response]
    round_number = 0

    while response_has_tool_calls(response):
        round_number += 1
        calls = extract_tool_calls_from_response(response)
        found = [find_tool_by_name(tools, call.name) for call in calls]
        if not any(tool is not None and is_auto_resolvable_tool(tool) for tool in found):
            break
        settled = await asyncio.gather(
            *(_execute_call(call, tools, response, request, round_number, on_preliminary_result) for call in calls),
            return_exceptions=True,
        )
        for call, value in zip(calls, settled, strict=True):
            if isinstance(value, BaseException):
                results.append(_error_result(call, tools, value))
            elif value is not None:
                results.append(value)

        params = await execute_next_turn_params_functions(calls, tools, request)
        if params:
            request = apply_next_turn_params_to_request(request, params)
            if request.get("input") is not None:
                conversation_input = request["input"]
        response = await maybe_await(send_request(conversation_input, api_tools))
        responses.append(response)

    return ToolOrchestrationResult(response, responses, results, conversation_input)


def _error_result(call: ParsedToolCall, tools: Sequence[Tool], error: BaseException) -> ToolResult:
    tool = find_tool_by_name(tools, call.name)
    return {
        "tool_call_id": call.id,
        "tool_name": call.name,
        "source": "mcp" if tool is not None and is_mcp_tool(tool) else "client",
        "result": None,
        "error": error,
    }


async def _execute_call(
    call: ParsedToolCall,
    tools: Sequence[Tool],
    response: Any,
    request: Mapping[str, Any],
    round_number: int,
    on_preliminary_result: Optional[Callable[[str, Any], Any]],
) -> Optional[ToolResult]:
    tool = find_tool_by_name(tools, call.name)
    if tool is None:
        return _error_result(call, tools, ValueError(f'Tool "{call.name}" not found in tool definitions'))
    if not is_auto_resolvable_tool(tool):
        return None
    if is_long_running_tool(tool):
        # Refused before the body runs: a deferred `run` would open an external task that
        # this loop can never resolve.
        lifecycle = get_tool_function(tool).get("lifecycle")
        return _error_result(
            call,
            tools,
            ValueError(
                f"Tool \"{call.name}\" uses an async lifecycle ('{lifecycle}'), which execute_tool_loop does not "
                "support — run it through call_model instead."
            ),
        )
    raw = next(
        (
            item
            for item in get_field(response, "output") or []
            if get_field(item, "type") == "function_call"
            and get_field(item, "callId", get_field(item, "call_id", get_field(item, "id"))) == call.id
        ),
        None,
    )
    if raw is None:
        raise ValueError(f"Could not find raw tool call for {call.id}")
    item = {
        "type": "function_call",
        "callId": call.id,
        "name": call.name,
        "arguments": get_field(raw, "arguments"),
        "id": call.id,
        "status": get_field(raw, "status"),
    }
    context = build_turn_context(round_number, tool_call=item, turn_request=request)
    result = await execute_tool(tool, call, context, on_preliminary_result)
    return None if is_async_tool_invocation(result) else result


def tool_results_to_map(results: Sequence[ToolResult]) -> Dict[str, Dict[str, Any]]:
    return {result["tool_call_id"]: {"result": result["result"]} for result in results}


def summarize_tool_executions(results: Sequence[ToolResult]) -> str:
    lines = []
    for result in results:
        label = f"{result['tool_name']} ({result['tool_call_id']})"
        error = result.get("error")
        lines.append(f"❌ {label}: ERROR - {error}" if error is not None else f"✅ {label}: SUCCESS")
    return "\n".join(lines)


def has_tool_execution_errors(results: Sequence[ToolResult]) -> bool:
    return any(result.get("error") is not None for result in results)


def get_tool_execution_errors(results: Sequence[ToolResult]) -> List[BaseException]:
    return [result["error"] for result in results if result.get("error") is not None]

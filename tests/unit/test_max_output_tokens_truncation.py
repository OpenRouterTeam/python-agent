"""Port of upstream tests/unit/max-output-tokens-truncation.test.ts.

A turn the provider stopped at `max_output_tokens` is an unfinished batch: none
of its function calls run -- not even the ones completed before the cut-off --
and the loop does not request again on the same exhausted budget.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from openrouter_agent import call_model, step_count_is, tool
from openrouter_agent.stream_transformers import extract_tool_calls_from_response, response_has_tool_calls
from tests._fixtures import QueuedClient, make_response

_TRUNCATED_SHELL_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "callId": "call_1",
    "name": "run_shell",
    "arguments": '{"commands":',
    "status": "incomplete",
}


def _truncated_response(output: List[Dict[str, Any]]) -> Dict[str, Any]:
    return make_response(
        "resp_truncated",
        output,
        status="incomplete",
        incompleteDetails={"reason": "max_output_tokens"},
        usage={"input_tokens": 4529, "output_tokens": 3002, "total_tokens": 7531},
    )


def _truncated_batch_response() -> Dict[str, Any]:
    weather_calls = [
        {
            "type": "function_call",
            "id": f"fc_weather_{index}",
            "callId": f"call_weather_{index}",
            "name": "get_weather",
            "arguments": json.dumps({"city": city}),
            "status": "completed",
        }
        for index, city in enumerate(["Paris", "London", "Tokyo"])
    ]
    return _truncated_response([*weather_calls, {**_TRUNCATED_SHELL_CALL, "id": "fc_shell", "callId": "call_shell"}])


def _recording_tool(name: str, executed: List[Any]) -> Any:
    def execute(params: Any, _ctx: Any) -> Dict[str, Any]:
        executed.append(params)
        return {"ok": True}

    return tool(name=name, input_schema=dict, execute=execute)


def test_extracts_no_tool_calls_from_a_truncated_response() -> None:
    response = _truncated_response([_TRUNCATED_SHELL_CALL])

    assert response_has_tool_calls(response) is False
    assert extract_tool_calls_from_response(response) == []


async def test_finalizes_on_the_truncated_turn_without_executing_or_requesting_again() -> None:
    executed: List[Any] = []
    # One queued response: a second request would fail the fixture loudly.
    client = QueuedClient([_truncated_response([_TRUNCATED_SHELL_CALL])])

    response = await call_model(
        client,
        {
            "model": "test-model",
            "input": "Run echo hello.",
            "stop_when": step_count_is(3),
            "tools": [_recording_tool("run_shell", executed)],
        },
    ).get_response()

    assert executed == []
    assert len(client.requests) == 1
    assert response["id"] == "resp_truncated"
    assert response["status"] == "incomplete"


async def test_does_not_execute_calls_completed_before_the_cutoff_either() -> None:
    executed: List[Any] = []
    client = QueuedClient([_truncated_batch_response()])

    response = await call_model(
        client,
        {
            "model": "test-model",
            "input": "Weather in three cities, then run echo hello.",
            "stop_when": step_count_is(3),
            "tools": [_recording_tool("get_weather", executed), _recording_tool("run_shell", executed)],
        },
    ).get_response()

    assert executed == []
    assert len(client.requests) == 1
    assert response["status"] == "incomplete"
    # The caller gets the whole turn, cut-off item included, to resume from.
    assert [item["callId"] for item in response["output"]] == [
        "call_weather_0",
        "call_weather_1",
        "call_weather_2",
        "call_shell",
    ]

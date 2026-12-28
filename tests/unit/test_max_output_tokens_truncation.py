"""A turn cut off at `max_output_tokens` ends the run without running its calls.

Ports `packages/agent/tests/unit/max-output-tokens-truncation.test.ts`.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from openrouter_agent import call_model, step_count_is, tool
from openrouter_agent.stream_transformers import extract_tool_calls_from_response, response_has_tool_calls
from tests._fixtures import QueuedClient, function_call_item, make_response

#: The call the budget ran out in: its arguments are a fragment.
CUT_OFF = {**function_call_item("call_shell", "run_shell", '{"commands":'), "status": "incomplete"}
#: Finished before the cut-off, but part of the same plan: running them would leave a
#: silent hole in the result set.
FINISHED = [
    function_call_item(f"call_weather_{index}", "get_weather", f'{{"city":"{city}"}}')
    for index, city in enumerate(("Paris", "London", "Tokyo"))
]


def truncated(output: List[Dict[str, Any]]) -> Dict[str, Any]:
    return make_response(
        "resp_truncated", output, status="incomplete", incompleteDetails={"reason": "max_output_tokens"}
    )


def test_extracts_no_tool_calls() -> None:
    response = truncated([CUT_OFF])
    assert response_has_tool_calls(response) is False
    assert extract_tool_calls_from_response(response) == []


@pytest.mark.parametrize("output", [[CUT_OFF], [*FINISHED, CUT_OFF]], ids=["partial-call", "parallel-batch"])
async def test_finalizes_without_executing_or_requesting_again(output: List[Dict[str, Any]]) -> None:
    executed: List[Any] = []

    def execute(params: Any, _ctx: Any) -> Dict[str, bool]:
        executed.append(params)
        return {"ok": True}

    client = QueuedClient([truncated(output)])
    tools = [tool(name=name, input_schema=dict, execute=execute) for name in ("get_weather", "run_shell")]
    response = await call_model(
        client, {"model": "m", "input": "Run echo hello.", "stop_when": step_count_is(3), "tools": tools}
    ).get_response()

    assert executed == []
    assert len(client.requests) == 1
    assert (response["id"], response["status"]) == ("resp_truncated", "incomplete")
    # The caller gets the whole turn, cut-off item included, to resume from.
    assert [item["callId"] for item in response["output"]] == [item["callId"] for item in output]

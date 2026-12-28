"""Only a `completed` response may trigger tool execution.

Ports `packages/agent/tests/unit/non-completed-response-tool-calls.test.ts`. The
initial-response cases for the other statuses are in `test_non_completed_response_tools.py`.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List

import pytest

from openrouter_agent import call_model, step_count_is, tool
from openrouter_agent.conversation_state import extract_tool_calls_from_response as extract_state_tool_calls
from openrouter_agent.stream_transformers import extract_tool_calls_from_response, response_has_tool_calls
from openrouter_agent.tool_orchestrator import execute_tool_loop
from openrouter_agent.tool_types import ParsedToolCall
from tests._fixtures import QueuedClient, text_response, tool_call_response

every_non_completed_status = pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"status": "failed", "error": {"code": "server_error", "message": "boom"}}, id="failed"),
        pytest.param({"status": "cancelled"}, id="cancelled"),
        pytest.param({"status": "incomplete", "incompleteDetails": {"reason": "content_filter"}}, id="content_filter"),
        pytest.param({"status": "incomplete", "incompleteDetails": {"reason": "max_output_tokens"}}, id="max_tokens"),
        pytest.param({"status": "incomplete"}, id="incomplete-no-details"),
        pytest.param({"status": "in_progress"}, id="in_progress"),
        pytest.param({"status": "queued"}, id="queued"),
    ],
)


def shell_call(n: int = 1, **fields: Any) -> Dict[str, Any]:
    return tool_call_response(
        f"r{n}", "run_shell", call_id=f"call_{n}", arguments=f'{{"command":"echo {n}"}}', **fields
    )


def shell_tool(executed: List[Any]) -> Any:
    def execute(params: Any, _ctx: Any) -> Dict[str, bool]:
        executed.append(params)
        return {"ok": True}

    return tool(name="run_shell", input_schema=dict, execute=execute)


@every_non_completed_status
def test_extractors_return_no_calls(fields: Dict[str, Any]) -> None:
    response = shell_call(**fields)
    assert response_has_tool_calls(response) is False
    assert extract_tool_calls_from_response(response) == []
    assert extract_state_tool_calls(response) == []


def test_extractors_return_the_calls_of_a_completed_response() -> None:
    response = shell_call()
    expected = [ParsedToolCall(id="call_1", name="run_shell", arguments={"command": "echo 1"})]
    assert response_has_tool_calls(response) is True
    assert extract_tool_calls_from_response(response) == expected
    assert extract_state_tool_calls(response) == expected


async def test_refuses_an_initial_incomplete_response_without_details() -> None:
    executed: List[Any] = []
    client = QueuedClient([shell_call(status="incomplete")])
    result = call_model(client, {"model": "m", "input": "go", "tools": [shell_tool(executed)]})
    assert (await result.get_response())["status"] == "incomplete"
    assert await result.get_tool_calls() == []
    assert executed == []
    assert len(client.requests) == 1


@pytest.mark.parametrize(
    ("event_type", "fields"),
    [
        ("response.incomplete", {"status": "incomplete", "incompleteDetails": {"reason": "content_filter"}}),
        # The response's own status wins over the event's name.
        ("response.completed", {"status": "cancelled"}),
    ],
)
async def test_refuses_a_streamed_non_completed_response(event_type: str, fields: Dict[str, Any]) -> None:
    async def events() -> AsyncIterator[Dict[str, Any]]:
        yield {"type": event_type, "sequenceNumber": 1, "response": shell_call(**fields)}

    executed: List[Any] = []
    client = QueuedClient([events()])
    response = await call_model(
        client, {"model": "m", "input": "go", "stop_when": step_count_is(3), "tools": [shell_tool(executed)]}
    ).get_response()
    assert executed == []
    assert len(client.requests) == 1
    assert {key: response[key] for key in fields} == fields


async def test_refuses_a_follow_up_even_when_stop_when_fires() -> None:
    executed: List[Any] = []
    client = QueuedClient(
        [shell_call(1), shell_call(2, status="incomplete", incompleteDetails={"reason": "content_filter"})]
    )
    response = await call_model(
        client,
        {
            "model": "m",
            "input": "Run two commands.",
            "stop_when": step_count_is(1),
            "allow_final_response": True,
            "tools": [shell_tool(executed)],
        },
    ).get_response()
    assert executed == [{"command": "echo 1"}]
    assert len(client.requests) == 2
    assert (response["id"], response["status"]) == ("r2", "incomplete")


async def test_a_completed_response_still_executes() -> None:
    executed: List[Any] = []
    client = QueuedClient([shell_call(), text_response("r2", "done")])
    response = await call_model(
        client, {"model": "m", "input": "go", "stop_when": step_count_is(3), "tools": [shell_tool(executed)]}
    ).get_response()
    assert executed == [{"command": "echo 1"}]
    assert len(client.requests) == 2
    assert (response["id"], response["status"]) == ("r2", "completed")


@every_non_completed_status
async def test_execute_tool_loop_refuses(fields: Dict[str, Any]) -> None:
    executed: List[Any] = []
    sent: List[Any] = []

    async def send_request(conversation_input: Any, _api_tools: Any) -> Dict[str, Any]:
        sent.append(conversation_input)
        return shell_call(**fields)

    outcome = await execute_tool_loop(
        send_request, [{"role": "user", "content": "go"}], {"model": "m", "input": []}, [shell_tool(executed)], []
    )
    assert executed == []
    assert len(sent) == 1
    assert outcome.tool_execution_results == []
    assert outcome.final_response["status"] == fields["status"]

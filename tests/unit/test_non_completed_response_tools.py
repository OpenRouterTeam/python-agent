"""Tool calls from non-completed responses must not be executed."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List

import pytest

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, step_count_is, tool
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    make_response,
    message_item,
    text_response,
    tool_call_response,
)


def _side_effect_tool(executed: List[Any], **overrides: Any) -> Any:
    def execute(params: Dict[str, Any], _ctx: Any) -> Dict[str, bool]:
        executed.append(params)
        return {"ok": True}

    options: Dict[str, Any] = {"name": "delete_record", "input_schema": dict, "execute": execute}
    options.update(overrides)
    return tool(**options)


@pytest.mark.parametrize(
    ("status", "extra"),
    [
        ("incomplete", {"incompleteDetails": {"reason": "max_output_tokens"}}),
        ("incomplete", {"incompleteDetails": {"reason": "content_filter"}}),
        ("failed", {"error": {"code": "server_error", "message": "boom"}}),
        ("cancelled", {}),
        ("in_progress", {}),
        ("queued", {}),
        (None, {}),
    ],
)
async def test_refuses_tool_execution_for_non_completed_response_status(status: Any, extra: Dict[str, Any]) -> None:
    executed: List[Any] = []
    pre_hook_seen: List[Any] = []

    def record_pre_hook(payload: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
        pre_hook_seen.append(payload)
        return {}

    hooks = HooksManager()
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=record_pre_hook))

    client = QueuedClient(
        [
            tool_call_response(
                "r1",
                "delete_record",
                call_id="call_1",
                arguments='{"id": 7}',
                status=status,
                **extra,
            ),
            text_response("r2", "should never be reached"),
        ]
    )

    result = call_model(
        client,
        {
            "model": "test/model",
            "input": "delete 7",
            "tools": [_side_effect_tool(executed)],
            "hooks": hooks,
        },
    )
    response = await result.get_response()

    assert response["id"] == "r1"
    assert response["status"] == status
    assert executed == []
    assert pre_hook_seen == []
    assert await result.get_tool_calls() == []
    assert len(client.requests) == 1


async def test_refuses_tool_execution_from_streamed_response_incomplete_event() -> None:
    executed: List[Any] = []
    incomplete_resp = make_response(
        "r_inc",
        [
            message_item("partial"),
            function_call_item("call_1", "delete_record", '{"id": 7}'),
        ],
        status="incomplete",
        incompleteDetails={"reason": "max_output_tokens"},
    )

    async def stream_events() -> AsyncIterator[Dict[str, Any]]:
        yield {"type": "response.output_text.delta", "delta": "partial"}
        yield {"type": "response.incomplete", "response": incomplete_resp}

    client = QueuedClient([stream_events(), text_response("r2", "unreachable")])
    result = call_model(
        client,
        {"model": "test/model", "input": "delete 7", "tools": [_side_effect_tool(executed)]},
    )
    response = await result.get_response()

    assert response["id"] == "r_inc"
    assert response["status"] == "incomplete"
    assert await result.get_text() == "partial"
    assert executed == []
    assert await result.get_tool_calls() == []
    assert len(client.requests) == 1


async def test_incomplete_response_does_not_pause_for_approval_or_run_allow_final_response() -> None:
    executed: List[Any] = []
    state = MemoryStateAccessor()
    client = QueuedClient(
        [
            tool_call_response(
                "r1",
                "delete_record",
                call_id="call_1",
                arguments='{"id": 7}',
                status="incomplete",
                incompleteDetails={"reason": "content_filter"},
            ),
            text_response("r2", "unreachable"),
        ]
    )

    result = call_model(
        client,
        {
            "model": "test/model",
            "input": "delete 7",
            "tools": [_side_effect_tool(executed, require_approval=True)],
            "state": state,
            "stop_when": step_count_is(1),
            "allow_final_response": True,
        },
    )
    response = await result.get_response()

    assert response["id"] == "r1"
    assert executed == []
    assert await result.requires_approval() is False
    assert await result.get_pending_tool_calls() == []
    assert len(client.requests) == 1


async def test_completed_turn_runs_but_subsequent_incomplete_turn_does_not_execute_tools() -> None:
    executed: List[Any] = []
    client = QueuedClient(
        [
            tool_call_response("r1", "delete_record", call_id="call_1", arguments='{"id": 1}'),
            tool_call_response(
                "r2",
                "delete_record",
                call_id="call_2",
                arguments='{"id": 2}',
                status="incomplete",
                incompleteDetails={"reason": "max_output_tokens"},
            ),
            text_response("r3", "unreachable"),
        ]
    )

    result = call_model(
        client,
        {"model": "test/model", "input": "delete", "tools": [_side_effect_tool(executed)]},
    )
    response = await result.get_response()

    assert response["id"] == "r2"
    assert executed == [{"id": 1}]
    assert [c.id for c in await result.get_tool_calls()] == ["call_1"]
    assert len(client.requests) == 2

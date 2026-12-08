"""Port of the assistant-tool-call cases added to upstream
`src/lib/chat-compat.test.ts` (#11, #41, released in 1.0.0 via #93).

Message items keep this port's existing `{"type": "message", ...}` shape;
upstream emits the same item without the `type` key (both are valid
`EasyInputMessage` input for the Responses API).
"""

from __future__ import annotations

from typing import Any, Dict, List

from openrouter_agent import call_model, from_chat_messages
from tests._fixtures import QueuedClient, text_response


def _tool_call(call_id: str, name: str, arguments: str) -> Dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _function_call(call_id: str, name: str, arguments: str) -> Dict[str, Any]:
    return {
        "type": "function_call",
        "callId": call_id,
        "id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def test_emits_a_function_call_item_for_null_content_and_one_tool_call() -> None:
    result = from_chat_messages(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_tool_call("call_123", "get_weather", '{"location":"Paris"}')],
            },
            {"role": "tool", "content": "Sunny, 22C", "tool_call_id": "call_123"},
        ]
    )

    assert result == [
        {"type": "message", "role": "user", "content": "What is the weather in Paris?"},
        _function_call("call_123", "get_weather", '{"location":"Paris"}'),
        {"type": "function_call_output", "callId": "call_123", "output": "Sunny, 22C"},
    ]


def test_emits_both_a_message_and_a_function_call_when_assistant_has_text_and_tool_calls() -> None:
    result = from_chat_messages(
        [
            {
                "role": "assistant",
                "content": "Let me check the weather for you.",
                "toolCalls": [_tool_call("call_456", "get_weather", '{"location":"London"}')],
            }
        ]
    )

    assert result == [
        {"type": "message", "role": "assistant", "content": "Let me check the weather for you."},
        _function_call("call_456", "get_weather", '{"location":"London"}'),
    ]


def test_emits_one_function_call_item_per_parallel_tool_call_in_order() -> None:
    result = from_chat_messages(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    _tool_call("call_a", "get_weather", '{"location":"Paris"}'),
                    _tool_call("call_b", "get_time", '{"tz":"UTC"}'),
                ],
            }
        ]
    )

    assert result == [
        _function_call("call_a", "get_weather", '{"location":"Paris"}'),
        _function_call("call_b", "get_time", '{"tz":"UTC"}'),
    ]


def test_does_not_re_stringify_already_serialized_arguments() -> None:
    result = from_chat_messages(
        [{"role": "assistant", "content": None, "tool_calls": [_tool_call("call_raw", "noop", '{"a":1}')]}]
    )

    assert result[0]["arguments"] == '{"a":1}'


def test_emits_nothing_extra_for_an_empty_tool_calls_array() -> None:
    result = from_chat_messages([{"role": "assistant", "content": "No tools needed.", "tool_calls": []}])

    assert result == [{"type": "message", "role": "assistant", "content": "No tools needed."}]


def test_content_less_assistant_message_without_tool_calls_still_round_trips() -> None:
    result = from_chat_messages([{"role": "assistant", "content": None}])

    assert result == [{"type": "message", "role": "assistant", "content": ""}]


async def test_converted_history_is_accepted_as_call_model_input() -> None:
    items: List[Dict[str, Any]] = from_chat_messages(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": None, "tool_calls": [_tool_call("call_typed", "get_weather", "{}")]},
            {"role": "tool", "content": "ok", "tool_call_id": "call_typed"},
        ]
    )
    client = QueuedClient([text_response("r1", "done")])

    assert await call_model(client, {"model": "m", "input": items}).get_text() == "done"

    sent = client.requests[0]["input"]
    assert [item.get("type") for item in sent] == ["message", "message", "function_call", "function_call_output"]
    # Transport boundary normalizes camelCase callId to the SDK's call_id
    # (model_result.py `_send`), so the paired items correlate on the wire.
    assert sent[2]["call_id"] == sent[3]["call_id"] == "call_typed"

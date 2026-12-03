"""Port of upstream src/lib/chat-compat.test.ts -- assistant tool-call conversion (#11, #41).

Divergence (pre-existing, kept): this port's message items carry an explicit
`"type": "message"`; upstream emits bare `{role, content}` easy-input messages.
Both are valid Responses API input items.
"""

from __future__ import annotations

from typing import Any, Dict, List

from openrouter_agent import call_model, from_chat_messages, tool
from tests._fixtures import QueuedClient, text_response


def test_emits_function_call_for_assistant_with_null_content_and_one_tool_call() -> None:
    result = from_chat_messages(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"location":"Paris"}'},
                    }
                ],
            },
            {"role": "tool", "content": "Sunny, 22C", "tool_call_id": "call_123"},
        ]
    )

    assert result == [
        {"type": "message", "role": "user", "content": "What is the weather in Paris?"},
        {
            "type": "function_call",
            "callId": "call_123",
            "id": "call_123",
            "name": "get_weather",
            "arguments": '{"location":"Paris"}',
            "status": "completed",
        },
        {"type": "function_call_output", "callId": "call_123", "output": "Sunny, 22C"},
    ]


def test_emits_message_and_function_call_when_assistant_has_text_and_tool_calls() -> None:
    result = from_chat_messages(
        [
            {
                "role": "assistant",
                "content": "Let me check the weather for you.",
                # camelCase key (upstream's SDK shape) is accepted too.
                "toolCalls": [
                    {
                        "id": "call_456",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"location":"London"}'},
                    }
                ],
            }
        ]
    )

    assert result == [
        {"type": "message", "role": "assistant", "content": "Let me check the weather for you."},
        {
            "type": "function_call",
            "callId": "call_456",
            "id": "call_456",
            "name": "get_weather",
            "arguments": '{"location":"London"}',
            "status": "completed",
        },
    ]


def test_emits_one_function_call_per_parallel_tool_call_in_order() -> None:
    result = from_chat_messages(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": '{"tz":"UTC"}'}},
                ],
            }
        ]
    )

    assert [(item["type"], item["callId"], item["name"]) for item in result] == [
        ("function_call", "call_a", "get_weather"),
        ("function_call", "call_b", "get_time"),
    ]


def test_does_not_restringify_already_serialized_arguments() -> None:
    result = from_chat_messages(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_raw", "type": "function", "function": {"name": "noop", "arguments": '{"a":1}'}}
                ],
            }
        ]
    )

    assert len(result) == 1
    assert result[0]["arguments"] == '{"a":1}'


def test_content_less_assistant_without_tool_calls_still_round_trips_as_empty_message() -> None:
    assert from_chat_messages([{"role": "assistant", "content": None}]) == [
        {"type": "message", "role": "assistant", "content": ""}
    ]


async def test_replayed_chat_history_sends_function_call_before_its_output() -> None:
    """The point of #11: replaying a tool-calling chat history through call_model
    must not orphan the function_call_output from its function_call."""
    client = QueuedClient([text_response("r1", "It was sunny.")])
    executed: List[Dict[str, Any]] = []
    history = from_chat_messages(
        [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "content": "Sunny", "tool_call_id": "call_1"},
            {"role": "user", "content": "And so?"},
        ]
    )

    result = call_model(
        client,
        {
            "model": "test-model",
            "input": history,
            "tools": [tool(name="get_weather", input_schema=dict, execute=lambda p, _c: executed.append(p))],
        },
    )

    assert await result.get_text() == "It was sunny."
    assert executed == []
    assert len(client.requests) == 1
    sent = client.requests[0]["input"]
    types = [item.get("type") for item in sent]
    assert types == ["message", "function_call", "function_call_output", "message"]
    # Transport boundary normalizes callId -> call_id (model_result.py `_send`).
    assert sent[1]["call_id"] == "call_1"
    assert sent[2]["call_id"] == "call_1"

"""Port of upstream `src/lib/chat-compat.test.ts`.

The #41 case (`fromChatMessages` result assignable to `Item[]`) is type-only and not ported.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest
from openrouter import components

from openrouter_agent import from_chat_messages, to_chat_message
from tests._fixtures import function_call_item, make_response, message_item, text_response

TEXT_PARTS = [{"type": "text", "text": "Hello from array"}]


def _call(call_id: str, name: str, arguments: str) -> Dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _item(call_id: str, name: str, arguments: str) -> Dict[str, Any]:
    return {
        "type": "function_call",
        "callId": call_id,
        "id": call_id,
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


@pytest.mark.parametrize("role", ["user", "assistant", "system", "developer"])
def test_converts_message_with_string_content(role: str) -> None:
    assert from_chat_messages([{"role": role, "content": "Hello"}]) == [{"role": role, "content": "Hello"}]


def test_converts_multiple_messages_in_conversation() -> None:
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ]
    assert from_chat_messages(messages) == messages


@pytest.mark.parametrize("key", ["tool_call_id", "toolCallId"])
def test_converts_tool_message_to_function_call_output(key: str) -> None:
    result = from_chat_messages([{"role": "tool", "content": "Sunny and 72F", key: "call_abc123"}])
    assert result == [{"type": "function_call_output", "callId": "call_abc123", "output": "Sunny and 72F"}]


def test_converts_tool_message_with_object_content_by_stringifying() -> None:
    result = from_chat_messages([{"role": "tool", "content": TEXT_PARTS, "tool_call_id": "call_def456"}])
    assert result == [
        {
            "type": "function_call_output",
            "callId": "call_def456",
            "output": '[{"type":"text","text":"Hello from array"}]',
        }
    ]


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_stringifies_array_content(role: str) -> None:
    result = from_chat_messages([{"role": role, "content": TEXT_PARTS}])
    assert result == [{"role": role, "content": '[{"type":"text","text":"Hello from array"}]'}]


def test_stringified_content_keeps_non_ascii_text_like_json_stringify() -> None:
    result = from_chat_messages([{"role": "user", "content": [{"type": "text", "text": "héllo"}]}])
    assert result == [{"role": "user", "content": '[{"type":"text","text":"héllo"}]'}]


def test_handles_null_content_in_assistant_message() -> None:
    assert from_chat_messages([{"role": "assistant", "content": None}]) == [{"role": "assistant", "content": ""}]


def test_handles_empty_string_content() -> None:
    assert from_chat_messages([{"role": "user", "content": ""}]) == [{"role": "user", "content": ""}]


def test_handles_empty_messages_array() -> None:
    assert from_chat_messages([]) == []


# -- Assistant tool calls (upstream issue #11) --------------------------------------


@pytest.mark.parametrize("key", ["tool_calls", "toolCalls"])
def test_emits_a_function_call_item_for_null_content_and_one_tool_call(key: str) -> None:
    result = from_chat_messages(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                key: [_call("call_123", "get_weather", '{"location":"Paris"}')],
            },
            {"role": "tool", "content": "Sunny, 22C", "tool_call_id": "call_123"},
        ]
    )
    assert result == [
        {"role": "user", "content": "What is the weather in Paris?"},
        _item("call_123", "get_weather", '{"location":"Paris"}'),
        {"type": "function_call_output", "callId": "call_123", "output": "Sunny, 22C"},
    ]


def test_emits_both_a_message_and_a_function_call_when_assistant_has_text_and_tool_calls() -> None:
    result = from_chat_messages(
        [
            {
                "role": "assistant",
                "content": "Let me check the weather for you.",
                "tool_calls": [_call("call_456", "get_weather", '{"location":"London"}')],
            }
        ]
    )
    assert result == [
        {"role": "assistant", "content": "Let me check the weather for you."},
        _item("call_456", "get_weather", '{"location":"London"}'),
    ]


def test_emits_one_function_call_item_per_parallel_tool_call() -> None:
    result = from_chat_messages(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    _call("call_a", "get_weather", '{"location":"Paris"}'),
                    _call("call_b", "get_time", '{"tz":"UTC"}'),
                ],
            }
        ]
    )
    assert result == [
        _item("call_a", "get_weather", '{"location":"Paris"}'),
        _item("call_b", "get_time", '{"tz":"UTC"}'),
    ]


def test_does_not_restringify_already_serialized_tool_call_arguments() -> None:
    result = from_chat_messages(
        [{"role": "assistant", "content": None, "tool_calls": [_call("call_raw", "noop", '{"a":1}')]}]
    )
    assert [item["arguments"] for item in result] == ['{"a":1}']


def test_emits_nothing_extra_for_an_empty_tool_calls_array() -> None:
    result = from_chat_messages([{"role": "assistant", "content": "No tools needed.", "tool_calls": []}])
    assert result == [{"role": "assistant", "content": "No tools needed."}]


def test_accepts_generated_sdk_models() -> None:
    messages: List[Any] = [
        components.ChatUserMessage.model_validate({"role": "user", "content": TEXT_PARTS}),
        # `content` is left unset, which the SDK represents with a sentinel rather than None.
        components.ChatAssistantMessage.model_validate(
            {"role": "assistant", "tool_calls": [_call("call_1", "lookup", "{}")]}
        ),
        components.ChatToolMessage(role="tool", content="ok", tool_call_id="call_1"),
        components.ChatAssistantMessage(role="assistant"),
    ]
    result = from_chat_messages(messages)

    assert json.loads(result[0]["content"]) == TEXT_PARTS
    assert result[1:] == [
        _item("call_1", "lookup", "{}"),
        {"type": "function_call_output", "callId": "call_1", "output": "ok"},
        {"role": "assistant", "content": ""},
    ]


# -- to_chat_message ----------------------------------------------------------------


def test_converts_response_with_text_output() -> None:
    result = to_chat_message(text_response("resp_123", "Hello! How can I help you?"))
    assert result == {"role": "assistant", "content": "Hello! How can I help you?"}


def test_combines_multiple_text_parts_into_single_content_string() -> None:
    message = message_item("Part 1. ")
    message["content"].append({"type": "output_text", "text": "Part 2."})
    assert to_chat_message(make_response("resp_456", [message])) == {
        "role": "assistant",
        "content": "Part 1. Part 2.",
    }


def test_returns_null_content_when_message_has_no_text() -> None:
    message = {**message_item(""), "content": []}
    assert to_chat_message(make_response("resp_789", [message])) == {"role": "assistant", "content": None}


def test_throws_when_no_message_found_in_output() -> None:
    response = make_response("resp_err", [function_call_item("call_1", "test_tool")])
    with pytest.raises(ValueError, match="No message found in response output"):
        to_chat_message(response)

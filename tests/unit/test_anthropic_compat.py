"""Port of upstream `src/lib/anthropic-compat.test.ts`."""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from openrouter_agent import from_claude_messages, to_claude_message
from tests._fixtures import function_call_item, make_response, message_item, text_response


def _usage(input_tokens: int, output_tokens: int, cached: int = 0) -> Dict[str, Any]:
    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "totalTokens": input_tokens + output_tokens,
        "inputTokensDetails": {"cachedTokens": cached},
        "outputTokensDetails": {"reasoningTokens": 0},
    }


def _convert(role: str, *blocks: Dict[str, Any]) -> List[Dict[str, Any]]:
    return from_claude_messages([{"role": role, "content": list(blocks)}])


def _text(text: str) -> Dict[str, Any]:
    return {"type": "text", "text": text}


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_converts_message_with_string_content(role: str) -> None:
    assert from_claude_messages([{"role": role, "content": "Hello"}]) == [{"role": role, "content": "Hello"}]


def test_converts_multiple_messages_in_conversation() -> None:
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ]
    assert from_claude_messages(messages) == messages


def test_converts_user_message_with_text_block_array() -> None:
    assert _convert("user", _text("Hello from text block")) == [{"role": "user", "content": "Hello from text block"}]


def test_combines_multiple_text_blocks_into_single_content_string() -> None:
    assert _convert("user", _text("First part. "), _text("Second part.")) == [
        {"role": "user", "content": "First part. Second part."}
    ]


def test_converts_tool_result_with_string_content() -> None:
    result = _convert("user", {"type": "tool_result", "tool_use_id": "tool_123", "content": "Tool execution result"})
    assert result == [{"type": "function_call_output", "callId": "tool_123", "output": "Tool execution result"}]


def test_converts_tool_result_with_text_block_array() -> None:
    result = _convert(
        "user",
        {
            "type": "tool_result",
            "tool_use_id": "tool_456",
            "content": [_text("Result part 1. "), _text("Result part 2.")],
        },
    )
    assert result == [{"type": "function_call_output", "callId": "tool_456", "output": "Result part 1. Result part 2."}]


def test_tool_result_images_become_image_generation_call_items() -> None:
    result = _convert(
        "user",
        {
            "type": "tool_result",
            "tool_use_id": "tool_1",
            "content": [
                _text("see image"),
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}},
            ],
        },
    )
    assert result == [
        {
            "type": "image_generation_call",
            "id": "tool_1-image-0",
            "result": "data:image/png;base64,AAA",
            "status": "completed",
        },
        {"type": "function_call_output", "callId": "tool_1", "output": "see image"},
    ]


def test_handles_mixed_text_and_tool_result_blocks() -> None:
    result = _convert(
        "user",
        _text("Here is some context. "),
        {"type": "tool_result", "tool_use_id": "tool_789", "content": "Tool output"},
        _text("And some more text."),
    )
    assert result == [
        {"type": "function_call_output", "callId": "tool_789", "output": "Tool output"},
        {"role": "user", "content": "Here is some context. And some more text."},
    ]


def test_converts_tool_use_blocks_to_function_call_items() -> None:
    result = _convert(
        "assistant",
        _text("Let me help you with that."),
        {"type": "tool_use", "id": "tool_abc", "name": "get_weather", "input": {"location": "SF"}},
    )
    assert result == [
        {
            "type": "function_call",
            "callId": "tool_abc",
            "name": "get_weather",
            "arguments": '{"location":"SF"}',
            "id": "tool_abc",
            "status": "completed",
        },
        {"role": "assistant", "content": "Let me help you with that."},
    ]


@pytest.mark.parametrize(
    ("role", "source", "url"),
    [
        (
            "user",
            {"type": "base64", "media_type": "image/png", "data": "base64data..."},
            "data:image/png;base64,base64data...",
        ),
        ("assistant", {"type": "url", "url": "https://example.com/image.png"}, "https://example.com/image.png"),
    ],
)
def test_converts_image_blocks_to_structured_content(role: str, source: Dict[str, Any], url: str) -> None:
    result = _convert(role, _text("Look at this image:"), {"type": "image", "source": source})
    # Upstream asserts `imageUrl`. The generated Python SDK validates snake_case `image_url`, and
    # ModelResult._send only renames top-level `callId`, so nested parts are emitted in SDK shape.
    assert result == [
        {
            "role": role,
            "content": [
                {"type": "input_text", "text": "Look at this image:"},
                {"type": "input_image", "image_url": url, "detail": "auto"},
            ],
        }
    ]


def test_handles_empty_inputs() -> None:
    assert from_claude_messages([]) == []
    assert from_claude_messages([{"role": "user", "content": ""}]) == [{"role": "user", "content": ""}]
    assert from_claude_messages([{"role": "user", "content": []}]) == []


# -- to_claude_message --------------------------------------------------------------


def test_converts_response_with_text_output() -> None:
    response = text_response("resp_123", "Hello! How can I help you?", usage=_usage(10, 20), model="openai/gpt-4")
    assert to_claude_message(response) == {
        "id": "resp_123",
        "type": "message",
        "role": "assistant",
        "model": "openai/gpt-4",
        "content": [{"type": "text", "text": "Hello! How can I help you?"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def test_converts_function_call_output_to_tool_use_block() -> None:
    response = make_response(
        "resp_456", [function_call_item("call_abc", "get_weather", '{"location":"San Francisco"}')]
    )
    result = to_claude_message(response)
    assert result["content"] == [
        {"type": "tool_use", "id": "call_abc", "name": "get_weather", "input": {"location": "San Francisco"}}
    ]
    assert result["stop_reason"] == "tool_use"


@pytest.mark.filterwarnings("ignore:Failed to parse tool call arguments:UserWarning")
@pytest.mark.parametrize(("arguments", "expected"), [("", {}), ("{bad", {"_raw_arguments": "{bad"})])
def test_tool_use_input_is_always_an_object(arguments: str, expected: Dict[str, Any]) -> None:
    result = to_claude_message(make_response("r", [function_call_item("call_1", "noop", arguments)]))
    assert result["content"][0]["input"] == expected


def test_converts_reasoning_output_to_thinking_block() -> None:
    reasoning = {
        "type": "reasoning",
        "id": "reason_1",
        "summary": [{"type": "summary_text", "text": "I need to think about this carefully..."}],
    }
    result = to_claude_message(make_response("resp_789", [reasoning, message_item("Here is my answer.")]))
    assert result["content"] == [
        {"type": "thinking", "thinking": "I need to think about this carefully...", "signature": ""},
        {"type": "text", "text": "Here is my answer."},
    ]


@pytest.mark.parametrize("details_key", ["incompleteDetails", "incomplete_details"])
def test_maps_incomplete_with_max_output_tokens_to_max_tokens(details_key: str) -> None:
    response = text_response("resp_2", "Partial...", status="incomplete")
    del response["incompleteDetails"]
    response[details_key] = {"reason": "max_output_tokens"}
    assert to_claude_message(response)["stop_reason"] == "max_tokens"


def test_maps_other_incomplete_reasons_to_end_turn() -> None:
    response = text_response("r", "x", status="incomplete", incompleteDetails={"reason": "content_filter"})
    assert to_claude_message(response)["stop_reason"] == "end_turn"


def test_maps_usage_with_cached_tokens() -> None:
    result = to_claude_message(text_response("resp_1", "OK", usage=_usage(100, 50, cached=80)))
    assert result["usage"] == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_creation_input_tokens": 80,
        "cache_read_input_tokens": 0,
    }

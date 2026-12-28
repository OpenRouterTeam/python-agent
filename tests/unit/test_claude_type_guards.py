"""Port of upstream `claude-type-guards.test.ts`."""

from __future__ import annotations

from typing import Any

import pytest

from openrouter_agent import is_claude_style_messages

TOOL_RESULT = {"type": "tool_result", "tool_use_id": "x", "content": "ok"}
TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "x", "input": {}}
IMAGE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc"}}


@pytest.mark.parametrize("value", ["hello", None, 42, {"role": "user"}, []])
def test_returns_false_for_non_list_or_empty_input(value: Any) -> None:
    assert is_claude_style_messages(value) is False


@pytest.mark.parametrize(("role", "block"), [("user", TOOL_RESULT), ("user", IMAGE), ("assistant", TOOL_USE)])
def test_detects_claude_specific_blocks(role: str, block: Any) -> None:
    assert is_claude_style_messages([{"role": role, "content": [block]}]) is True


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image"},
        {"type": "image", "source": "base64"},
        {"type": "tool_use", "id": 123},
        {"type": "text", "text": "hello"},
        "just-a-string",
        None,
        42,
    ],
)
def test_rejects_blocks_that_are_not_claude_specific(block: Any) -> None:
    assert is_claude_style_messages([{"role": "user", "content": [block]}]) is False


def test_returns_false_for_plain_string_content() -> None:
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi there"}]
    assert is_claude_style_messages(messages) is False


@pytest.mark.parametrize("role", ["system", "developer", "tool"])
def test_returns_false_when_a_message_has_a_non_claude_role(role: str) -> None:
    assert is_claude_style_messages([{"role": role, "content": [TOOL_RESULT]}]) is False
    assert (
        is_claude_style_messages([{"role": role, "content": "x"}, {"role": "user", "content": [TOOL_RESULT]}]) is False
    )


def test_skips_non_record_entries_and_messages_without_a_role() -> None:
    no_role = {"content": [TOOL_RESULT]}
    assert is_claude_style_messages(["not-a-message", no_role]) is False
    assert is_claude_style_messages(["not-a-message", no_role, {"role": "user", "content": [TOOL_RESULT]}]) is True


def test_skips_messages_that_carry_a_top_level_type() -> None:
    assert is_claude_style_messages([{"role": "user", "type": "message", "content": [TOOL_RESULT]}]) is False


def test_detects_claude_blocks_in_later_messages() -> None:
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": [TOOL_USE]}]
    assert is_claude_style_messages(messages) is True

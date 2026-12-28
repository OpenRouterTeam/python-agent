"""Port of upstream `turn-context.test.ts`, plus the input-item helpers upstream leaves untested."""

from __future__ import annotations

from typing import Any

import pytest
from openrouter import components

from openrouter_agent.turn_context import (
    build_turn_context,
    is_input_item,
    normalize_input_to_array,
    output_to_input_items,
)
from tests._fixtures import function_call_item, message_item


def test_builds_a_minimal_context_with_only_number_of_turns() -> None:
    assert build_turn_context(number_of_turns=0) == {"number_of_turns": 0}


def test_includes_the_tool_call_when_provided() -> None:
    tool_call = function_call_item("call_1", "search")
    context = build_turn_context(number_of_turns=2, tool_call=tool_call)
    assert context == {"number_of_turns": 2, "tool_call": tool_call}
    assert context["tool_call"] is tool_call


def test_includes_the_turn_request_when_provided() -> None:
    request = {"model": "openai/gpt-4", "input": []}
    context = build_turn_context(number_of_turns=1, turn_request=request)
    assert context == {"number_of_turns": 1, "turn_request": request}
    assert context["turn_request"] is request


def test_includes_both_tool_call_and_turn_request() -> None:
    tool_call = function_call_item("call_2", "browse")
    request = {"model": "openai/gpt-4"}
    assert build_turn_context(3, tool_call, request) == {
        "number_of_turns": 3,
        "tool_call": tool_call,
        "turn_request": request,
    }


def test_includes_check_call_fields_even_when_no_events_were_yielded() -> None:
    task = object()
    assert build_turn_context(1, tool_call_status="running", accumulated_yielded_events=[], task=task) == {
        "number_of_turns": 1,
        "tool_call_status": "running",
        "accumulated_yielded_events": [],
        "task": task,
    }


@pytest.mark.parametrize("text", ["Hello!", ""])
def test_converts_string_input_to_a_single_user_message(text: str) -> None:
    assert normalize_input_to_array(text) == [{"role": "user", "content": text}]


def test_passes_array_input_through_unchanged() -> None:
    items = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert normalize_input_to_array(items) is items


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"type": "function_call"}, True),
        ({"role": "user"}, True),
        (components.InputText(type="input_text", text="x"), True),
        ({"type": 1}, False),
        ({}, False),
        ("message", False),
        (None, False),
    ],
)
def test_is_input_item(value: Any, expected: bool) -> None:
    assert is_input_item(value) is expected


def test_output_to_input_items_keeps_only_input_shaped_values() -> None:
    message = message_item("hi")
    assert output_to_input_items([message, None, "text", {"id": "x"}]) == [message]
    assert output_to_input_items(message) == [message]
    assert output_to_input_items(None) == []

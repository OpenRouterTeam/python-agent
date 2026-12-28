"""Port of upstream `conversation-state.test.ts`."""

from __future__ import annotations

from typing import Any, List

import pytest
from pydantic import BaseModel

from openrouter_agent import append_to_messages, create_initial_state, partition_tool_calls, tool, update_state
from openrouter_agent.conversation_state import (
    create_rejected_result,
    create_unsent_result,
    generate_conversation_id,
    tool_requires_approval,
    unsent_results_to_api_format,
)
from openrouter_agent.tool_types import ParsedToolCall, has_approval_required_tools, tool_has_approval_configured

CONTEXT = {"number_of_turns": 1}


class Empty(BaseModel):
    pass


class Danger(BaseModel):
    dangerous: bool


class Value(BaseModel):
    value: int


def _tool(name: str, schema: Any = Empty, **options: Any) -> Any:
    return tool(name=name, input_schema=schema, execute=lambda params, ctx: {}, **options)


GATED = _tool("gated", require_approval=True)
SAFE = _tool("safe")
CONDITIONAL = _tool("conditional", Danger, require_approval=lambda params, ctx: params["dangerous"] is True)
EXPLICITLY_SAFE = _tool("explicitly_safe", require_approval=False)


def _call(name: str, arguments: Any = None, id: str = "1") -> ParsedToolCall:
    return ParsedToolCall(id, name, arguments if arguments is not None else {})


# -- ids and state ---------------------------------------------------------------


def test_generates_unique_prefixed_ids() -> None:
    first, second = generate_conversation_id(), generate_conversation_id()
    assert first.startswith("conv_")
    assert second.startswith("conv_")
    assert first != second


def test_creates_state_with_defaults() -> None:
    state = create_initial_state()
    assert state.id.startswith("conv_")
    assert state.messages == []
    assert state.status == "in_progress"
    assert state.created_at == state.updated_at > 0


def test_uses_a_custom_id() -> None:
    assert create_initial_state("custom-id").id == "custom-id"


def test_update_state_changes_status_and_timestamp() -> None:
    initial = create_initial_state()
    updated = update_state(initial, {"status": "complete"})
    assert updated.status == "complete"
    assert updated.updated_at >= initial.updated_at
    assert updated.id == initial.id


def test_update_state_preserves_other_fields() -> None:
    initial = create_initial_state("test-id")
    updated = update_state(initial, {"status": "awaiting_approval"})
    assert (updated.id, updated.messages, updated.created_at) == ("test-id", [], initial.created_at)


# -- unsent results --------------------------------------------------------------


def test_creates_an_unsent_result() -> None:
    result = create_unsent_result("call-1", "test_tool", {"data": "test"})
    assert (result.call_id, result.name, result.output) == ("call-1", "test_tool", {"data": "test"})
    assert result.error is None


def test_creates_an_unsent_result_with_null_output() -> None:
    result = create_unsent_result("call-1", "test_tool", None)
    assert (result.call_id, result.output) == ("call-1", None)


def test_creates_a_rejected_result_with_the_default_message() -> None:
    result = create_rejected_result("call-1", "test_tool")
    assert (result.call_id, result.output) == ("call-1", None)
    assert result.error == "Tool call rejected by user"


def test_creates_a_rejected_result_with_a_reason() -> None:
    assert create_rejected_result("call-1", "test_tool", "Not allowed").error == "Not allowed"


# -- tool_requires_approval ------------------------------------------------------


@pytest.mark.parametrize(("name", "expected"), [("gated", True), ("safe", False), ("unknown_tool", False)])
async def test_uses_the_tools_own_setting(name: str, expected: bool) -> None:
    assert await tool_requires_approval(_call(name), [GATED, SAFE], CONTEXT) is expected


async def test_call_level_check_can_require_approval() -> None:
    assert await tool_requires_approval(_call("safe"), [SAFE], CONTEXT, lambda call, ctx: True) is True


async def test_call_level_check_overrides_the_tool() -> None:
    assert await tool_requires_approval(_call("gated"), [GATED], CONTEXT, lambda call, ctx: False) is False


async def test_supports_an_async_call_level_check() -> None:
    async def check(call: Any, ctx: Any) -> bool:
        return ctx["number_of_turns"] > 0

    assert await tool_requires_approval(_call("safe"), [SAFE], CONTEXT, check) is True
    assert await tool_requires_approval(_call("safe"), [SAFE], {"number_of_turns": 0}, check) is False


async def test_supports_function_based_approval() -> None:
    assert await tool_requires_approval(_call("conditional", {"dangerous": False}), [CONDITIONAL], CONTEXT) is False
    assert await tool_requires_approval(_call("conditional", {"dangerous": True}), [CONDITIONAL], CONTEXT) is True


async def test_supports_async_function_based_approval() -> None:
    async def check(params: Any, ctx: Any) -> bool:
        return params["value"] > 100 or ctx["number_of_turns"] > 1

    gated = _tool("async_conditional", Value, require_approval=check)
    low, high = _call("async_conditional", {"value": 50}), _call("async_conditional", {"value": 150})
    assert await tool_requires_approval(low, [gated], {"number_of_turns": 1}) is False
    assert await tool_requires_approval(high, [gated], {"number_of_turns": 1}) is True
    assert await tool_requires_approval(low, [gated], {"number_of_turns": 2}) is True


async def test_passes_context_to_function_based_approval() -> None:
    received: List[Any] = []

    def check(params: Any, ctx: Any) -> bool:
        received.append(ctx)
        return ctx["number_of_turns"] > 2

    gated = _tool("context_checker", require_approval=check)
    for turns in (1, 3):
        await tool_requires_approval(_call("context_checker"), [gated], {"number_of_turns": turns})
    assert received == [{"number_of_turns": 1}, {"number_of_turns": 3}]


# -- partition_tool_calls --------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "gated", "auto"),
    [(["gated", "safe"], ["gated"], ["safe"]), (["gated"], ["gated"], []), (["safe"], [], ["safe"]), ([], [], [])],
)
async def test_partitions_tool_calls(names: List[str], gated: List[str], auto: List[str]) -> None:
    calls = [_call(name, id=str(index)) for index, name in enumerate(names)]
    split = await partition_tool_calls(calls, [GATED, SAFE], CONTEXT)
    assert [call.name for call in split["requires_approval"]] == gated
    assert [call.name for call in split["auto_execute"]] == auto


# -- append_to_messages ----------------------------------------------------------


def test_appends_to_empty_messages() -> None:
    message = {"role": "user", "content": "Hello"}
    assert append_to_messages([], [message]) == [message]


def test_appends_to_existing_messages() -> None:
    existing = [{"role": "user", "content": "Hello"}]
    reply = {"role": "assistant", "content": "Hi there!"}
    assert append_to_messages(existing, [reply]) == [{"role": "user", "content": "Hello"}, reply]
    assert existing == [{"role": "user", "content": "Hello"}]


def test_appends_to_string_input() -> None:
    reply = {"role": "assistant", "content": "4"}
    assert append_to_messages("What is 2+2?", [reply]) == [{"role": "user", "content": "What is 2+2?"}, reply]


# -- unsent_results_to_api_format ------------------------------------------------


def _formatted_output(output: Any) -> Any:
    (item,) = unsent_results_to_api_format([create_unsent_result("call-1", "test_tool", output)])
    # Internal items keep camelCase `callId`; `ModelResult._send` converts it for the request.
    assert (item["type"], item["callId"]) == ("function_call_output", "call-1")
    return item["output"]


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ({"data": "test"}, '{"data":"test"}'),
        (["item1", "item2"], '["item1","item2"]'),
        ([], "[]"),
        ([{"type": "unknown_type", "data": "test"}], '[{"type":"unknown_type","data":"test"}]'),
    ],
)
def test_stringifies_ordinary_outputs(output: Any, expected: str) -> None:
    assert _formatted_output(output) == expected


def test_stringifies_errors() -> None:
    (item,) = unsent_results_to_api_format([create_rejected_result("call-1", "test_tool", "Something went wrong")])
    assert item["output"] == '{"error":"Something went wrong"}'


TEXT_BLOCK = {"type": "input_text", "text": "Generated image:"}
IMAGE_BLOCK = {"type": "input_image", "detail": "auto", "imageUrl": "data:image/png;base64,abc123"}


@pytest.mark.parametrize("content", [[TEXT_BLOCK], [IMAGE_BLOCK], [TEXT_BLOCK, IMAGE_BLOCK]])
def test_passes_content_arrays_through(content: List[Any]) -> None:
    assert _formatted_output(content) == content


def test_generates_item_ids_from_call_ids() -> None:
    formatted = unsent_results_to_api_format(
        [create_unsent_result("abc-123", "tool1", "result1"), create_unsent_result("def-456", "tool2", "result2")]
    )
    assert [item["id"] for item in formatted] == ["output_abc-123", "output_def-456"]


# -- approval detection ----------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "expected"), [(GATED, True), (CONDITIONAL, True), (SAFE, False), (EXPLICITLY_SAFE, False)]
)
def test_detects_configured_approval(candidate: Any, expected: bool) -> None:
    assert tool_has_approval_configured(candidate) is expected


@pytest.mark.parametrize(
    ("tools", "expected"),
    [([SAFE, GATED], True), ([CONDITIONAL], True), ([SAFE, EXPLICITLY_SAFE], False), ([], False)],
)
def test_detects_approval_in_a_tool_list(tools: List[Any], expected: bool) -> None:
    assert has_approval_required_tools(tools) is expected

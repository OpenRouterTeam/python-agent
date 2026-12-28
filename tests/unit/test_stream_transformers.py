"""Completion extraction and status gating added to upstream `lib/stream-transformers.ts`."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Dict, List

import pytest

from openrouter_agent.reusable_stream import ReusableReadableStream
from openrouter_agent.stream_transformers import (
    consume_stream_for_completion,
    extract_completion_from_buffer,
    extract_tool_calls_from_response,
    response_has_tool_calls,
    try_extract_completion_from_buffer,
)
from openrouter_agent.tool_types import ParsedToolCall
from tests._fixtures import function_call_item, make_response, text_response, tool_call_response

DELTA = {"type": "response.output_text.delta", "delta": "x"}
FAILED = {
    "type": "response.failed",
    "response": make_response("r", [], status="failed", error={"code": "server_error", "message": "boom"}),
}


async def _events(*events: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    for event in events:
        yield event


async def _never_closing(*events: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    for event in events:
        yield event
    await asyncio.Event().wait()


async def _buffered(*events: Dict[str, Any]) -> ReusableReadableStream:
    stream = ReusableReadableStream(_events(*events))
    async for _ in stream.create_consumer():
        pass
    return stream


@pytest.mark.parametrize("kind", ["completed", "incomplete"])
async def test_completion_is_read_from_the_terminal_event(kind: str) -> None:
    response = text_response("r", "hi", status=kind)
    stream = await _buffered(DELTA, {"type": f"response.{kind}", "response": response})

    assert extract_completion_from_buffer(stream) is response
    assert try_extract_completion_from_buffer(stream) is response
    assert await consume_stream_for_completion(stream) is response


async def test_failed_response_raises_with_its_error() -> None:
    stream = await _buffered(DELTA, FAILED)

    with pytest.raises(RuntimeError, match='Response failed: {"code":"server_error","message":"boom"}'):
        extract_completion_from_buffer(stream)
    with pytest.raises(RuntimeError, match="Response failed: "):
        await consume_stream_for_completion(stream)
    assert try_extract_completion_from_buffer(stream) is None


async def test_missing_terminal_event_raises() -> None:
    stream = await _buffered(DELTA)

    with pytest.raises(RuntimeError, match="Stream ended without completion event"):
        extract_completion_from_buffer(stream)
    with pytest.raises(RuntimeError, match="Stream ended without completion event"):
        await consume_stream_for_completion(stream)
    assert try_extract_completion_from_buffer(stream) is None


async def test_completion_does_not_wait_for_the_source_to_close() -> None:
    response = text_response("r", "hi")
    stream = ReusableReadableStream(_never_closing({"type": "response.completed", "response": response}))

    assert await consume_stream_for_completion(stream) is response
    assert stream.is_complete is False
    assert try_extract_completion_from_buffer(stream) is response
    await stream.cancel()


@pytest.mark.parametrize("status", ["incomplete", "failed", "cancelled", "in_progress", "queued", None])
def test_non_completed_responses_yield_no_tool_calls(status: Any) -> None:
    response = tool_call_response("r", status=status)
    assert extract_tool_calls_from_response(response) == []
    assert response_has_tool_calls(response) is False


@pytest.mark.filterwarnings("ignore:Failed to parse tool call arguments:UserWarning")
def test_completed_response_tool_call_arguments_are_parsed() -> None:
    items: List[Dict[str, Any]] = [
        function_call_item("a", "t", '{"x":1}'),
        function_call_item("b", "t", ""),
        function_call_item("c", "t", "{bad"),
    ]
    response = make_response("r", items)
    assert response_has_tool_calls(response) is True
    assert extract_tool_calls_from_response(response) == [
        ParsedToolCall("a", "t", {"x": 1}),
        ParsedToolCall("b", "t", {}),
        ParsedToolCall("c", "t", "{bad"),
    ]


def test_completed_response_without_function_calls_has_no_tool_calls() -> None:
    assert response_has_tool_calls(text_response("r", "hi")) is False

"""Port of upstream `build-tool-call-stream.test.ts`, plus the item-done fallback."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

from openrouter_agent.reusable_stream import ReusableReadableStream
from openrouter_agent.stream_transformers import build_tool_call_stream
from openrouter_agent.tool_types import ParsedToolCall
from tests._fixtures import make_response


def _added(call_id: str, name: str, item_id: Optional[str]) -> Dict[str, Any]:
    item = {"type": "function_call", "callId": call_id, "name": name, "arguments": "", "status": "in_progress"}
    if item_id is not None:
        item["id"] = item_id
    return {"type": "response.output_item.added", "outputIndex": 0, "item": item, "sequenceNumber": 0}


def _delta(delta: str, item_id: str) -> Dict[str, Any]:
    return {"type": "response.function_call_arguments.delta", "itemId": item_id, "delta": delta}


def _done(arguments: str, name: str, item_id: str) -> Dict[str, Any]:
    return {
        "type": "response.function_call_arguments.done",
        "itemId": item_id,
        "name": name,
        "arguments": arguments,
    }


def _item_done(call_id: str, name: str, item_id: str, arguments: str) -> Dict[str, Any]:
    item = {**_added(call_id, name, item_id)["item"], "arguments": arguments, "status": "completed"}
    return {"type": "response.output_item.done", "outputIndex": 0, "item": item}


async def _calls(*events: Dict[str, Any]) -> List[ParsedToolCall]:
    async def source() -> AsyncIterator[Dict[str, Any]]:
        for event in events:
            yield event
        yield {"type": "response.completed", "response": make_response("resp_1", [])}

    stream = ReusableReadableStream(source())
    return [call async for call in build_tool_call_stream(stream.create_consumer())]


async def test_matches_deltas_by_item_id_and_reports_the_call_id() -> None:
    calls = await _calls(
        _added("call_abc", "get_weather", "item_1"),
        _delta('{"location":', "item_1"),
        _delta('"NYC"}', "item_1"),
        _done('{"location":"NYC"}', "get_weather", "item_1"),
    )
    assert calls == [ParsedToolCall("call_abc", "get_weather", {"location": "NYC"})]


async def test_handles_multiple_tool_calls_with_different_mappings() -> None:
    calls = await _calls(
        _added("call_weather", "get_weather", "item_100"),
        _added("call_time", "get_time", "item_200"),
        _delta('{"location":"NYC"}', "item_100"),
        _done('{"location":"NYC"}', "get_weather", "item_100"),
        _delta('{"tz":"EST"}', "item_200"),
        _done('{"tz":"EST"}', "get_time", "item_200"),
    )
    assert calls == [
        ParsedToolCall("call_weather", "get_weather", {"location": "NYC"}),
        ParsedToolCall("call_time", "get_time", {"tz": "EST"}),
    ]


async def test_works_when_item_id_equals_call_id() -> None:
    calls = await _calls(
        _added("call_same", "search", "call_same"),
        _delta('{"q":"test"}', "call_same"),
        _done('{"q":"test"}', "search", "call_same"),
    )
    assert calls == [ParsedToolCall("call_same", "search", {"q": "test"})]


async def test_falls_back_to_call_id_when_item_id_is_absent() -> None:
    calls = await _calls(
        _added("call_fallback", "lookup", None),
        _delta('{"key":"val"}', "call_fallback"),
        _done('{"key":"val"}', "lookup", "call_fallback"),
    )
    assert calls == [ParsedToolCall("call_fallback", "lookup", {"key": "val"})]


async def test_item_done_yields_a_call_that_had_no_arguments_done_event() -> None:
    calls = await _calls(_added("call_1", "ping", "item_1"), _item_done("call_1", "ping", "item_1", ""))
    assert calls == [ParsedToolCall("call_1", "ping", {})]


async def test_a_call_with_both_done_events_is_yielded_once() -> None:
    calls = await _calls(
        _added("call_1", "ping", "item_1"),
        _done("{}", "ping", "item_1"),
        _item_done("call_1", "ping", "item_1", "{}"),
    )
    assert calls == [ParsedToolCall("call_1", "ping", {})]

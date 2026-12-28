"""`get_items_stream` / `get_new_messages_stream` snapshots and item-type scope
(upstream `itemsStreamHandlers`, `buildMessageStreamCore`, `computeItemStreamScope`)."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List

import pytest

from openrouter_agent import call_model, server_tool, tool
from tests._fixtures import QueuedClient, function_call_item, make_response, message_item


async def _stream(events: List[Dict[str, Any]]) -> AsyncIterator[Dict[str, Any]]:
    for event in events:
        yield event


def _streamed(response_id: str, *turn: Dict[str, Any]) -> Any:
    """A response streamed as item events. Each `turn` entry is `{"item": ..., "deltas": [...]}`."""
    events: List[Dict[str, Any]] = []
    kinds = {
        "message": "response.output_text.delta",
        "function_call": "response.function_call_arguments.delta",
        "reasoning": "response.reasoning_text.delta",
    }
    for entry in turn:
        item = entry["item"]
        events.append({"type": "response.output_item.added", "item": item})
        for delta in entry.get("deltas", []):
            events.append({"type": kinds[item["type"]], "itemId": item["id"], "delta": delta})
        events.append({"type": "response.output_item.done", "item": item})
    response = make_response(response_id, [entry["item"] for entry in turn])
    return _stream([*events, {"type": "response.completed", "response": response}])


MESSAGE = message_item("Hello", item_id="m1")
CALL = function_call_item("c1", "echo", '{"a":1}')
REASONING = {"type": "reasoning", "id": "rs1", "summary": [{"type": "summary_text", "text": "hm"}]}
SEARCH = {"type": "web_search_call", "id": "ws1", "status": "completed"}
DATETIME = {"type": "openrouter:datetime", "id": "dt1", "status": "completed"}
FINAL = message_item("Done", item_id="m2")
echo = tool(name="echo", input_schema=dict, execute=lambda params, ctx: {"ok": True})


def _two_turns() -> QueuedClient:
    first = _streamed(
        "r1",
        {"item": REASONING, "deltas": ["h", "m"]},
        {"item": MESSAGE, "deltas": ["Hel", "lo"]},
        {"item": CALL, "deltas": ['{"a"', ":1}"]},
    )
    return QueuedClient([first, _streamed("r2", {"item": FINAL, "deltas": ["Done"]})])


def _text(item: Dict[str, Any]) -> str:
    return "".join(part["text"] for part in item["content"])


async def test_items_are_cumulative_across_turns_with_stable_ids() -> None:
    result = call_model(_two_turns(), {"model": "m", "input": "hi", "tools": [echo]})
    items = [item async for item in result.get_items_stream()]

    reasoning = [item for item in items if item["type"] == "reasoning"]
    assert [[part["text"] for part in item["summary"]] for item in reasoning] == [[], ["h"], ["hm"], ["hm"]]
    messages = [(item["id"], item["status"], _text(item)) for item in items if item["type"] == "message"]
    assert messages == [
        ("m1", "in_progress", ""),
        ("m1", "in_progress", "Hel"),
        ("m1", "in_progress", "Hello"),
        ("m1", "completed", "Hello"),
        ("m2", "in_progress", ""),
        ("m2", "in_progress", "Done"),
        ("m2", "completed", "Done"),
    ]
    calls = [(item["callId"], item["arguments"]) for item in items if item["type"] == "function_call"]
    assert calls == [("c1", ""), ("c1", '{"a"'), ("c1", '{"a":1}'), ("c1", '{"a":1}')]
    outputs = [index for index, item in enumerate(items) if item["type"] == "function_call_output"]
    assert len(outputs) == 1
    assert items[outputs[0] - 1] == CALL
    assert items[outputs[0] + 1]["id"] == "m2"


async def test_new_messages_are_cumulative_for_the_first_response_then_final() -> None:
    result = call_model(_two_turns(), {"model": "m", "input": "hi", "tools": [echo]})
    items = [item async for item in result.get_new_messages_stream()]

    assert [item["type"] for item in items] == [*["message"] * 3, "function_call", "function_call_output", "message"]
    assert [_text(item) for item in items if item["type"] == "message"] == ["Hel", "Hello", "Hello", "Done"]


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        ([], ["web_search_call", "openrouter:datetime", "message"]),
        ([server_tool({"type": "web_search_2025_08_26"})], ["web_search_call", "message"]),
        ([server_tool({"type": "openrouter:datetime"})], ["openrouter:datetime", "message"]),
        ([server_tool({"type": "openrouter:brand_new"})], ["web_search_call", "openrouter:datetime", "message"]),
        ([echo], ["message"]),
    ],
)
async def test_items_are_limited_to_types_the_tools_can_produce(tools: List[Any], expected: List[str]) -> None:
    client = QueuedClient([make_response("r1", [SEARCH, DATETIME, MESSAGE])])
    result = call_model(client, {"model": "m", "input": "hi", "tools": tools})
    assert [item["type"] async for item in result.get_items_stream()] == expected

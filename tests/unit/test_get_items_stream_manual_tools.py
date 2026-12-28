"""`get_items_stream` yields a manual tool call once, not once per source.

Mirrors upstream `tests/unit/get-items-stream-manual-tools.test.ts`.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict

from openrouter_agent import call_model, tool
from tests._fixtures import QueuedClient, function_call_item, make_response

NAME = "submit_report"
ARGS = '{"summary":"Tokyo weather is sunny"}'


async def _events() -> AsyncIterator[Dict[str, Any]]:
    item = function_call_item("call_test_1", NAME, ARGS)
    yield {
        "type": "response.output_item.added",
        "outputIndex": 0,
        "item": {**item, "arguments": "", "status": "in_progress"},
    }
    for delta in ('{"summary":', '"Tokyo weather is sunny"}'):
        yield {"type": "response.function_call_arguments.delta", "itemId": item["id"], "delta": delta}
    yield {"type": "response.function_call_arguments.done", "itemId": item["id"], "name": NAME, "arguments": ARGS}
    yield {"type": "response.output_item.done", "outputIndex": 0, "item": item}
    yield {"type": "response.completed", "response": make_response("resp_test_1", [item])}


async def test_does_not_yield_duplicate_function_call_items_when_only_manual_tools_are_present() -> None:
    manual = tool(name=NAME, input_schema=dict, output_schema=dict, execute=False)
    client = QueuedClient([_events()])
    result = call_model(client, {"model": "test-model", "input": "test", "tools": [manual]})

    items = [item async for item in result.get_items_stream()]

    completed = [i for i in items if i["type"] == "function_call" and i["status"] == "completed"]
    assert completed == [function_call_item("call_test_1", NAME, ARGS)]
    assert len(client.requests) == 1

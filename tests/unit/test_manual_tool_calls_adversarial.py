"""Manual tool calls in the item streams: yielded once, in order, and only when manual.

Mirrors upstream `tests/unit/manual-tool-calls-adversarial.test.ts`. Upstream injects
rounds and a final response into private fields; here `call_model` produces them.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional

import pytest

from openrouter_agent import call_model, tool
from tests._fixtures import QueuedClient, function_call_item, make_response, message_item, text_response


def _manual(name: str) -> Any:
    return tool(name=name, input_schema=dict, output_schema=dict, execute=False)


def _auto(name: str) -> Any:
    return tool(name=name, input_schema=dict, output_schema=dict, execute=lambda _params, _ctx: {"ok": True})


async def _new_messages(client: QueuedClient, tools: Optional[List[Any]]) -> List[Any]:
    result = call_model(client, {"model": "test-model", "input": "test", "tools": tools})
    return [item async for item in result.get_new_messages_stream()]


def _call_names(items: List[Any]) -> List[str]:
    return [item["name"] for item in items if item["type"] == "function_call"]


def _call_events(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"type": "response.output_item.added", "item": {**item, "arguments": "", "status": "in_progress"}},
        {"type": "response.function_call_arguments.delta", "itemId": item["id"], "delta": item["arguments"]},
        {
            "type": "response.function_call_arguments.done",
            "itemId": item["id"],
            "name": item["name"],
            "arguments": item["arguments"],
        },
        {"type": "response.output_item.done", "item": item},
    ]


async def _stream(output: List[Dict[str, Any]]) -> AsyncIterator[Dict[str, Any]]:
    for item in output:
        for event in _call_events(item):
            yield event
    yield {"type": "response.completed", "response": make_response("resp_stream", output)}


async def test_manual_call_of_an_executed_mixed_round_is_not_yielded_twice() -> None:
    # The manual call is both in the executed round's response and in the final response.
    client = QueuedClient(
        [
            make_response(
                "r1",
                [
                    function_call_item("call_a1", "fetch_data", '{"data":"y"}'),
                    function_call_item("call_m1", "submit", '{"data":"x"}'),
                ],
            )
        ]
    )

    items = await _new_messages(client, [_auto("fetch_data"), _manual("submit")])

    assert _call_names(items).count("submit") == 1
    assert [item["callId"] for item in items if item["type"] == "function_call_output"] == ["call_a1"]
    assert len(client.requests) == 1


async def test_yields_manual_call_from_final_response_when_no_round_executed() -> None:
    item = function_call_item("call_m1", "submit", '{"data":"x"}')

    assert await _new_messages(QueuedClient([make_response("r1", [item])]), [_manual("submit")]) == [item]


async def test_yields_every_manual_call_of_one_response_in_order() -> None:
    names = ["tool_a", "tool_b", "tool_c"]
    output = [function_call_item(f"call_{name}", name, '{"data":"x"}') for name in names]

    items = await _new_messages(QueuedClient([make_response("r1", output)]), [_manual(name) for name in names])

    assert items == output


async def test_does_not_yield_a_call_to_an_unknown_tool() -> None:
    client = QueuedClient([make_response("r1", [function_call_item("call_u1", "nonexistent_tool", '{"data":"x"}')])])

    assert await _new_messages(client, [_manual("real_tool")]) == []


async def test_auto_executed_call_is_yielded_once_by_its_round() -> None:
    call = function_call_item("call_a1", "auto_fetch", '{"data":"x"}')
    client = QueuedClient([make_response("r1", [call]), text_response("r2", "done")])

    items = await _new_messages(client, [_auto("auto_fetch")])

    # The round's function_call precedes its output (upstream model-result.ts:7541-7556).
    assert [item["type"] for item in items] == ["function_call", "function_call_output", "message"]
    assert _call_names(items) == ["auto_fetch"]


async def test_stream_that_completes_with_empty_output_yields_nothing() -> None:
    # Upstream's test bypasses the run, so it only checks that the getter yields nothing.
    # A real run also reports the empty response, upstream (model-result.ts:6692) and here.
    result = call_model(
        QueuedClient([_stream([])]), {"model": "test-model", "input": "test", "tools": [_manual("submit")]}
    )
    items: List[Any] = []

    with pytest.raises(ValueError, match="Invalid final response: empty or invalid output"):
        async for item in result.get_new_messages_stream():
            items.append(item)

    assert items == []


async def test_empty_final_response_after_a_round_yields_no_extra_items() -> None:
    call = function_call_item("call_a1", "fetch_data", '{"data":"y"}')
    # An empty final turn is retried once, then accepted.
    client = QueuedClient([make_response("r1", [call]), make_response("r2", []), make_response("r3", [])])

    items = await _new_messages(client, [_auto("fetch_data"), _manual("submit")])

    assert [item["callId"] for item in items if item["type"] == "function_call_output"] == ["call_a1"]
    assert "submit" not in _call_names(items)
    assert [item for item in items if item["type"] == "message"] == []
    assert len(client.requests) == 3


async def test_other_items_beside_a_manual_call_do_not_add_function_calls() -> None:
    client = QueuedClient(
        [
            make_response(
                "r1",
                [message_item("Here is your result"), function_call_item("call_m1", "submit", '{"data":"x"}')],
            )
        ]
    )

    items = await _new_messages(client, [_manual("submit")])

    assert _call_names(items) == ["submit"]


async def test_items_stream_yields_each_streamed_manual_call_once_with_its_arguments() -> None:
    """Covers upstream's single-call and two-call `getItemsStream` cases."""
    calls = [
        function_call_item("call_1", "tool_a", '{"data":"a"}'),
        function_call_item("call_2", "tool_b", '{"data":"b"}'),
    ]
    for output in (calls[:1], calls):
        result = call_model(
            QueuedClient([_stream(output)]),
            {"model": "test-model", "input": "test", "tools": [_manual("tool_a"), _manual("tool_b")]},
        )
        items = [item async for item in result.get_items_stream()]
        assert [i for i in items if i["type"] == "function_call" and i["status"] == "completed"] == output


async def test_yields_manual_call_with_an_empty_arguments_string() -> None:
    client = QueuedClient([make_response("r1", [function_call_item("call_1", "no_args_tool", "")])])

    items = await _new_messages(client, [_manual("no_args_tool")])

    assert [(item["name"], item["arguments"]) for item in items] == [("no_args_tool", "")]


async def test_yields_manual_call_whose_item_status_is_in_progress() -> None:
    item = {**function_call_item("call_1", "submit", '{"data":"x"}'), "status": "in_progress"}

    items = await _new_messages(QueuedClient([make_response("r1", [item])]), [_manual("submit")])

    assert items == [item]


async def test_yields_no_call_when_no_tools_are_configured() -> None:
    client = QueuedClient([make_response("r1", [function_call_item("call_1", "ghost_tool", '{"data":"x"}')])])

    assert await _new_messages(client, []) == []


async def test_manual_call_is_yielded_before_the_final_message() -> None:
    client = QueuedClient(
        [
            make_response("r1", [function_call_item("call_a1", "fetch_data", '{"data":"y"}')]),
            make_response("r2", [function_call_item("call_m1", "submit", '{"data":"x"}'), message_item("Done!")]),
        ]
    )

    items = await _new_messages(client, [_auto("fetch_data"), _manual("submit")])

    kinds = [item.get("name", item["type"]) for item in items]
    assert kinds.count("submit") == 1
    assert kinds.count("message") == 1
    assert kinds.index("function_call_output") < kinds.index("submit") < kinds.index("message")

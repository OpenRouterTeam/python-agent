"""Port of upstream `hooks-post-model-call.test.ts`."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Tuple

import pytest

from openrouter_agent import HookEntry, HooksManager, call_model, tool
from tests._fixtures import QueuedClient, message_item, text_response, tool_call_response, usage_block

echo_tool = tool(name="echo", input_schema=dict, output_schema=dict, execute=lambda params, ctx: {"ok": True})


def full_usage(**overrides: Any) -> Dict[str, Any]:
    return usage_block(
        **{
            "input_tokens_details": {"cached_tokens": 25},
            "output_tokens_details": {"reasoning_tokens": 10},
            **overrides,
        }
    )


def collect_hooks() -> Tuple[HooksManager, List[Dict[str, Any]], List[Dict[str, Any]]]:
    hooks = HooksManager()
    calls: List[Dict[str, Any]] = []
    ends: List[Dict[str, Any]] = []
    hooks.on("PostModelCall", HookEntry(handler=lambda p, c: calls.append(p)))
    hooks.on("SessionEnd", HookEntry(handler=lambda p, c: ends.append(p)))
    return hooks, calls, ends


def pick(payload: Dict[str, Any], *names: str) -> Dict[str, Any]:
    return {name: payload[name] for name in names}


def completed(response: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "response.completed", "response": response, "sequenceNumber": 0}


async def test_emits_once_per_model_call_with_turn_labels() -> None:
    client = QueuedClient([tool_call_response("r1", usage=full_usage()), text_response("r2", "hello", full_usage())])
    hooks, calls, _ = collect_hooks()
    await call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}).get_text()

    assert [pick(c, "response_id", "model", "turn_type", "turn_number") for c in calls] == [
        {"response_id": "r1", "model": "test-model-v1", "turn_type": "initial", "turn_number": 0},
        {"response_id": "r2", "model": "test-model-v1", "turn_type": "tool_round", "turn_number": 1},
    ]
    assert all(c["duration_ms"] >= 0 for c in calls)


async def test_maps_the_usage_block_onto_the_payload() -> None:
    client = QueuedClient([text_response("r1", "hello", full_usage())])
    hooks, calls, _ = collect_hooks()
    await call_model(client, {"model": "test-model", "input": "hi", "hooks": hooks}).get_text()

    assert [c["usage"] for c in calls] == [
        {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "cached_tokens": 25,
            "reasoning_tokens": 10,
            "cost": 0.002,
        }
    ]


async def test_response_without_usage_still_counts_as_a_model_call() -> None:
    client = QueuedClient([text_response("r1", "hello")])
    hooks, calls, ends = collect_hooks()
    await call_model(client, {"model": "test-model", "input": "hi", "hooks": hooks}).get_text()

    assert [c["usage"] for c in calls] == [None]
    assert len(ends) == 1
    # An unknown cost stays None: a summed 0 would read as "free".
    assert pick(ends[0]["total_usage"], "model_calls", "total_tokens", "cost") == {
        "model_calls": 1,
        "total_tokens": 0,
        "cost": None,
    }


async def test_emits_exactly_once_on_the_no_tools_text_stream() -> None:
    client = QueuedClient([text_response("r1", "hello", full_usage())])
    hooks, calls, _ = collect_hooks()
    result = call_model(client, {"model": "test-model", "input": "hi", "hooks": hooks})
    assert [chunk async for chunk in result.get_text_stream()] == ["hello"]

    assert [pick(c, "response_id", "turn_type") for c in calls] == [{"response_id": "r1", "turn_type": "initial"}]


async def test_session_end_carries_totals_across_all_calls() -> None:
    second = full_usage(input_tokens=200, output_tokens=100, total_tokens=300, cost=0.003)
    client = QueuedClient([tool_call_response("r1", usage=full_usage()), text_response("r2", "hello", second)])
    hooks, _, ends = collect_hooks()
    await call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}).get_text()

    assert [end["total_usage"] for end in ends] == [
        {
            "model_calls": 2,
            "input_tokens": 300,
            "output_tokens": 150,
            "total_tokens": 450,
            "cached_tokens": 50,
            "reasoning_tokens": 20,
            "cost": 0.005,
        }
    ]


async def test_failed_initial_request_emits_no_model_call_and_no_totals() -> None:
    failure: Any = SimpleNamespace(ok=False, error=RuntimeError("api down"))
    hooks, calls, ends = collect_hooks()
    with pytest.raises(RuntimeError, match="api down"):
        await call_model(QueuedClient([failure]), {"model": "test-model", "input": "hi", "hooks": hooks}).get_text()

    assert calls == []
    assert ends == [{"reason": "error", "total_usage": None}]


async def test_emits_for_a_streamed_initial_response() -> None:
    async def events() -> AsyncIterator[Any]:
        yield completed(text_response("r_streamed", "hello back", full_usage()))

    stream: Any = events()
    hooks, calls, _ = collect_hooks()
    text = await call_model(QueuedClient([stream]), {"model": "test-model", "input": "hi", "hooks": hooks}).get_text()

    assert text == "hello back"
    assert [pick(c, "response_id", "turn_type") for c in calls] == [
        {"response_id": "r_streamed", "turn_type": "initial"}
    ]
    assert calls[0]["usage"]["total_tokens"] == 150


async def test_emits_when_the_source_never_closes_after_the_terminal_event() -> None:
    async def events() -> AsyncIterator[Any]:
        yield completed(text_response("r_late_close", "hello back", full_usage()))
        await asyncio.Event().wait()

    async def consume() -> List[Any]:
        return [item async for item in result.get_items_stream()]

    stream: Any = events()
    hooks, calls, ends = collect_hooks()
    result = call_model(QueuedClient([stream]), {"model": "test-model", "input": "hi", "hooks": hooks})
    items = await asyncio.wait_for(consume(), timeout=1)

    assert items == []  # no item events, only the terminal one
    assert [pick(c, "response_id", "turn_type") for c in calls] == [
        {"response_id": "r_late_close", "turn_type": "initial"}
    ]
    assert len(ends) == 1
    assert pick(ends[0]["total_usage"], "model_calls", "total_tokens") == {"model_calls": 1, "total_tokens": 150}


async def test_session_end_still_fires_when_the_stream_has_no_terminal_event() -> None:
    async def events() -> AsyncIterator[Any]:
        item = {**message_item("", item_id="msg_partial"), "content": [], "status": "in_progress"}
        yield {"type": "response.output_item.added", "item": item, "outputIndex": 0, "sequenceNumber": 0}
        yield {
            "type": "response.output_text.delta",
            "itemId": "msg_partial",
            "outputIndex": 0,
            "contentIndex": 0,
            "delta": "partial",
            "sequenceNumber": 1,
        }

    stream: Any = events()
    hooks, calls, ends = collect_hooks()
    result = call_model(QueuedClient([stream]), {"model": "test-model", "input": "hi", "hooks": hooks})
    chunks: List[str] = []
    # Upstream's no-tools text stream ends quietly here, warns, and reports "complete".
    # The port reads the response during initialization (model_result.py `_read_events`),
    # so a truncated stream is an error for every getter.
    with pytest.raises(RuntimeError, match="Stream ended without response.completed"):
        async for chunk in result.get_text_stream():
            chunks.append(chunk)

    assert chunks == ["partial"]
    assert calls == []
    assert ends == [{"reason": "error", "total_usage": None}]

"""Port of upstream `tool-event-broadcaster.test.ts`."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, List

import pytest

from openrouter_agent.tool_event_broadcaster import ToolEventBroadcaster


async def _collect(consumer: AsyncIterator[Any]) -> List[Any]:
    return [item async for item in consumer]


async def _next_or_done(consumer: AsyncIterator[Any]) -> Any:
    return await anext(consumer, "done")


async def test_retains_full_replay_after_completion_by_default() -> None:
    broadcaster = ToolEventBroadcaster()
    first = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.complete()

    assert await _collect(first) == [1]
    assert await _collect(broadcaster.create_consumer()) == [1]


async def test_compacts_active_consumer_history_at_the_watermark() -> None:
    broadcaster = ToolEventBroadcaster("active-consumers")
    first = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.push(2)
    broadcaster.complete()

    assert await anext(first) == 1
    second = broadcaster.create_consumer()
    assert await _collect(first) == [2]
    assert await _collect(second) == [2]


async def test_delivers_events_to_a_single_consumer() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    for value in (1, 2, 3):
        broadcaster.push(value)
    broadcaster.complete()
    assert await _collect(consumer) == [1, 2, 3]


async def test_handles_empty_stream() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    broadcaster.complete()
    assert await _collect(consumer) == []


async def test_handles_consumer_cancellation_via_aclose() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.push(2)

    assert await anext(consumer) == 1
    await consumer.aclose()
    assert await _next_or_done(consumer) == "done"


async def test_delivers_same_events_to_multiple_consumers() -> None:
    broadcaster = ToolEventBroadcaster()
    consumers = [broadcaster.create_consumer(), broadcaster.create_consumer()]
    broadcaster.push("a")
    broadcaster.push("b")
    broadcaster.complete()
    assert await asyncio.gather(*(_collect(c) for c in consumers)) == [["a", "b"], ["a", "b"]]


async def test_allows_consumers_at_different_read_positions() -> None:
    broadcaster = ToolEventBroadcaster()
    first = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.push(2)
    assert await anext(first) == 1

    second = broadcaster.create_consumer()
    broadcaster.push(3)
    broadcaster.complete()
    assert await _collect(first) == [2, 3]
    assert await _collect(second) == [1, 2, 3]


async def test_waits_for_events_when_consumer_is_ahead_of_buffer() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    received: List[int] = []
    got_first = asyncio.Event()

    async def consume() -> None:
        async for event in consumer:
            received.append(event)
            got_first.set()

    task = asyncio.create_task(consume())
    await asyncio.sleep(0)  # one loop pass: the consumer is now parked
    assert received == []
    broadcaster.push(1)
    await got_first.wait()
    assert received == [1]
    broadcaster.push(2)
    broadcaster.complete()
    await task
    assert received == [1, 2]


async def test_handles_rapid_push_consume_interleaving() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    received: List[int] = []
    progressed = asyncio.Event()

    async def consume() -> None:
        async for event in consumer:
            received.append(event)
            progressed.set()

    task = asyncio.create_task(consume())
    for value in range(10):
        progressed.clear()
        broadcaster.push(value)
        await progressed.wait()
    broadcaster.complete()
    await task
    assert received == list(range(10))


async def test_propagates_errors_after_buffered_events() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.complete(RuntimeError("Test error"))

    assert await anext(consumer) == 1
    with pytest.raises(RuntimeError, match="Test error"):
        await anext(consumer)


async def test_propagates_errors_to_every_waiting_consumer() -> None:
    broadcaster = ToolEventBroadcaster()
    tasks = [asyncio.create_task(_collect(broadcaster.create_consumer())) for _ in range(2)]
    await asyncio.sleep(0)  # one loop pass: both consumers are now parked
    broadcaster.complete(RuntimeError("Async error"))

    for task in tasks:
        with pytest.raises(RuntimeError, match="Async error"):
            await task


async def test_ignores_pushes_after_complete() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.complete()
    broadcaster.push(2)
    assert await _collect(consumer) == [1]


async def test_handles_completion_between_consumer_iterations() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    broadcaster.push(1)
    assert await anext(consumer) == 1
    broadcaster.complete()
    assert await _next_or_done(consumer) == "done"


async def test_handles_completion_with_remaining_buffered_events() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    for value in (1, 2, 3):
        broadcaster.push(value)
    assert await anext(consumer) == 1
    broadcaster.complete()
    assert await anext(consumer) == 2
    assert await anext(consumer) == 3
    assert await _next_or_done(consumer) == "done"


async def test_works_with_typed_tool_events() -> None:
    broadcaster = ToolEventBroadcaster()
    consumer = broadcaster.create_consumer()
    delta = {"type": "delta", "content": "test"}
    preliminary = {"type": "preliminary_result", "toolCallId": "call_123", "result": {"progress": 50}}
    broadcaster.push(delta)
    broadcaster.push(preliminary)
    broadcaster.complete()
    assert await _collect(consumer) == [delta, preliminary]


async def test_active_consumers_drops_backlog_once_every_consumer_departs() -> None:
    broadcaster = ToolEventBroadcaster("active-consumers")
    only = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.push(2)
    assert await anext(only) == 1
    assert await anext(only) == 2
    await only.aclose()

    broadcaster.push(3)
    broadcaster.complete()
    assert await _collect(broadcaster.create_consumer()) == [3]


async def test_active_consumers_backlog_survives_while_one_consumer_remains() -> None:
    broadcaster = ToolEventBroadcaster("active-consumers")
    fast = broadcaster.create_consumer()
    slow = broadcaster.create_consumer()
    broadcaster.push(1)
    broadcaster.push(2)
    assert await anext(fast) == 1
    assert await anext(fast) == 2
    await fast.aclose()

    assert await anext(slow) == 1
    assert await anext(slow) == 2
    broadcaster.complete()
    assert await _next_or_done(slow) == "done"


async def test_active_consumers_releases_an_unread_backlog_after_completion() -> None:
    broadcaster = ToolEventBroadcaster("active-consumers")
    broadcaster.push(1)
    broadcaster.complete()
    await asyncio.sleep(0)  # one loop pass: the deferred release has run
    assert await _collect(broadcaster.create_consumer()) == []


async def test_aclose_wakes_a_pending_read_instead_of_hanging() -> None:
    broadcaster = ToolEventBroadcaster("active-consumers")
    consumer = broadcaster.create_consumer()
    broadcaster.push(1)
    assert await anext(consumer) == 1

    pending = asyncio.create_task(_next_or_done(consumer))
    await asyncio.sleep(0)
    assert not pending.done()
    await consumer.aclose()
    assert await pending == "done"


async def test_athrow_raises_the_error_in_a_pending_read() -> None:
    broadcaster = ToolEventBroadcaster("active-consumers")
    consumer = broadcaster.create_consumer()
    broadcaster.push(1)
    assert await anext(consumer) == 1

    pending = asyncio.create_task(_next_or_done(consumer))
    await asyncio.sleep(0)
    assert not pending.done()
    with pytest.raises(RuntimeError, match="boom"):
        await consumer.athrow(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await pending


async def test_breaking_out_of_a_loop_releases_the_consumer() -> None:
    """`async for` does not call aclose() on break; dropping the iterator must detach it."""
    broadcaster = ToolEventBroadcaster("active-consumers")
    broadcaster.push(1)
    broadcaster.push(2)
    async for event in broadcaster.create_consumer():
        assert event == 1
        break

    broadcaster.push(3)
    broadcaster.complete()
    assert await _collect(broadcaster.create_consumer()) == [3]


async def test_push_and_complete_spawn_no_tasks() -> None:
    broadcaster = ToolEventBroadcaster()
    before = asyncio.all_tasks()
    broadcaster.push(1)
    broadcaster.complete()
    assert asyncio.all_tasks() == before


def test_works_when_built_and_filled_outside_a_running_loop() -> None:
    broadcaster = ToolEventBroadcaster("active-consumers")
    broadcaster.push(1)
    broadcaster.complete()
    consumer = broadcaster.create_consumer()
    assert asyncio.run(_collect(consumer)) == [1]

"""Port of upstream `replay-buffer-compaction.test.ts`."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, List, Sequence

import pytest

from openrouter_agent.reusable_stream import ReusableReadableStream


async def _source(values: Sequence[int]) -> AsyncIterator[int]:
    for value in values:
        yield value


async def _collect(consumer: AsyncIterator[Any]) -> List[Any]:
    return [item async for item in consumer]


class _EndlessSource:
    """Never ends on its own. Counts closes, optionally failing them."""

    def __init__(self, close_error: Exception | None = None) -> None:
        self.reads = 0
        self.closes = 0
        self.closed = asyncio.Event()
        self._close_error = close_error

    def __aiter__(self) -> "_EndlessSource":
        return self

    async def __anext__(self) -> int:
        self.reads += 1
        return self.reads

    async def aclose(self) -> None:
        self.closes += 1
        self.closed.set()
        if self._close_error is not None:
            raise self._close_error


async def test_replays_complete_history_to_sequential_and_post_completion_consumers_by_default() -> None:
    stream = ReusableReadableStream(_source([1, 2, 3]))

    assert await _collect(stream.create_consumer()) == [1, 2, 3]
    assert await _collect(stream.create_consumer()) == [1, 2, 3]


async def test_starts_new_active_consumer_consumers_at_the_current_watermark() -> None:
    stream = ReusableReadableStream(_source([1, 2, 3]), stream_replay="active-consumers")
    first = stream.create_consumer()

    assert await anext(first) == 1
    second = stream.create_consumer()
    assert await _collect(first) == [2, 3]
    assert await _collect(second) == [2, 3]


async def test_continues_to_replay_active_consumer_events_through_repeated_compaction() -> None:
    values = list(range(2500))
    stream = ReusableReadableStream(_source(values), stream_replay="active-consumers")

    assert await _collect(stream.create_consumer()) == values
    assert await _collect(stream.create_consumer()) == []


async def test_stops_at_a_terminal_value_and_closes_the_source_once() -> None:
    source = _EndlessSource()
    stream = ReusableReadableStream(source, is_terminal_value=lambda value: value == 1)

    assert await _collect(stream.create_consumer()) == [1]
    await source.closed.wait()
    await stream.cancel()

    assert source.closes == 1
    assert source.reads == 1


async def test_retains_the_terminal_value_when_closing_the_source_fails() -> None:
    source = _EndlessSource(close_error=RuntimeError("cleanup failed"))
    stream = ReusableReadableStream(source, is_terminal_value=lambda value: value == 1)

    assert await _collect(stream.create_consumer()) == [1]
    await source.closed.wait()
    assert await _collect(stream.create_consumer()) == [1]
    assert stream.is_complete is True


# Upstream repeats this case for "failed" and "incomplete" terminal values with identical bodies.
@pytest.mark.parametrize("terminal", ["failed", "incomplete"])
async def test_treats_a_terminal_value_as_the_final_buffered_event(terminal: str) -> None:
    stream = ReusableReadableStream(_source([1, 2]), is_terminal_value=lambda value: value == 2)

    assert await _collect(stream.create_consumer()) == [1, 2]


async def test_consumed_items_are_released_while_a_slow_consumer_keeps_its_backlog() -> None:
    stream = ReusableReadableStream(_source(range(3000)), stream_replay="active-consumers")
    fast = stream.create_consumer()
    slow = stream.create_consumer()

    assert [await anext(fast) for _ in range(3000)] == list(range(3000))
    assert [await anext(slow) for _ in range(2000)] == list(range(2000))

    # Items below the slow consumer's position are gone; the rest are intact.
    assert stream.find_last_buffered(lambda value: value < 2000) is None
    assert stream.find_last_buffered(lambda value: value == 2000) == 2000
    assert await _collect(slow) == list(range(2000, 3000))

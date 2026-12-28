"""Port of upstream `reusable-stream.test.ts`, plus Python-specific lifecycle cases."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, List, Sequence

import pytest

from openrouter_agent.reusable_stream import ReusableReadableStream

_CLOSE = object()


async def _stream_of(values: Sequence[Any]) -> AsyncIterator[Any]:
    for value in values:
        yield value


class _ControlledSource:
    """Producer driven by the test, for mid-stream assertions."""

    def __init__(self) -> None:
        self._queue: "asyncio.Queue[Any]" = asyncio.Queue()
        self.closes = 0

    def push(self, value: Any) -> None:
        self._queue.put_nowait(value)

    def close(self) -> None:
        self._queue.put_nowait(_CLOSE)

    def __aiter__(self) -> "_ControlledSource":
        return self

    async def __anext__(self) -> Any:
        item = await self._queue.get()
        if item is _CLOSE:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item

    async def aclose(self) -> None:
        self.closes += 1


async def _collect(consumer: AsyncIterator[Any]) -> List[Any]:
    return [item async for item in consumer]


async def _next_or_done(consumer: AsyncIterator[Any]) -> Any:
    return await anext(consumer, "done")


async def _park(consumer: AsyncIterator[Any]) -> "asyncio.Task[Any]":
    """Start a read and let it run until it waits for data."""
    task = asyncio.ensure_future(_next_or_done(consumer))
    await asyncio.sleep(0)
    assert not task.done()
    return task


async def test_retains_full_replay_for_late_consumers_by_default() -> None:
    stream = ReusableReadableStream(_stream_of([1, 2]))
    assert await _collect(stream.create_consumer()) == [1, 2]
    assert await _collect(stream.create_consumer()) == [1, 2]


async def test_active_consumers_backlog_follows_the_slowest_remaining_consumer() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source, stream_replay="active-consumers")
    fast = stream.create_consumer()
    slow = stream.create_consumer()

    source.push(1)
    source.push(2)
    assert await anext(fast) == 1
    assert await anext(fast) == 2
    await fast.aclose()

    assert await anext(slow) == 1
    assert await anext(slow) == 2
    source.close()
    assert await _next_or_done(slow) == "done"


async def test_active_consumers_backlog_is_dropped_once_every_consumer_departs() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source, stream_replay="active-consumers")
    only = stream.create_consumer()
    source.push(1)
    source.push(2)
    assert await anext(only) == 1
    assert await anext(only) == 2
    await only.aclose()

    assert stream.find_last_buffered(lambda _: True) is None

    source.push(3)
    late = stream.create_consumer()
    assert await anext(late) == 3
    source.close()
    assert await _next_or_done(late) == "done"


async def test_active_consumers_unread_backlog_is_dropped_on_departure() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source, stream_replay="active-consumers")
    only = stream.create_consumer()
    source.push(1)
    source.push(2)
    assert await anext(only) == 1
    await only.aclose()

    assert stream.find_last_buffered(lambda _: True) is None
    await stream.cancel()


async def test_active_consumers_a_caught_up_consumer_leaves_nothing_for_later_joiners() -> None:
    stream = ReusableReadableStream(_stream_of([1, 2]), stream_replay="active-consumers")
    assert await _collect(stream.create_consumer()) == [1, 2]
    assert await _collect(stream.create_consumer()) == []


async def test_aclose_wakes_a_pending_read_instead_of_hanging() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source)
    consumer = stream.create_consumer()
    source.push(1)
    assert await anext(consumer) == 1

    pending = await _park(consumer)
    await consumer.aclose()
    assert await pending == "done"
    await stream.cancel()


async def test_athrow_raises_the_error_in_a_pending_read() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source)
    consumer = stream.create_consumer()
    source.push(1)
    assert await anext(consumer) == 1

    pending = await _park(consumer)
    with pytest.raises(RuntimeError, match="boom"):
        await consumer.athrow(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await pending
    assert await _next_or_done(consumer) == "done"
    await stream.cancel()


async def test_cancel_settles_waiters_and_leaves_no_buffered_backlog() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source)
    reader = stream.create_consumer()
    source.push(1)
    source.push(2)
    assert [await anext(reader), await anext(reader)] == [1, 2]
    pending = await _park(reader)

    await stream.cancel()

    assert await pending == "done"
    assert stream.find_last_buffered(lambda _: True) is None
    assert await _next_or_done(stream.create_consumer()) == "done"
    assert source.closes == 1


# -- Python-specific lifecycle ----------------------------------------------------


@pytest.mark.parametrize("attach_first", [True, False])
async def test_cancel_before_the_source_is_read_still_closes_it_once(attach_first: bool) -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source)
    if attach_first:
        stream.create_consumer()

    await stream.cancel()
    await stream.cancel()

    assert source.closes == 1
    assert await _next_or_done(stream.create_consumer()) == "done"


async def test_source_error_reaches_every_consumer_after_the_buffered_items() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source)
    consumers = [stream.create_consumer(), stream.create_consumer()]
    source.push(1)
    source.push(RuntimeError("source failed"))

    for consumer in [*consumers, stream.create_consumer()]:
        assert await anext(consumer) == 1
        with pytest.raises(RuntimeError, match="source failed"):
            await anext(consumer)
    assert stream.is_complete is False


async def test_on_value_sees_each_item_once_regardless_of_consumers() -> None:
    seen: List[int] = []
    stream = ReusableReadableStream(_stream_of([1, 2]), on_value=seen.append)
    await asyncio.gather(_collect(stream.create_consumer()), _collect(stream.create_consumer()))
    assert seen == [1, 2]


async def test_a_cancelled_read_does_not_lose_the_next_item() -> None:
    source = _ControlledSource()
    stream = ReusableReadableStream(source)
    consumer = stream.create_consumer()
    pending = await _park(consumer)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    source.push(1)
    source.close()
    assert await _collect(consumer) == [1]


async def test_none_is_a_valid_item() -> None:
    stream = ReusableReadableStream(_stream_of([None, 1, None]), stream_replay="active-consumers")
    assert await _collect(stream.create_consumer()) == [None, 1, None]


def test_can_be_constructed_and_attached_outside_a_running_loop() -> None:
    stream = ReusableReadableStream(_stream_of([1, 2]))
    consumer = stream.create_consumer()
    assert asyncio.run(_collect(consumer)) == [1, 2]


def test_rejects_an_unknown_replay_mode() -> None:
    with pytest.raises(ValueError, match="stream_replay"):
        ReusableReadableStream(_stream_of([]), stream_replay="partial")  # type: ignore[arg-type]

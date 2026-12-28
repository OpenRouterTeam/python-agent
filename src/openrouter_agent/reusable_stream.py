"""Replayable fan-out over a single async source. Mirrors upstream `reusable-stream.ts`.

Upstream duplicates the replay buffer in `ReusableReadableStream` and
`ToolEventBroadcaster`; here both share `ReplayBuffer`. Waiting consumers park on
plain futures, so producers wake them synchronously without spawning tasks, and
nothing binds an event loop at construction time.
"""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterable, AsyncIterator, Callable, List, Optional

from typing_extensions import Literal

from ._utils import maybe_await

#: `"full"` retains every item so late consumers replay from the start.
#: `"active-consumers"` drops items once every attached consumer has read them;
#: a new consumer then starts at that watermark.
StreamReplay = Literal["full", "active-consumers"]

_BUFFER_COMPACTION_MIN_HEAD = 1024

#: Fills consumed slots so their values are released before the list is compacted.
_CLEARED: Any = object()


class _ConsumerState:
    __slots__ = ("position", "attached", "waiters")

    def __init__(self, position: int) -> None:
        self.position = position
        self.attached = True
        self.waiters: List["asyncio.Future[None]"] = []


class ReplayBuffer:
    """Item buffer plus attached-consumer bookkeeping."""

    def __init__(self, stream_replay: StreamReplay) -> None:
        if stream_replay not in ("full", "active-consumers"):
            raise ValueError(f'stream_replay must be "full" or "active-consumers", got {stream_replay!r}')
        self.stream_replay = stream_replay
        self.finished = False
        self.error: Optional[BaseException] = None
        self._items: List[Any] = []
        self._head = 0
        # Consumer positions are absolute. List index = head + position - trim_offset.
        self._trim_offset = 0
        self._consumers: List[_ConsumerState] = []
        self._ever_attached = False

    def append(self, item: Any) -> None:
        self._items.append(item)
        self._wake_all()

    def finish(self, error: Optional[BaseException] = None) -> None:
        """Mark the end of input. Consumers read the remaining items, then stop or raise `error`."""
        self.finished = True
        self.error = error
        self._wake_all()

    def find_last(self, predicate: Callable[[Any], bool]) -> Any:
        for index in range(len(self._items) - 1, self._head - 1, -1):
            if predicate(self._items[index]):
                return self._items[index]
        return None

    def attach(self) -> _ConsumerState:
        state = _ConsumerState(self._trim_offset)
        self._consumers.append(state)
        self._ever_attached = True
        return state

    def detach(self, state: _ConsumerState, error: Optional[BaseException] = None) -> None:
        """Remove a consumer, settling its pending reads so they never hang."""
        if not state.attached:
            return
        state.attached = False
        self._consumers.remove(state)
        for waiter in state.waiters:
            if waiter.done():
                continue
            if error is not None:
                waiter.set_exception(error)
            else:
                waiter.set_result(None)
        self._trim_consumed()

    def detach_all(self) -> None:
        for state in list(self._consumers):
            self.detach(state)

    def has_next(self, state: _ConsumerState) -> bool:
        return self._head + state.position - self._trim_offset < len(self._items)

    def read(self, state: _ConsumerState) -> Any:
        value = self._items[self._head + state.position - self._trim_offset]
        if value is _CLEARED:
            raise RuntimeError("Replay buffer invariant violated: consumed slot was cleared")
        state.position += 1
        self._trim_consumed()
        return value

    def drop_backlog(self) -> None:
        """Release retained items once no consumer can read them again.

        Before the first consumer joins, the backlog is the history that consumer
        replays, so it is kept.
        """
        if not self._ever_attached:
            return
        self._trim_offset += len(self._items) - self._head
        self._items = []
        self._head = 0

    def release_after_completion(self) -> None:
        """Active-consumers mode: free a finished buffer that nobody is attached to."""
        if self.stream_replay == "active-consumers" and self.finished and not self._consumers:
            self._items = []
            self._head = 0

    def _trim_consumed(self) -> None:
        if self.stream_replay == "full":
            return
        if not self._consumers:
            self.drop_backlog()
            return
        watermark = min(consumer.position for consumer in self._consumers)
        consumed = watermark - self._trim_offset
        if consumed <= 0:
            return
        self._trim_offset = watermark
        next_head = self._head + consumed
        if next_head == len(self._items):
            self._items = []
            self._head = 0
            return
        self._items[self._head : next_head] = [_CLEARED] * consumed
        # Shift the list only once the cleared prefix dominates it: amortized O(1) per item.
        if next_head >= _BUFFER_COMPACTION_MIN_HEAD and next_head * 2 >= len(self._items):
            del self._items[:next_head]
            self._head = 0
            return
        self._head = next_head

    def _wake_all(self) -> None:
        for consumer in self._consumers:
            for waiter in consumer.waiters:
                if not waiter.done():
                    waiter.set_result(None)


class StreamConsumer(AsyncIterator[Any]):
    """One independent read position over a `ReplayBuffer`.

    `aclose()` is the counterpart of upstream's iterator `return()`. Python's
    `async for` does not call it on `break`; an iterator that is dropped detaches
    when collected, but one kept in a variable stays attached until closed.
    """

    def __init__(self, buffer: ReplayBuffer, before_read: Optional[Callable[[], None]] = None) -> None:
        self._buffer = buffer
        self._before_read = before_read
        self._state = buffer.attach()

    def __aiter__(self) -> "StreamConsumer":
        return self

    async def __anext__(self) -> Any:
        if self._before_read is not None:
            self._before_read()
        buffer, state = self._buffer, self._state
        while state.attached:
            if buffer.has_next(state):
                return buffer.read(state)
            if buffer.finished:
                buffer.detach(state)
                if buffer.error is not None:
                    raise buffer.error
                break
            waiter: "asyncio.Future[None]" = asyncio.get_running_loop().create_future()
            state.waiters.append(waiter)
            try:
                await waiter
            finally:
                state.waiters.remove(waiter)
        raise StopAsyncIteration

    async def aclose(self) -> None:
        """Detach. A pending read ends with `StopAsyncIteration`."""
        self._buffer.detach(self._state)

    async def athrow(self, error: BaseException) -> None:
        """Detach and raise `error`, here and in any pending read."""
        self._buffer.detach(self._state, error)
        raise error

    def __del__(self) -> None:
        state = getattr(self, "_state", None)
        if state is not None:
            self._buffer.detach(state)


class ReusableReadableStream:
    """Lets several consumers read one async source while it is still streaming.

    - `stream_replay`: see `StreamReplay`.
    - `on_value`: called synchronously with each item as it is buffered.
    - `is_terminal_value`: when it returns True, that item ends the stream and the
      source is closed without waiting for it to finish on its own.
    """

    def __init__(
        self,
        source: AsyncIterable[Any],
        *,
        stream_replay: StreamReplay = "full",
        on_value: Optional[Callable[[Any], None]] = None,
        is_terminal_value: Optional[Callable[[Any], bool]] = None,
    ) -> None:
        self._source = source
        self._on_value = on_value
        self._is_terminal_value = is_terminal_value
        self._buffer = ReplayBuffer(stream_replay)
        self._pump_task: Optional["asyncio.Task[None]"] = None
        self._cancelled = False
        self._closing = False
        self._close_error: Optional[Exception] = None

    @property
    def is_complete(self) -> bool:
        """True once the source has been fully read into the buffer. False if it failed.

        A consumer created after this point replays the retained buffer without
        waiting on the source.
        """
        return self._buffer.finished and self._buffer.error is None

    def find_last_buffered(self, predicate: Callable[[Any], bool]) -> Any:
        """Return the last retained item matching `predicate`, or None.

        Sees only what is buffered now. In active-consumers mode consumed items are
        gone; capture events needed after teardown with `on_value` instead.
        """
        return self._buffer.find_last(predicate)

    def create_consumer(self) -> StreamConsumer:
        """Attach a consumer. Reading the source starts now, or on the first read if no loop is running."""
        consumer = StreamConsumer(self._buffer, self._ensure_started)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return consumer
        self._ensure_started()
        return consumer

    async def cancel(self) -> None:
        """End every consumer, drop the backlog, and close the source. Terminal."""
        self._cancelled = True
        self._buffer.detach_all()
        self._buffer.drop_backlog()
        task = self._pump_task
        if task is not None and not task.done():
            # A pump that is already closing the source must be left to finish.
            if not self._closing:
                task.cancel()
            await asyncio.wait({task})
        if not self._buffer.finished:
            # The pump never ran, so nothing else will close the source.
            self._buffer.finish()
            await self._close_source(self._source)
        # The pump may have buffered one in-flight item before it stopped.
        self._buffer.drop_backlog()
        if self._close_error is not None:
            raise self._close_error

    def _ensure_started(self) -> None:
        if self._pump_task is None and not self._cancelled:
            self._pump_task = asyncio.get_running_loop().create_task(self._pump())

    async def _pump(self) -> None:
        iterator: Any = self._source
        exhausted = False
        try:
            iterator = self._source.__aiter__()
            while not self._cancelled:
                try:
                    item = await iterator.__anext__()
                except StopAsyncIteration:
                    exhausted = True
                    break
                self._buffer.append(item)
                if self._on_value is not None:
                    self._on_value(item)
                if self._is_terminal_value is not None and self._is_terminal_value(item):
                    break
            self._buffer.finish()
        except BaseException as exc:
            if self._cancelled:
                self._buffer.finish()
                if isinstance(exc, Exception):
                    self._close_error = exc
            else:
                self._buffer.finish(exc)
            if not isinstance(exc, Exception):
                raise
        finally:
            if not exhausted:
                await self._close_source(iterator)

    async def _close_source(self, iterator: Any) -> None:
        # Cleanup only: consumers already have their outcome, so a failure here
        # surfaces from `cancel()` and nowhere else.
        self._closing = True
        try:
            for target in (iterator,) if iterator is self._source else (iterator, self._source):
                # Async generators expose `aclose`; the SDK's EventStreamAsync exposes `close`.
                closer = getattr(target, "aclose", None) or getattr(target, "close", None)
                if callable(closer):
                    await maybe_await(closer())
        except Exception as exc:  # noqa: BLE001
            self._close_error = exc

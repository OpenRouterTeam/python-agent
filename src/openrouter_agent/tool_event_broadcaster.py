from __future__ import annotations

import asyncio
from typing import Any, Optional

from .reusable_stream import ReplayBuffer, StreamConsumer, StreamReplay


class ToolEventBroadcaster:
    """Push-based event fan-out. Mirrors upstream `tool-event-broadcaster.ts`.

    `push` and `complete` are synchronous and must be called on the event loop's
    thread. See `StreamReplay` for the two replay modes.
    """

    def __init__(self, stream_replay: StreamReplay = "full") -> None:
        self._buffer = ReplayBuffer(stream_replay)

    def push(self, event: Any) -> None:
        """Deliver an event to every consumer. Ignored after `complete()`."""
        if not self._buffer.finished:
            self._buffer.append(event)

    def complete(self, error: Optional[BaseException] = None) -> None:
        """End the stream. Consumers read what is buffered, then stop or raise `error`."""
        if self._buffer.finished:
            return
        self._buffer.finish(error)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        # Deferred so a consumer created right after complete() still sees the backlog.
        loop.call_soon(self._buffer.release_after_completion)

    def error(self, error: BaseException) -> None:
        self.complete(error)

    def create_consumer(self) -> StreamConsumer:
        return StreamConsumer(self._buffer)

    def __aiter__(self) -> StreamConsumer:
        return self.create_consumer()

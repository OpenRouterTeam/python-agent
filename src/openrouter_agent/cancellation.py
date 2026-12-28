"""Cooperative cancellation signal.

Python counterpart of the `AbortController` / `AbortSignal` pair upstream passes
to runs and tools. It is an `asyncio.Event`, so tool bodies can simply
`await ctx["signal"].wait()` or poll `is_set()`; on top of that it carries the
abort reason and synchronous listeners.
"""

from __future__ import annotations

import asyncio
import warnings
from typing import Any, Callable, List, Optional


class RunAbortedError(Exception):
    """Raised when a run is aborted with a reason that is not itself an exception."""


class CancelSignal(asyncio.Event):
    """An `asyncio.Event` that remembers why it was set. Fires at most once."""

    def __init__(self) -> None:
        super().__init__()
        self.reason: Any = None
        self._listeners: List[Callable[[], None]] = []

    @property
    def aborted(self) -> bool:
        return self.is_set()

    def abort(self, reason: Any = None) -> None:
        if self.is_set():
            return
        self.reason = reason if reason is not None else RunAbortedError("This operation was aborted")
        super().set()
        listeners, self._listeners = self._listeners, []
        for listener in listeners:
            try:
                listener()
            except Exception as error:  # noqa: BLE001 - one listener must not silence the rest
                warnings.warn(f"CancelSignal listener raised: {error}", stacklevel=2)

    def set(self) -> None:
        self.abort()

    def add_listener(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Call `listener` once when the signal fires (now, if it already has).
        Returns a function that removes it."""
        if self.is_set():
            listener()
            return lambda: None
        self._listeners.append(listener)

        def remove() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return remove

    def raise_if_aborted(self) -> None:
        if self.is_set():
            raise abort_exception(self)


def abort_exception(signal: asyncio.Event) -> Exception:
    """The exception a fired signal stands for."""
    reason = getattr(signal, "reason", None)
    if isinstance(reason, Exception):
        return reason
    return RunAbortedError(str(reason) if reason is not None else "This operation was aborted")


def link_signal(source: asyncio.Event, target: CancelSignal) -> Callable[[], None]:
    """Fire `target` when `source` fires. Returns an unlink function.

    A plain `asyncio.Event` has no listeners, so it is watched by a task; call
    this with a running loop and always unlink when done.
    """
    if source.is_set():
        target.abort(abort_exception(source))
        return lambda: None
    if isinstance(source, CancelSignal):
        return source.add_listener(lambda: target.abort(source.reason))

    async def watch() -> None:
        await source.wait()
        target.abort(abort_exception(source))

    task: Optional["asyncio.Task[None]"] = asyncio.get_running_loop().create_task(watch())

    def unlink() -> None:
        if task is not None and not task.done():
            task.cancel()

    return unlink

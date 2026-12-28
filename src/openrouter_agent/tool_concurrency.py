"""FIFO semaphore bounding tool-execution concurrency. Mirrors upstream `tool-concurrency.ts`.

Three gates exist per run: the round gate (`tool_concurrency["round"]`), per-tool
gates (`max_concurrency` on a tool), and the background pool
(`tool_concurrency["background"]`).
"""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Callable, Deque, List, Optional, Sequence

#: Release function returned by `Semaphore.acquire`. Idempotent.
SemaphoreRelease = Callable[[], None]


class Semaphore:
    """A counting semaphore that hands slots to waiters strictly in arrival order."""

    def __init__(self, limit: int) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError(f"Semaphore limit must be a positive integer, got {limit}")
        self._available = limit
        self._waiters: Deque["asyncio.Future[None]"] = deque()

    async def acquire(self) -> SemaphoreRelease:
        if self._available > 0:
            self._available -= 1
            return self._make_release()
        waiter: "asyncio.Future[None]" = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        try:
            await waiter
        except asyncio.CancelledError:
            if waiter.done() and not waiter.cancelled():
                # The slot was already handed to us; pass it on instead of leaking it.
                self._release_slot()
            elif waiter in self._waiters:
                self._waiters.remove(waiter)
            raise
        return self._make_release()

    def _release_slot(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return
        self._available += 1

    def _make_release(self) -> SemaphoreRelease:
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                self._release_slot()

        return release


async def acquire_all(gates: Sequence[Optional[Semaphore]]) -> SemaphoreRelease:
    """Acquire gates in the given order and return one release for all of them.

    Callers must pass gates in a globally consistent order (round gate before
    per-tool gate); that is what makes multi-gate acquisition deadlock-free.
    """
    releases: List[SemaphoreRelease] = []

    def release() -> None:
        for item in reversed(releases):
            item()

    try:
        for gate in gates:
            if gate is not None:
                releases.append(await gate.acquire())
    except BaseException:
        release()
        raise
    return release

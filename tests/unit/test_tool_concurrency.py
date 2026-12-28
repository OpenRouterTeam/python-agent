"""`Semaphore` and `acquire_all`. Mirrors the contract of upstream `src/lib/tool-concurrency.ts`,
plus asyncio cancellation of a waiter, which JS promises do not have."""

from __future__ import annotations

import asyncio
from typing import Any, List

import pytest

from openrouter_agent import Semaphore, acquire_all


async def settle() -> None:
    """Let every ready task run up to its next suspension."""
    for _ in range(5):
        await asyncio.sleep(0)


async def assert_free_slots(gate: Semaphore, expected: int) -> None:
    """Exactly `expected` acquisitions succeed without waiting."""
    releases = [await asyncio.wait_for(gate.acquire(), 1) for _ in range(expected)]
    extra = asyncio.ensure_future(gate.acquire())
    await settle()
    assert not extra.done(), f"more than {expected} slot(s) were free"
    extra.cancel()
    await asyncio.wait({extra})
    for release in releases:
        release()


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "2"])
def test_rejects_a_limit_that_is_not_a_positive_integer(limit: Any) -> None:
    with pytest.raises(ValueError, match="Semaphore limit must be a positive integer"):
        Semaphore(limit)


async def test_admits_up_to_the_limit_without_waiting() -> None:
    await assert_free_slots(Semaphore(3), 3)


async def test_waiters_are_released_in_arrival_order() -> None:
    gate = Semaphore(1)
    release_holder = await gate.acquire()
    order: List[int] = []

    async def worker(index: int) -> None:
        release = await gate.acquire()
        order.append(index)
        await asyncio.sleep(0)
        release()

    workers = [asyncio.ensure_future(worker(index)) for index in range(4)]
    await settle()
    assert order == []

    release_holder()
    await asyncio.wait_for(asyncio.gather(*workers), 1)

    assert order == [0, 1, 2, 3]
    await assert_free_slots(gate, 1)


async def test_a_released_slot_goes_to_the_waiter_not_to_a_newcomer() -> None:
    gate = Semaphore(1)
    release_holder = await gate.acquire()
    waiter = asyncio.ensure_future(gate.acquire())
    await settle()

    release_holder()
    newcomer = asyncio.ensure_future(gate.acquire())
    await settle()

    assert waiter.done() and not newcomer.done()
    waiter.result()()
    (await asyncio.wait_for(newcomer, 1))()


async def test_release_is_idempotent() -> None:
    gate = Semaphore(1)
    release = await gate.acquire()
    release()
    release()

    await assert_free_slots(gate, 1)


async def test_double_release_wakes_only_one_waiter() -> None:
    gate = Semaphore(1)
    release = await gate.acquire()
    first, second = (asyncio.ensure_future(gate.acquire()) for _ in range(2))
    await settle()

    release()
    release()
    await settle()

    assert first.done() and not second.done()
    first.result()()
    (await asyncio.wait_for(second, 1))()


async def test_cancelled_waiter_leaves_the_queue() -> None:
    gate = Semaphore(1)
    release = await gate.acquire()
    cancelled = asyncio.ensure_future(gate.acquire())
    patient = asyncio.ensure_future(gate.acquire())
    await settle()

    cancelled.cancel()
    await asyncio.wait({cancelled})
    release()

    (await asyncio.wait_for(patient, 1))()
    await assert_free_slots(gate, 1)


async def test_waiter_cancelled_after_being_handed_the_slot_passes_it_on() -> None:
    gate = Semaphore(1)
    release = await gate.acquire()
    cancelled = asyncio.ensure_future(gate.acquire())
    patient = asyncio.ensure_future(gate.acquire())
    await settle()

    # Same tick: the slot is already assigned to `cancelled` when it is cancelled.
    release()
    cancelled.cancel()
    await asyncio.wait({cancelled})

    assert cancelled.cancelled()
    (await asyncio.wait_for(patient, 1))()
    await assert_free_slots(gate, 1)


async def test_acquire_all_holds_every_gate_until_one_release() -> None:
    first, second = Semaphore(1), Semaphore(2)

    release = await acquire_all([first, None, second])
    await assert_free_slots(first, 0)
    await assert_free_slots(second, 1)

    release()
    release()
    await assert_free_slots(first, 1)
    await assert_free_slots(second, 2)


async def test_acquire_all_with_no_gates_is_free() -> None:
    release = await asyncio.wait_for(acquire_all([None, None]), 1)
    release()


async def test_acquire_all_takes_gates_in_order() -> None:
    first, second = Semaphore(1), Semaphore(1)
    release_first = await first.acquire()

    pending = asyncio.ensure_future(acquire_all([first, second]))
    await settle()
    # Queued on the first gate, so it must not hold the second yet.
    await assert_free_slots(second, 1)

    release_first()
    (await asyncio.wait_for(pending, 1))()


async def test_acquire_all_cancelled_midway_releases_the_gates_it_holds() -> None:
    first, second = Semaphore(1), Semaphore(1)
    release_second = await second.acquire()
    pending = asyncio.ensure_future(acquire_all([first, second]))
    await settle()
    await assert_free_slots(first, 0)

    pending.cancel()
    await asyncio.wait({pending})

    await assert_free_slots(first, 1)
    release_second()
    await assert_free_slots(second, 1)

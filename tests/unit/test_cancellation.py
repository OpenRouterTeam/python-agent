"""`CancelSignal` and `link_signal`, the port's AbortController / AbortSignal counterpart."""

from __future__ import annotations

import asyncio
from typing import List

import pytest

from openrouter_agent import CancelSignal, RunAbortedError
from openrouter_agent.cancellation import abort_exception, link_signal


async def test_first_abort_wins_and_later_ones_are_ignored() -> None:
    signal = CancelSignal()
    fired: List[object] = []
    signal.add_listener(lambda: fired.append(signal.reason))
    assert (signal.aborted, signal.reason) == (False, None)

    first = ValueError("first")
    signal.abort(first)
    signal.abort(ValueError("second"))
    signal.set()

    assert signal.aborted is True
    assert signal.reason is first
    assert fired == [first]


async def test_abort_without_a_reason_and_plain_set_use_the_default_error() -> None:
    aborted, was_set = CancelSignal(), CancelSignal()
    aborted.abort()
    was_set.set()

    for signal in (aborted, was_set):
        assert isinstance(signal.reason, RunAbortedError)
        assert str(signal.reason) == "This operation was aborted"


async def test_abort_wakes_waiters() -> None:
    signal = CancelSignal()
    waiter = asyncio.ensure_future(signal.wait())
    await asyncio.sleep(0)
    assert not waiter.done()

    signal.abort("stop")

    assert await asyncio.wait_for(waiter, 1) is True


async def test_listeners_run_synchronously_in_registration_order() -> None:
    signal = CancelSignal()
    order: List[str] = []
    signal.add_listener(lambda: order.append("a"))
    signal.add_listener(lambda: order.append("b"))

    signal.abort()

    assert order == ["a", "b"]


async def test_removed_listener_is_not_called_and_removal_is_idempotent() -> None:
    signal = CancelSignal()
    order: List[str] = []
    remove = signal.add_listener(lambda: order.append("removed"))
    signal.add_listener(lambda: order.append("kept"))
    remove()
    remove()

    signal.abort()

    assert order == ["kept"]


async def test_listener_added_after_the_abort_runs_at_once_and_only_once() -> None:
    signal = CancelSignal()
    signal.abort("done")
    fired: List[object] = []

    remove = signal.add_listener(lambda: fired.append(signal.reason))
    assert fired == ["done"]

    remove()
    signal.abort("again")
    assert fired == ["done"]


async def test_raise_if_aborted_raises_the_reason() -> None:
    signal = CancelSignal()
    signal.raise_if_aborted()

    reason = KeyError("why")
    signal.abort(reason)

    with pytest.raises(KeyError) as caught:
        signal.raise_if_aborted()
    assert caught.value is reason


async def test_abort_exception_wraps_reasons_that_are_not_exceptions() -> None:
    signal = CancelSignal()
    signal.abort("user left")
    plain = asyncio.Event()
    plain.set()

    wrapped, default = abort_exception(signal), abort_exception(plain)

    assert (type(wrapped), str(wrapped)) == (RunAbortedError, "user left")
    assert (type(default), str(default)) == (RunAbortedError, "This operation was aborted")


async def test_link_forwards_the_reason_from_a_cancel_signal_synchronously() -> None:
    source, target = CancelSignal(), CancelSignal()
    link_signal(source, target)
    reason = ValueError("upstream abort")

    source.abort(reason)

    assert target.reason is reason


async def test_link_does_not_propagate_backwards() -> None:
    source, target = CancelSignal(), CancelSignal()
    link_signal(source, target)

    target.abort("local")

    assert source.aborted is False


async def test_unlinked_cancel_signal_no_longer_fires_the_target() -> None:
    source, target = CancelSignal(), CancelSignal()
    unlink = link_signal(source, target)
    unlink()

    source.abort("late")

    assert target.aborted is False


async def test_link_to_an_already_fired_source_aborts_the_target_at_once() -> None:
    reason = ValueError("early")
    fired = CancelSignal()
    fired.abort(reason)
    plain = asyncio.Event()
    plain.set()
    from_signal, from_event = CancelSignal(), CancelSignal()

    link_signal(fired, from_signal)()
    link_signal(plain, from_event)()

    assert from_signal.reason is reason
    assert isinstance(from_event.reason, RunAbortedError)


async def test_link_watches_a_plain_asyncio_event() -> None:
    source, target = asyncio.Event(), CancelSignal()
    unlink = link_signal(source, target)
    await asyncio.sleep(0)
    assert target.aborted is False

    source.set()
    await asyncio.wait_for(target.wait(), 1)

    assert isinstance(target.reason, RunAbortedError)
    unlink()


async def test_unlinked_plain_event_no_longer_fires_the_target_and_leaves_no_watcher() -> None:
    source, target = asyncio.Event(), CancelSignal()
    before = asyncio.all_tasks()
    unlink = link_signal(source, target)
    (watcher,) = asyncio.all_tasks() - before
    await asyncio.sleep(0)

    unlink()
    source.set()
    await asyncio.wait({watcher}, timeout=1)

    assert watcher.cancelled()
    assert target.aborted is False

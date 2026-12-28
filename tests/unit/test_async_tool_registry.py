"""Port of upstream `async-tool-registry.test.ts`: settlement races, grace-window visibility, log bounds."""

from __future__ import annotations

import asyncio
from typing import Any, List, Optional

from openrouter_agent import AsyncToolRegistry, CancelSignal, ToolTask


def _task(call_id: str, controller: Optional[CancelSignal] = None) -> ToolTask:
    return ToolTask(
        task_id=f"task_{call_id}",
        call_id=call_id,
        tool_name="render_video",
        mode="background",
        controller=controller,
    )


# -- timeout settlement -------------------------------------------------------


async def test_deadline_expiry_aborts_the_running_body() -> None:
    registry = AsyncToolRegistry()
    controller = CancelSignal()
    task = _task("call_t1", controller)

    async def cooperative_body() -> None:
        await controller.wait()
        raise controller.reason

    work = asyncio.ensure_future(cooperative_body())
    registry.track_background(task, work, timeout_ms=20)
    await asyncio.wait({work}, timeout=2)

    # The controller is captured before settling drops it, so the body is told to stop.
    assert controller.aborted is True
    assert "timed out after 20ms" in str(controller.reason)

    # The body's own rejection arrives second and must not settle the task again.
    assert await registry.drain(1_000) is True
    settled = registry.take_settled()
    assert [(item.call_id, item.status) for item in settled] == [("call_t1", "timed_out")]
    # Leak guard still holds after settlement.
    assert task.controller is None


async def test_work_settling_before_the_deadline_wins_the_race() -> None:
    registry = AsyncToolRegistry()
    controller = CancelSignal()
    loop = asyncio.get_running_loop()
    done: "asyncio.Future[Any]" = loop.create_future()
    done.set_result({"url": "https://done"})

    registry.track_background(_task("call_t2", controller), done, timeout_ms=20)
    assert await registry.drain(1_000) is True
    settled = registry.take_settled()
    assert [(item.call_id, item.status, item.result) for item in settled] == [
        ("call_t2", "completed", {"url": "https://done"})
    ]

    # A second task with the same, later-armed deadline does expire: by then the first
    # deadline has passed too, and it must have done nothing.
    probe = CancelSignal()
    never: "asyncio.Future[Any]" = loop.create_future()
    registry.track_background(_task("call_probe", probe), never, timeout_ms=20)
    await asyncio.wait_for(probe.wait(), 2)

    assert controller.aborted is False
    assert [item.call_id for item in registry.take_settled()] == ["call_probe"]
    never.cancel()


# -- grace-window visibility (register / untrack) -----------------------------


async def test_a_registered_task_is_reachable_by_steer_and_cancel() -> None:
    registry = AsyncToolRegistry()
    controller = CancelSignal()
    task = _task("call_g1", controller)
    registry.register(task)

    assert registry.get_task(task.task_id) is task
    assert [entry.call_id for entry in registry.snapshot()] == ["call_g1"]

    # Steering queues into the task inbox instead of returning False.
    assert registry.send_to_task(task.task_id, "go faster") is True
    received: List[Any] = []
    task.on_message(received.append)
    assert received == ["go faster"]

    assert registry.cancel_task(task.task_id, "changed my mind") is True
    assert controller.aborted is True


async def test_untrack_removes_the_task_and_any_settlement_queued_for_it() -> None:
    registry = AsyncToolRegistry()
    task = _task("call_g2", CancelSignal())
    registry.register(task)
    assert registry.cancel_task(task.task_id, "racing in-window settle") is True
    assert registry.has_unharvested_settled() is True

    # The synchronous output already reports the outcome: no envelope may remain queued.
    registry.untrack("call_g2")

    assert registry.take_settled() == []
    assert registry.get_task(task.task_id) is None
    assert registry.has_tasks() is False


# -- ToolTask.tail_logs bounds ------------------------------------------------


def test_tail_logs_zero_returns_no_entries_not_the_whole_log() -> None:
    task = _task("call_t3")
    task.append_log("one")
    task.append_log("two")

    assert task.tail_logs(0) == []
    assert task.tail_logs(-3) == []
    # A fractional count truncates; the model can send any JSON number.
    fractional: Any = 1.9
    assert [entry.data for entry in task.tail_logs(fractional)] == ["two"]
    assert [entry.data for entry in task.tail_logs(2)] == ["one", "two"]

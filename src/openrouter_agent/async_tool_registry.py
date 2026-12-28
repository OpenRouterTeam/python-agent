"""Per-run registry of async tool tasks. Mirrors upstream `async-tool-registry.ts`.

Owns the in-process half of async tool support: identity, in-flight work, and
settled outcomes waiting to be delivered. It knows nothing about the tool loop
or concurrency pools. A task settles exactly once; the first writer wins.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from typing_extensions import Literal

from .cancellation import CancelSignal, RunAbortedError
from .tool_task import ToolTask, js_json, now_ms
from .tool_types import PendingAsyncTool

_LAST_LOG_CHARS = 200


@dataclass(frozen=True)
class SettledToolTask:
    """Outcome of a settled task, harvested by the engine at turn boundaries."""

    call_id: str
    task_id: str
    name: str
    status: Literal["completed", "failed", "cancelled", "timed_out"]
    duration_ms: int
    #: Set when `status` is "completed".
    result: Any = None
    #: Set otherwise.
    error: Optional[str] = None
    input: Optional[Dict[str, Any]] = None


def render_last_log(data: Any) -> str:
    """The short form of a log entry persisted as `PendingAsyncTool.last_log`."""
    text = data if isinstance(data, str) else js_json(data)
    return f"{text[:_LAST_LOG_CHARS]}…" if len(text) > _LAST_LOG_CHARS else text


class AsyncToolRegistry:
    def __init__(self) -> None:
        self._tasks: Dict[str, ToolTask] = {}
        self._settled: List[SettledToolTask] = []
        self._settle_waiters: List["asyncio.Future[None]"] = []
        # The event loop holds tasks weakly; keep trackers alive until they finish.
        self._trackers: "set[asyncio.Task[None]]" = set()

    def generate_task_id(self) -> str:
        return f"task_{uuid.uuid4()}"

    def register(self, task: ToolTask) -> None:
        """Make a task visible to steering, cancel, and snapshots during its grace window."""
        self._tasks[task.call_id] = task

    def untrack(self, call_id: str) -> None:
        """Forget a task that settled inside its grace window, including any settlement
        a racing cancel queued: the call yields a synchronous output instead."""
        self._tasks.pop(call_id, None)
        self._settled = [item for item in self._settled if item.call_id != call_id]

    def track_background(
        self, task: ToolTask, work: "asyncio.Future[Any]", *, timeout_ms: Optional[float] = None
    ) -> None:
        """Track an already-started task.

        `timeout_ms` bounds the task's total runtime from `task.started_at`, and
        settles it as `timed_out` even when the body ignores its signal.
        """
        self._tasks[task.call_id] = task
        timer: Optional[asyncio.TimerHandle] = None
        if timeout_ms is not None and timeout_ms > 0:

            def on_timeout() -> None:
                error = TimeoutError(f'Tool "{task.tool_name}" task timed out after {timeout_ms}ms')
                # Settling drops the controller reference, so capture it first.
                controller = task.controller
                self._settle(task.call_id, "timed_out", error=str(error))
                if controller is not None:
                    controller.abort(error)

            remaining = max(0.0, timeout_ms - (now_ms() - task.started_at))
            timer = asyncio.get_running_loop().call_later(remaining / 1000, on_timeout)

        async def follow() -> None:
            try:
                await asyncio.wait({work})
                if work.cancelled():
                    self._settle(task.call_id, "cancelled", error="Task cancelled")
                    return
                error = work.exception()
                if error is None:
                    self._settle(task.call_id, "completed", result=work.result())
                    return
                aborted = task.controller is not None and task.controller.aborted
                self._settle(task.call_id, "cancelled" if aborted else "failed", error=str(error))
            finally:
                if timer is not None:
                    timer.cancel()

        tracker = asyncio.get_running_loop().create_task(follow())
        self._trackers.add(tracker)
        tracker.add_done_callback(self._trackers.discard)

    def track_deferred(
        self,
        *,
        call_id: str,
        task_id: str,
        name: str,
        tool_fingerprint: Optional[str] = None,
        expires_at: Optional[int] = None,
        poll_after_ms: Optional[int] = None,
    ) -> ToolTask:
        """Track a deferred task. Identity only; the work lives outside the process."""
        task = ToolTask(
            task_id=task_id,
            call_id=call_id,
            tool_name=name,
            tool_fingerprint=tool_fingerprint,
            mode="defer",
            expires_at=expires_at,
            poll_after_ms=poll_after_ms,
        )
        self._tasks[call_id] = task
        return task

    def _settle(
        self,
        call_id: str,
        status: Literal["completed", "failed", "cancelled", "timed_out"],
        *,
        result: Any = None,
        error: Optional[str] = None,
    ) -> None:
        task = self._tasks.get(call_id)
        if task is None or task.status != "working":
            return
        task.status = "failed" if status == "timed_out" else status
        task.settled_at = now_ms()
        if status == "completed":
            task.result = result
        else:
            task.error = error
            task.append_log(error, "system")
        task.controller = None
        self._settled.append(
            SettledToolTask(
                call_id=call_id,
                task_id=task.task_id,
                name=task.tool_name,
                status=status,
                duration_ms=task.settled_at - task.started_at,
                result=result,
                error=error,
                input=task.input,
            )
        )
        waiters, self._settle_waiters = self._settle_waiters, []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)

    def take_settled(self) -> List[SettledToolTask]:
        """Harvest outcomes queued since the last call."""
        settled, self._settled = self._settled, []
        return settled

    def has_in_flight(self) -> bool:
        return any(task.mode != "defer" and task.status == "working" for task in self._tasks.values())

    def has_unharvested_settled(self) -> bool:
        return bool(self._settled)

    def has_tasks(self) -> bool:
        return bool(self._tasks)

    def get_task(self, task_id: str) -> Optional[ToolTask]:
        return next((task for task in self._tasks.values() if task.task_id == task_id), None)

    def find_by_call_id(self, call_id: str) -> Optional[ToolTask]:
        return self._tasks.get(call_id)

    def list_tasks(self) -> List[ToolTask]:
        return list(self._tasks.values())

    def append_log(self, call_id: str, data: Any, kind: str = "event") -> None:
        task = self._tasks.get(call_id)
        if task is not None:
            task.append_log(data, kind)

    def mark_working_as_orphaned(self) -> List[PendingAsyncTool]:
        """Mark in-flight background/agent tasks as orphaned (`on_run_end="detach"`)."""
        orphaned = [task for task in self._tasks.values() if task.mode != "defer" and task.status == "working"]
        for task in orphaned:
            task.orphaned = True
        return [self._describe(task) for task in orphaned]

    def snapshot(self) -> List[PendingAsyncTool]:
        """Every tracked task, settled ones included."""
        return [self._describe(task) for task in self._tasks.values()]

    @staticmethod
    def _describe(task: ToolTask) -> PendingAsyncTool:
        last_log = task.last_log
        return PendingAsyncTool(
            call_id=task.call_id,
            task_id=task.task_id,
            name=task.tool_name,
            mode=task.mode,
            status=task.status,
            started_at=task.started_at,
            expires_at=task.expires_at,
            poll_after_ms=task.poll_after_ms,
            orphaned=True if task.orphaned else None,
            tool_fingerprint=task.tool_fingerprint,
            last_log=None if last_log is None else {"at": last_log.at, "text": render_last_log(last_log.data)},
        )

    def send_to_task(self, task_id: str, message: Any) -> bool:
        """Steer a working task. Raises for deferred tasks: their work runs elsewhere."""
        task = self.get_task(task_id)
        if task is None or task.status != "working":
            return False
        if task.mode == "defer":
            raise ValueError(
                f'Task "{task_id}" is deferred — its work runs in an external system; '
                "deliver steering messages there instead."
            )
        task.send(message)
        return True

    def cancel_task(self, task_id: str, reason: Optional[str] = None) -> bool:
        """Settle a working task as cancelled and fire its signal.

        Local only for deferred tasks: the external system is not notified.
        """
        task = self.get_task(task_id)
        if task is None or task.status != "working":
            return False
        self._cancel(task, reason or f"Task {task_id} cancelled")
        return True

    def abort_all(self, reason: Optional[str] = None) -> None:
        """Cancel every in-flight background/agent task."""
        for task in list(self._tasks.values()):
            if task.mode != "defer" and task.status == "working":
                self._cancel(task, reason or "Run aborted")

    def _cancel(self, task: ToolTask, reason: str) -> None:
        controller: Optional[CancelSignal] = task.controller
        self._settle(task.call_id, "cancelled", error=reason)
        if controller is not None:
            controller.abort(RunAbortedError(reason))

    async def drain(self, timeout_ms: float) -> bool:
        """Wait until nothing is in flight or `timeout_ms` elapses. True when all settled."""
        deadline = time.monotonic() + timeout_ms / 1000
        while self.has_in_flight():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            waiter: "asyncio.Future[None]" = asyncio.get_running_loop().create_future()
            self._settle_waiters.append(waiter)
            await asyncio.wait({waiter}, timeout=remaining)
            if not waiter.done():
                self._settle_waiters.remove(waiter)
                return not self.has_in_flight()
        return True

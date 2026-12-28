"""Port of upstream `steering.test.ts`: messages sent into a running background tool."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from pydantic import BaseModel

from openrouter_agent import ToolTask, call_model, tool
from tests._fixtures import QueuedClient, text_response, tool_call_response


class Ok(BaseModel):
    ok: bool


def _task() -> ToolTask:
    return ToolTask(task_id="t1", call_id="c1", tool_name="x", mode="background")


def test_inbox_delivers_immediately_when_a_handler_is_registered() -> None:
    task = _task()
    received: List[Any] = []
    task.on_message(received.append)
    task.send("hello")
    assert received == ["hello"]


def test_inbox_queues_messages_sent_before_registration_and_flushes_in_order() -> None:
    task = _task()
    task.send("first")
    task.send("second")
    received: List[Any] = []
    task.on_message(received.append)
    assert received == ["first", "second"]
    task.send("third")
    assert received == ["first", "second", "third"]


async def test_send_to_task_delivers_a_message_into_a_running_background_body() -> None:
    received: List[Any] = []
    sent: List[bool] = []
    release = asyncio.Event()

    async def run(_params: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
        ctx["on_message"](received.append)
        await release.wait()
        return {"ok": True}

    steerable = tool(name="steerable", lifecycle="background", input_schema=dict, output_schema=Ok, grace_ms=0, run=run)

    async def steer_then_answer() -> Any:
        # This request follows the placeholder, so the task is in flight.
        [task] = result.get_async_tasks()
        assert task.status == "working"
        sent.append(result.send_to_task(task.task_id, "prioritize accuracy"))
        # Only settle the work after the steering message landed.
        release.set()
        yield {"type": "response.completed", "response": text_response("resp_2", "working")}

    client = QueuedClient(
        [
            tool_call_response("resp_1", "steerable", call_id="call_s"),
            steer_then_answer(),
            text_response("resp_3", "done"),
        ]
    )
    result = call_model(
        client,
        {"model": "test-model", "input": "go", "tools": [steerable], "async_tools": {"drain_timeout_ms": 5_000}},
    )

    assert await result.get_text() == "done"
    assert sent == [True]
    assert received == ["prioritize accuracy"]
    assert len(client.requests) == 3


async def test_send_to_task_returns_false_for_unknown_task_ids() -> None:
    noop = tool(
        name="noop", lifecycle="background", input_schema=dict, output_schema=Ok, run=lambda _params, _ctx: {"ok": True}
    )
    result = call_model(
        QueuedClient([text_response("resp_1", "no tools")]),
        {"model": "test-model", "input": "hi", "tools": [noop]},
    )
    await result.get_text()
    assert result.send_to_task("task_nope", "hello") is False

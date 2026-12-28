"""The `task` tool's steer, result, and cancel actions, and its error paths.
Ports `task-tool-actions.test.ts`."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel

from openrouter_agent import call_model, tool
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response
from tests._scripted_client import ScriptedClient, envelopes_in, json_output_of, task_call, task_id_of, until


class Empty(BaseModel):
    pass


class Job(BaseModel):
    job: str


class Output(BaseModel):
    output: str


class Ok(BaseModel):
    ok: bool


class ControlledTool:
    """A background tool that logs once, records steering, then blocks until settled."""

    def __init__(self) -> None:
        self.steered: List[Any] = []
        self.gate = asyncio.Event()
        self.output = "finished"
        self.error: Optional[Exception] = None

        async def run(params: Job, ctx: Any) -> Any:
            ctx["on_message"](self.steered.append)
            yield {"step": "working"}
            await self.gate.wait()
            if self.error is not None:
                raise self.error
            yield {"output": self.output}

        self.tool = tool(
            name="worker", lifecycle="background", input_schema=Job, output_schema=Output, grace_ms=0, run=run
        )

    def finish(self, request: Any) -> Any:
        self.gate.set()
        return text_response("r3", "done")


START = tool_call_response("r1", "worker", call_id="call_start", arguments='{"job":"j1"}')
FINAL = text_response("r4", "final")


async def drive(worker: ControlledTool, **arguments: Any) -> Dict[str, Any]:
    """Start the worker, make one task call while it runs, settle it. Returns the answer."""
    client = ScriptedClient([START, task_call("call_start", **arguments), worker.finish, FINAL])

    text = await call_model(client, {"model": "m", "input": "go", "tools": [worker.tool]}).get_text()

    assert text == "final"
    assert len(client.requests) == 4
    answer = json_output_of(client.requests[2], "call_task")
    if "taskId" in answer:
        assert answer["taskId"] == task_id_of(client.requests[2], "call_start")
    return answer


async def drive_settled(worker: ControlledTool, status: str, **arguments: Any) -> Dict[str, Any]:
    """Settle the worker while a request is in flight, then have that response ask about it:
    the task is settled but its envelope has not been delivered yet."""

    async def settle_then_ask(request: Any) -> Any:
        worker.gate.set()
        await until(lambda: result.get_async_tasks()[0].status == status)
        assert envelopes_in(request) == []
        return task_call("call_start", **arguments)(request)

    client = ScriptedClient([START, settle_then_ask, text_response("r3", "done")])
    result = call_model(client, {"model": "m", "input": "go", "tools": [worker.tool]})

    assert await result.get_text() == "done"
    assert len(client.requests) == 3
    # Asking does not consume the outcome: it is still delivered, once.
    assert [envelope["status"] for envelope in envelopes_in(client.requests[2])] == [status]
    return json_output_of(client.requests[2], "call_task")


# -- steer ---------------------------------------------------------------------


async def test_steer_delivers_the_message_to_the_body_and_confirms() -> None:
    worker = ControlledTool()

    answer = await drive(worker, action="steer", message="prioritize speed")

    assert answer == {"taskId": answer["taskId"], "steered": True}
    assert answer["taskId"].startswith("task_")
    assert worker.steered == ["prioritize speed"]


async def test_steer_without_a_message_is_an_error_output() -> None:
    worker = ControlledTool()

    answer = await drive(worker, action="steer")

    assert answer == {"error": "action 'steer' requires a non-empty `message`"}
    assert worker.steered == []


async def test_a_deferred_task_is_not_steerable() -> None:
    async def run(params: Any, ctx: Any) -> Any:
        return ctx["defer"]("ext_1")

    deferred = tool(name="external_job", lifecycle="deferred", input_schema=Empty, output_schema=Ok, run=run)
    state = MemoryStateAccessor()
    request = {"model": "m", "tools": [deferred], "state": state}
    first = QueuedClient([tool_call_response("r1", "external_job", call_id="call_d")])
    await call_model(first, {**request, "input": "start"}).get_state()

    second = QueuedClient(
        [
            tool_call_response(
                "r2",
                "task",
                call_id="call_task",
                arguments='{"taskId":"ext_1","action":"steer","message":"hurry"}',
            ),
            text_response("r3", "ok"),
        ]
    )
    assert await call_model(second, {**request, "input": "steer it"}).get_text() == "ok"

    answer = json_output_of(second.requests[1], "call_task")
    assert answer["error"] == "not_steerable"
    assert "external system" in answer["hint"]


# -- result --------------------------------------------------------------------


async def test_result_of_a_working_task_is_its_status_view() -> None:
    answer = await drive(ControlledTool(), action="result")

    assert (answer["status"], answer["toolName"]) == ("working", "worker")
    assert "result" not in answer


async def test_result_of_a_settled_task_is_returned_before_delivery() -> None:
    worker = ControlledTool()
    worker.output = "the answer"

    answer = await drive_settled(worker, "completed", action="result")

    assert (answer["status"], answer["result"]) == ("completed", {"output": "the answer"})


async def test_result_of_a_failed_task_is_its_error() -> None:
    worker = ControlledTool()
    worker.error = RuntimeError("gpu on fire")

    answer = await drive_settled(worker, "failed", action="result")

    assert (answer["status"], answer["error"]) == ("failed", "gpu on fire")


# -- cancel --------------------------------------------------------------------


async def test_cancel_fires_the_body_signal_and_delivers_a_cancellation() -> None:
    aborts: List[Any] = []

    async def run(params: Any, ctx: Any) -> Any:
        await ctx["signal"].wait()
        aborts.append(ctx["signal"].reason)
        raise RuntimeError("aborted")

    cancellable = tool(
        name="cancellable", lifecycle="background", input_schema=Empty, output_schema=Ok, grace_ms=0, run=run
    )
    client = ScriptedClient(
        [
            tool_call_response("r1", "cancellable", call_id="call_start"),
            task_call("call_start", action="cancel", reason="no longer needed"),
            text_response("r3", "cancelled it"),
        ]
    )
    result = call_model(client, {"model": "m", "input": "go", "tools": [cancellable]})

    assert await result.get_text() == "cancelled it"

    task_id = task_id_of(client.requests[1], "call_start")
    assert json_output_of(client.requests[2], "call_task") == {"taskId": task_id, "status": "cancelled"}
    assert [str(reason) for reason in aborts] == ["no longer needed"]
    assert [task.status for task in result.get_async_tasks()] == ["cancelled"]
    # Once: the body's own later failure does not settle the task a second time.
    assert envelopes_in(client.requests[2]) == [
        {
            "type": "tool_task_result",
            "tool": "cancellable",
            "taskId": task_id,
            "callId": "call_start",
            "status": "cancelled",
            "error": "no longer needed",
        }
    ]


async def test_a_settled_task_is_not_cancellable() -> None:
    answer = await drive_settled(ControlledTool(), "completed", action="cancel")

    assert answer["error"] == "not_cancellable"
    assert "settled" in answer["hint"]


# -- validation and error paths -------------------------------------------------


async def test_an_invalid_action_is_an_error_output() -> None:
    answer = await drive(ControlledTool(), action="explode")

    assert list(answer) == ["error"]
    assert "action" in answer["error"]


class Depth(BaseModel):
    depth: float


async def raising_check(params: Any, turn_context: Any) -> Any:
    raise RuntimeError("check handler blew up")


async def depth_check(params: Depth, turn_context: Any) -> Any:
    return {"gotDepth": params.depth}


@pytest.mark.parametrize(
    ("check", "arguments", "expected_error"),
    [
        pytest.param(
            {"schema": Depth, "execute": depth_check}, {"params": {"depth": "not-a-number"}}, "depth", id="bad-params"
        ),
        pytest.param({"execute": raising_check}, {}, "check handler blew up", id="raising-handler"),
    ],
)
async def test_a_failing_custom_check_is_an_error_output(check: Any, arguments: Any, expected_error: str) -> None:
    gate = asyncio.Event()

    async def run(params: Any, ctx: Any) -> Dict[str, bool]:
        await gate.wait()
        return {"ok": True}

    checked = tool(
        name="checked",
        lifecycle="background",
        input_schema=Empty,
        output_schema=Ok,
        grace_ms=0,
        check=check,
        run=run,
    )

    def finish(request: Any) -> Any:
        gate.set()
        return text_response("r3", "done")

    client = ScriptedClient(
        [
            tool_call_response("r1", "checked", call_id="call_start"),
            task_call("call_start", **arguments),
            finish,
            FINAL,
        ]
    )

    assert await call_model(client, {"model": "m", "input": "go", "tools": [checked]}).get_text() == "final"

    answer = json_output_of(client.requests[2], "call_task")
    assert list(answer) == ["error"]
    assert expected_error in answer["error"]

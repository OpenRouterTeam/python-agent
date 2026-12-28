"""Engine paths upstream covers only through private methods: interruption, live context
updates, and async tools that run outside a round (approval pauses and resumes)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from openrouter_agent import call_model, tool
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    make_response,
    message_item,
    text_response,
    tool_call_response,
)


class Out(BaseModel):
    value: int


async def test_an_interruption_flag_stops_the_loop_and_saves_the_partial_response() -> None:
    """`checkForInterruption`: another process sets `interrupted_by` while the model responds."""
    executed: List[str] = []

    class LateFlag(MemoryStateAccessor):
        """Raises the flag once the first response is saved, as a concurrent writer would."""

        async def load(self) -> Any:
            loaded = await super().load()
            return replace(loaded, interrupted_by="new-request") if loaded and loaded.messages else loaded

    accessor = LateFlag()
    look = tool(name="look", input_schema=dict, execute=lambda params, ctx: executed.append("look"))
    client = QueuedClient(
        [make_response("r1", [message_item("think"), message_item("ing"), function_call_item("call_1", "look")])]
    )

    result = call_model(client, {"model": "m", "input": "go", "tools": [look], "state": accessor})
    response = await result.get_response()

    assert response["id"] == "r1"
    assert executed == []
    assert len(client.requests) == 1
    assert accessor.stored is not None and accessor.stored.status == "interrupted"
    partial = accessor.stored.partial_response
    assert partial is not None and partial.text == "thinking"
    assert [call.id for call in partial.tool_calls or []] == ["call_1"]


async def test_context_updates_are_streamed_while_the_tool_still_runs() -> None:
    seen_first = asyncio.Event()

    async def count(params: Any, ctx: Any) -> Dict[str, Any]:
        ctx["set_context"]({"n": 1})
        await seen_first.wait()
        ctx["set_context"]({"n": 2})
        return {}

    counter = tool(name="count", input_schema=dict, context_schema=dict, execute=count)
    client = QueuedClient([tool_call_response("r1", "count"), text_response("r2", "done")])
    result = call_model(client, {"model": "m", "input": "go", "tools": [counter], "context": {"count": {"n": 0}}})

    snapshots = []
    async for snapshot in result.get_context_updates():
        snapshots.append(snapshot)
        seen_first.set()
    assert snapshots == [{"count": {"n": 1}}, {"count": {"n": 2}}]
    assert await result.get_text() == "done"


async def test_context_updates_end_without_a_context_option() -> None:
    result = call_model(QueuedClient([text_response("r1", "hi")]), {"model": "m", "input": "go"})
    assert [snapshot async for snapshot in result.get_context_updates()] == []


async def test_background_work_is_awaited_when_it_runs_during_an_approval_resume() -> None:
    """`settleAsyncInvocationAsUnsent`: no round to unblock, so no placeholder either."""

    async def run(params: Any, ctx: Any) -> Dict[str, int]:
        return {"value": 7}

    job = tool(
        name="job",
        input_schema=dict,
        output_schema=Out,
        lifecycle="background",
        grace_ms=0,
        require_approval=True,
        run=run,
    )
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", "job", call_id="call_1"), text_response("r2", "done")])
    request = {"model": "m", "tools": [job], "state": state}
    assert await call_model(client, {**request, "input": "go"}).requires_approval() is True

    result = call_model(client, {**request, "input": [], "approve_tool_calls": ["call_1"]})
    assert await result.get_text() == "done"
    assert client.requests[1]["input"][-1]["output"] == '{"value":7}'
    assert result.get_async_tasks() == []


async def test_background_work_times_out_during_an_approval_resume() -> None:
    never = asyncio.Event()
    signals: List[Any] = []

    async def run(params: Any, ctx: Any) -> None:
        signals.append(ctx["signal"])
        await never.wait()

    job = tool(
        name="job",
        input_schema=dict,
        output_schema=Out,
        lifecycle="background",
        timeout_ms=10,
        require_approval=True,
        run=run,
    )
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", "job", call_id="call_1"), text_response("r2", "done")])
    request = {"model": "m", "tools": [job], "state": state}
    await call_model(client, {**request, "input": "go"}).requires_approval()

    await call_model(client, {**request, "input": [], "approve_tool_calls": ["call_1"]}).get_text()
    output = json.loads(client.requests[1]["input"][-1]["output"])
    assert output == {"error": 'Tool "job" timed out after 10ms'}
    assert [signal.aborted for signal in signals] == [True]
    never.set()


async def test_a_deferred_call_approved_on_resume_sends_its_placeholder_and_stays_resolvable() -> None:
    review = tool(
        name="review",
        input_schema=dict,
        output_schema=Out,
        lifecycle="deferred",
        require_approval=True,
        run=lambda params, ctx: ctx["defer"]("ticket-1"),
    )
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", "review", call_id="call_1"), text_response("r2", "waiting")])
    request = {"model": "m", "tools": [review], "state": state}
    await call_model(client, {**request, "input": "go"}).requires_approval()

    result = call_model(client, {**request, "input": [], "approve_tool_calls": ["call_1"]})
    assert await result.get_text() == "waiting"
    placeholder = json.loads(client.requests[1]["input"][-1]["output"])
    assert (placeholder["status"], placeholder["taskId"]) == ("pending", "ticket-1")

    await review.resolve(client, state=state, task_id="ticket-1", output={"value": 3})  # type: ignore[attr-defined]
    assert state.stored is not None
    assert '"result":{"value":3}' in state.stored.messages[-1]["content"]
    assert [(t.task_id, t.status) for t in state.stored.pending_async_tools or []] == [("ticket-1", "completed")]


async def test_a_failing_state_save_names_the_cause() -> None:
    class Broken(MemoryStateAccessor):
        async def save(self, state: Any) -> None:
            raise OSError("disk full")

    result = call_model(QueuedClient([]), {"model": "m", "input": "go", "state": Broken()})
    with pytest.raises(RuntimeError, match="Failed to persist conversation state: disk full"):
        await result.get_text()


async def test_get_state_requires_a_state_accessor() -> None:
    result = call_model(QueuedClient([text_response("r1", "hi")]), {"model": "m", "input": "go"})
    with pytest.raises(RuntimeError, match="State not initialized"):
        await result.get_state()


async def test_approving_a_call_whose_tool_is_gone_reports_it_to_the_model() -> None:
    gated = tool(name="gated", input_schema=dict, require_approval=True, execute=lambda params, ctx: {})
    other = tool(name="other", input_schema=dict, execute=lambda params, ctx: {})
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", "gated", call_id="call_1"), text_response("r2", "ok")])
    await call_model(client, {"model": "m", "input": "go", "tools": [gated], "state": state}).requires_approval()

    request = {"model": "m", "input": [], "tools": [other], "state": state, "approve_tool_calls": ["call_1"]}
    assert await call_model(client, request).get_text() == "ok"
    assert client.requests[1]["input"][-1]["output"] == '{"error":"Tool not found or not executable"}'

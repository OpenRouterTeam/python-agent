"""Per-tool signals, timeouts, and concurrency limits. Ports `tool-cancellation.test.ts`.

Upstream paces bodies with timers; these gate on events, so the only real time
spent is the deadlines under test.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from openrouter_agent import CancelSignal, call_model, mark_mcp, tool
from openrouter_agent.model_result import ToolTimeoutError
from tests._fixtures import MemoryStateAccessor, function_call_item, make_response, text_response, tool_call_response
from tests._scripted_client import ScriptedClient, envelopes_in, json_output_of, output_of, until


class Empty(BaseModel):
    pass


class Item(BaseModel):
    id: int


class Ok(BaseModel):
    ok: bool


def calls(name: str, *ids: int) -> Dict[str, Any]:
    return make_response("r1", [function_call_item(f"c{i}", name, json.dumps({"id": i})) for i in ids])


# -- cancellation and timeouts ------------------------------------------------


async def test_execute_receives_an_unaborted_signal_and_its_call_id() -> None:
    seen: List[Any] = []

    async def execute(params: Any, ctx: Any) -> Dict[str, bool]:
        seen.append((type(ctx["signal"]), ctx["signal"].aborted, ctx["call_id"]))
        return {"ok": True}

    probe = tool(name="probe", input_schema=Empty, execute=execute)
    client = ScriptedClient([tool_call_response("r1", "probe", call_id="call_1"), text_response("r2", "done")])

    await call_model(client, {"model": "m", "input": "go", "tools": [probe]}).get_response()

    assert seen == [(CancelSignal, False, "call_1")]


async def test_timeout_ms_yields_a_tool_timeout_output_and_the_loop_continues() -> None:
    signals: List[CancelSignal] = []

    async def execute(params: Any, ctx: Any) -> None:
        signals.append(ctx["signal"])
        await asyncio.Event().wait()  # ignores its signal

    slow = tool(name="slow", input_schema=Empty, timeout_ms=30, execute=execute)
    client = ScriptedClient([tool_call_response("r1", "slow", call_id="call_slow"), text_response("r2", "done")])

    response = await asyncio.wait_for(
        call_model(client, {"model": "m", "input": "go", "tools": [slow]}).get_response(), 2
    )

    assert response["id"] == "r2"
    assert [signal.aborted for signal in signals] == [True]
    assert isinstance(signals[0].reason, ToolTimeoutError)
    assert json_output_of(client.requests[1], "call_slow") == {
        "error": 'Tool "slow" timed out after 30ms',
        "code": "tool_timeout",
    }


async def test_run_level_tool_timeout_ms_is_the_default_and_a_tool_overrides_it() -> None:
    default_fired = asyncio.Event()

    async def inherit(params: Any, ctx: Any) -> None:
        await ctx["signal"].wait()
        default_fired.set()

    async def override(params: Any, ctx: Any) -> Dict[str, bool]:
        # Finishes only after the run default expired for its neighbour.
        await default_fired.wait()
        return {"ok": True}

    tools = [
        tool(name="inherits", input_schema=Empty, execute=inherit),
        tool(name="overrides", input_schema=Empty, timeout_ms=10_000, execute=override),
    ]
    client = ScriptedClient(
        [
            make_response(
                "r1", [function_call_item("call_default", "inherits"), function_call_item("call_own", "overrides")]
            ),
            text_response("r2", "done"),
        ]
    )

    run = call_model(client, {"model": "m", "input": "go", "tools": tools, "tool_timeout_ms": 20})
    await asyncio.wait_for(run.get_response(), 2)

    assert json_output_of(client.requests[1], "call_default")["code"] == "tool_timeout"
    assert json_output_of(client.requests[1], "call_own") == {"ok": True}


class WaitsForAbort:
    """A tool body that blocks until its signal fires, then fails."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.abort_reasons: List[Any] = []

    async def __call__(self, params: Any, ctx: Any) -> None:
        signal = ctx["signal"]
        signal.add_listener(lambda: self.abort_reasons.append(signal.reason))
        self.started.set()
        await signal.wait()
        raise RuntimeError("body stopped")


async def test_aborting_the_run_signal_mid_round_aborts_the_tool_signal() -> None:
    body = WaitsForAbort()
    waiting = tool(name="waiting", input_schema=Empty, execute=body)
    client = ScriptedClient([tool_call_response("r1", "waiting")])
    controller = CancelSignal()
    reason = RuntimeError("user cancelled")

    run = asyncio.ensure_future(
        call_model(client, {"model": "m", "input": "go", "tools": [waiting], "signal": controller}).get_response()
    )
    await asyncio.wait_for(body.started.wait(), 1)
    controller.abort(reason)

    with pytest.raises(RuntimeError) as caught:
        await asyncio.wait_for(run, 1)
    assert caught.value is reason
    assert body.abort_reasons == [reason]
    assert len(client.requests) == 1


async def test_cancel_aborts_in_flight_tool_signals() -> None:
    body = WaitsForAbort()
    hanging = tool(name="hanging", input_schema=Empty, execute=body)
    client = ScriptedClient([tool_call_response("r1", "hanging")])
    result = call_model(client, {"model": "m", "input": "go", "tools": [hanging]})

    response = asyncio.ensure_future(result.get_response())
    await asyncio.wait_for(body.started.wait(), 1)
    await asyncio.wait_for(result.cancel(), 1)

    # Upstream's getter rejects with an ordinary error. Here cancel() also cancels the
    # run task, so its getters raise CancelledError (accepted Python divergence).
    with pytest.raises(asyncio.CancelledError):
        await response
    assert [str(reason) for reason in body.abort_reasons] == ["Cancelled via ModelResult.cancel()"]
    assert len(client.requests) == 1


# -- concurrency ---------------------------------------------------------------


class Turnstile:
    """Counts overlapping bodies. Each blocks until `expected` have been active at once, so
    too little parallelism hangs (and times out) and too much shows in `peak`."""

    def __init__(self, expected: int) -> None:
        self.expected = expected
        self.active = self.peak = 0
        self.log: List[str] = []
        self.full = asyncio.Event()

    async def __call__(self, params: Item, ctx: Any = None) -> Dict[str, int]:
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.log.append(f"start {params.id}")
        if self.active == self.expected:
            self.full.set()
        await self.full.wait()
        for _ in range(3):  # give a wrongly admitted body the chance to overlap
            await asyncio.sleep(0)
        self.active -= 1
        self.log.append(f"end {params.id}")
        return {"id": params.id}


async def test_round_concurrency_caps_simultaneous_executions() -> None:
    body = Turnstile(expected=2)
    counting = tool(name="counting", input_schema=Item, execute=body)
    client = ScriptedClient([calls("counting", 1, 2, 3, 4), text_response("r2", "done")])

    run = call_model(client, {"model": "m", "input": "go", "tools": [counting], "tool_concurrency": 2})
    await asyncio.wait_for(run.get_response(), 2)

    assert body.peak == 2
    assert [json_output_of(client.requests[1], f"c{i}") for i in (1, 2, 3, 4)] == [{"id": i} for i in (1, 2, 3, 4)]


async def test_rounds_are_unbounded_by_default() -> None:
    body = Turnstile(expected=3)
    counting = tool(name="counting", input_schema=Item, execute=body)
    client = ScriptedClient([calls("counting", 1, 2, 3), text_response("r2", "done")])

    await asyncio.wait_for(call_model(client, {"model": "m", "input": "go", "tools": [counting]}).get_response(), 2)

    assert body.peak == 3


async def test_max_concurrency_caps_one_tool_and_preserves_output_order() -> None:
    body = Turnstile(expected=1)
    limited = tool(name="limited", input_schema=Item, max_concurrency=1, execute=body)
    client = ScriptedClient([calls("limited", 1, 2), text_response("r2", "done")])

    await asyncio.wait_for(call_model(client, {"model": "m", "input": "go", "tools": [limited]}).get_response(), 2)

    assert body.log == ["start 1", "end 1", "start 2", "end 2"]
    outputs = [item for item in client.requests[1]["input"] if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["c1", "c2"]


async def test_background_tool_with_max_concurrency_one_does_not_deadlock_on_its_own_gate() -> None:
    body = Turnstile(expected=1)
    limited = tool(
        name="bg_limited",
        lifecycle="background",
        input_schema=Item,
        output_schema=Item,
        max_concurrency=1,
        grace_ms=0,
        run=body,
    )

    async def both_running(request: Any) -> Any:
        await until(lambda: all(task.status == "completed" for task in result.get_async_tasks()))
        return text_response("r2", "both running")

    client = ScriptedClient([calls("bg_limited", 1, 2), both_running, text_response("r3", "done")])
    result = call_model(client, {"model": "m", "input": "go", "tools": [limited]})

    assert await asyncio.wait_for(result.get_text(), 3) == "done"

    assert body.log == ["start 1", "end 1", "start 2", "end 2"]
    assert [(e["callId"], e["result"]) for e in envelopes_in(client.requests[2])] == [
        ("c1", {"id": 1}),
        ("c2", {"id": 2}),
    ]


async def test_the_gate_is_released_when_a_tool_raises() -> None:
    ran: List[int] = []

    async def execute(params: Item, ctx: Any) -> Dict[str, int]:
        ran.append(params.id)
        if params.id == 1:
            raise RuntimeError("boom")
        return {"id": params.id}

    flaky = tool(name="flaky", input_schema=Item, max_concurrency=1, execute=execute)
    client = ScriptedClient([calls("flaky", 1, 2), text_response("r2", "done")])

    await asyncio.wait_for(call_model(client, {"model": "m", "input": "go", "tools": [flaky]}).get_response(), 2)

    assert ran == [1, 2]
    assert json_output_of(client.requests[1], "c1") == {"error": "boom"}
    assert json_output_of(client.requests[1], "c2") == {"id": 2}


# -- deadlines on an approval resume -------------------------------------------


async def assert_times_out_on_resume(gated: Any, signals: List[CancelSignal], **options: Any) -> None:
    """Pause on `gated`, approve it, and check that its 30ms deadline fires in the resume."""
    name = gated["function"]["name"]
    state = MemoryStateAccessor()
    client = ScriptedClient([tool_call_response("r1", name, call_id="call_appr"), text_response("r2", "timed out")])
    request = {"model": "m", "input": "go", "tools": [gated], "state": state, **options}

    pending = await call_model(client, request).get_pending_tool_calls()
    assert [call.id for call in pending] == ["call_appr"]
    assert signals == []

    resumed = call_model(client, {**request, "approve_tool_calls": ["call_appr"]})
    assert await asyncio.wait_for(resumed.get_text(), 2) == "timed out"

    assert [signal.aborted for signal in signals] == [True]
    assert len(client.requests) == 2
    assert f'Tool \\"{name}\\" timed out after 30ms' in output_of(client.requests[1], "call_appr")


async def test_resuming_an_approved_tool_enforces_its_timeout() -> None:
    signals: List[CancelSignal] = []

    async def execute(params: Any, ctx: Any) -> None:
        signals.append(ctx["signal"])
        await ctx["signal"].wait()
        raise ctx["signal"].reason

    gated = tool(name="slow_approved", input_schema=Empty, require_approval=True, timeout_ms=30, execute=execute)

    await assert_times_out_on_resume(gated, signals)


async def test_resuming_an_approved_tool_enforces_the_run_level_timeout() -> None:
    signals: List[CancelSignal] = []

    async def execute(params: Any, ctx: Any) -> None:
        signals.append(ctx["signal"])
        await asyncio.Event().wait()  # ignores its signal and never settles

    gated = tool(name="hanging_approved", input_schema=Empty, require_approval=True, execute=execute)

    await assert_times_out_on_resume(gated, signals, tool_timeout_ms=30)


async def test_resuming_an_approved_background_tool_enforces_its_timeout() -> None:
    signals: List[CancelSignal] = []

    async def run(params: Any, ctx: Any) -> None:
        signals.append(ctx["signal"])
        await asyncio.Event().wait()

    gated = tool(
        name="bg_approved",
        lifecycle="background",
        input_schema=Empty,
        output_schema=Ok,
        require_approval=True,
        timeout_ms=30,
        run=run,
    )

    await assert_times_out_on_resume(gated, signals)


async def test_tool_timeout_aborts_the_signal_an_mcp_tool_forwards_to_its_client() -> None:
    """Upstream drives `wrapMcpTool`. That package is out of scope here, so a tool branded
    with `mark_mcp` stands in for the wrapper and forwards its signal the same way."""
    forwarded: List[CancelSignal] = []

    async def call_tool(arguments: Any, *, signal: CancelSignal) -> None:
        forwarded.append(signal)
        await signal.wait()
        raise signal.reason

    async def execute(params: Any, ctx: Any) -> None:
        await call_tool(params, signal=ctx["signal"])

    wrapped = mark_mcp(tool(name="slow_mcp", input_schema=Empty, execute=execute))
    client = ScriptedClient([tool_call_response("r1", "slow_mcp"), text_response("r2", "mcp timed out")])

    run = call_model(client, {"model": "m", "input": "go", "tools": [wrapped], "tool_timeout_ms": 30})
    assert await asyncio.wait_for(run.get_text(), 2) == "mcp timed out"

    assert [signal.aborted for signal in forwarded] == [True]

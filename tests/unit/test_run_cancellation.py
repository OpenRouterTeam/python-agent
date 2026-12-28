"""Run-level cancellation and per-request timeouts. Ports `run-cancellation.test.ts`.

Upstream composes {run signal, timeoutMs} into the AbortSignal of each dispatch.
Python cancels coroutines instead: the engine races each request against the run
signal and cancels it, and never hands the signal to the SDK. The SDK therefore
keeps wiring `timeout_ms` itself, so upstream's composition cases assert that
every request still carries it.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from openrouter_agent import CancelSignal, RunAbortedError, call_model, tool
from tests._fixtures import text_response, tool_call_response
from tests._scripted_client import ScriptedClient


class EchoInput(BaseModel):
    value: str


class EchoOutput(BaseModel):
    echoed: str


def echo_tool(on_execute: Any = None) -> Dict[str, Any]:
    async def execute(params: EchoInput, ctx: Any) -> Dict[str, str]:
        if on_execute is not None:
            on_execute()
        return {"echoed": params.value}

    return tool(name="echo", input_schema=EchoInput, output_schema=EchoOutput, execute=execute)


ECHO_CALL = tool_call_response("r1", "echo", arguments='{"value":"a"}')


class StalledProvider:
    """A request that never resolves; records that it started and was cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = 0

    async def __call__(self, request: Any) -> Any:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


# -- run-level signal ---------------------------------------------------------


async def test_an_unfired_signal_leaves_the_run_alone_and_is_not_sent_to_the_sdk() -> None:
    client = ScriptedClient([ECHO_CALL, text_response("r2", "done")])
    signal = CancelSignal()

    text = await call_model(client, {"model": "m", "input": "go", "tools": [echo_tool()], "signal": signal}).get_text()

    assert text == "done"
    assert len(client.requests) == 2
    assert ["signal" in request for request in client.requests] == [False, False]
    assert signal.aborted is False


@pytest.mark.parametrize("completed_requests", [0, 1])
async def test_the_signal_covers_every_dispatch(completed_requests: int) -> None:
    stalled = StalledProvider()
    client = ScriptedClient([*[ECHO_CALL][:completed_requests], stalled])
    signal = CancelSignal()
    reason = RuntimeError("stop")

    run = asyncio.ensure_future(
        call_model(client, {"model": "m", "input": "go", "tools": [echo_tool()], "signal": signal}).get_text()
    )
    await asyncio.wait_for(stalled.started.wait(), 1)
    signal.abort(reason)

    with pytest.raises(RuntimeError) as caught:
        await asyncio.wait_for(run, 1)
    assert caught.value is reason
    assert stalled.cancelled == 1
    assert len(client.requests) == completed_requests + 1


async def test_a_pre_aborted_signal_fails_the_run_before_any_dispatch() -> None:
    client = ScriptedClient([])
    signal = CancelSignal()
    reason = RuntimeError("cancelled before start")
    signal.abort(reason)

    with pytest.raises(RuntimeError) as caught:
        await call_model(client, {"model": "m", "input": "go", "signal": signal}).get_text()

    assert caught.value is reason
    assert client.requests == []


async def test_aborting_between_requests_stops_the_loop_with_the_abort_reason() -> None:
    client = ScriptedClient([ECHO_CALL])
    signal = CancelSignal()
    reason = RuntimeError("operator cancelled")
    aborting = echo_tool(on_execute=lambda: signal.abort(reason))

    with pytest.raises(RuntimeError) as caught:
        await call_model(client, {"model": "m", "input": "go", "tools": [aborting], "signal": signal}).get_text()

    assert caught.value is reason
    assert len(client.requests) == 1


async def test_aborting_mid_request_fails_fast_on_a_stalled_provider() -> None:
    stalled = StalledProvider()
    signal = CancelSignal()
    reason = RuntimeError("stalled; giving up")

    run = asyncio.ensure_future(
        call_model(ScriptedClient([stalled]), {"model": "m", "input": "go", "signal": signal}).get_text()
    )
    await asyncio.wait_for(stalled.started.wait(), 1)
    signal.abort(reason)

    with pytest.raises(RuntimeError) as caught:
        await asyncio.wait_for(run, 1)
    assert caught.value is reason
    assert stalled.cancelled == 1


async def test_a_plain_asyncio_event_works_as_the_signal() -> None:
    """Python-only: an Event carries no reason, so the run raises `RunAbortedError`."""
    stalled = StalledProvider()
    signal = asyncio.Event()

    run = asyncio.ensure_future(
        call_model(ScriptedClient([stalled]), {"model": "m", "input": "go", "signal": signal}).get_text()
    )
    await asyncio.wait_for(stalled.started.wait(), 1)
    signal.set()

    with pytest.raises(RunAbortedError, match="^This operation was aborted$"):
        await asyncio.wait_for(run, 1)
    assert stalled.cancelled == 1


# -- per-request timeout_ms ---------------------------------------------------


async def test_timeout_ms_alone_passes_through_untouched() -> None:
    client = ScriptedClient([text_response("r1", "ok")])

    await call_model(client, {"model": "m", "input": "go"}, {"timeout_ms": 5000}).get_text()

    assert client.requests[0]["timeout_ms"] == 5000
    assert "signal" not in client.requests[0]


async def test_timeout_ms_still_bounds_a_request_when_a_run_signal_is_present() -> None:
    async def sdk_timeout(request: Any) -> Any:
        # The SDK's own wiring: it applies the `timeout_ms` it was given.
        await asyncio.wait_for(asyncio.Event().wait(), request["timeout_ms"] / 1000)

    signal = CancelSignal()
    run = call_model(ScriptedClient([sdk_timeout]), {"model": "m", "input": "go", "signal": signal}, {"timeout_ms": 10})

    with pytest.raises(asyncio.TimeoutError):
        await run.get_text()
    assert signal.aborted is False


async def test_the_timeout_budget_is_per_dispatch_not_shared_across_turns() -> None:
    budgets: List[Any] = []

    def slow(response: Any) -> Any:
        async def step(request: Any) -> Any:
            budgets.append(request["timeout_ms"])
            # Each request uses 75% of the budget, so a timer shared by the run would fire.
            await asyncio.sleep(0.015)
            return response

        return step

    client = ScriptedClient([slow(ECHO_CALL), slow(text_response("r2", "done"))])

    text = await call_model(
        client,
        {"model": "m", "input": "go", "tools": [echo_tool()], "signal": CancelSignal()},
        {"timeout_ms": 20},
    ).get_text()

    assert text == "done"
    assert budgets == [20, 20]

"""Port of upstream `tests/unit/get-usage.test.ts` (`ModelResult.getUsage()`, #97).

`get_response()` returns only the final round's response, so in a multi-round
tool loop the tool-call generations' tokens were unreachable without a hook.
`get_usage()` sums every model call the run made, works without hooks, agrees
with `SessionEnd.total_usage`, and never raises.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

import pytest

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, tool
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    text_response,
    tool_call_response,
)


def _usage(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 25},
        "output_tokens": 50,
        "output_tokens_details": {"reasoning_tokens": 10},
        "total_tokens": 150,
        "cost": 0.002,
    }
    base.update(overrides)
    return base


def _echo_tool() -> Dict[str, Any]:
    return tool(name="echo", input_schema=dict, execute=lambda params, _ctx: {"echoed": params})


def _round_two_usage() -> Dict[str, Any]:
    return _usage(input_tokens=200, output_tokens=100, total_tokens=300, cost=0.003)


async def test_sums_usage_across_every_round_of_a_multi_round_tool_loop() -> None:
    client = QueuedClient(
        [
            tool_call_response("r1", "echo", usage=_usage()),
            text_response("r2", "done", usage=_round_two_usage()),
        ]
    )
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()]})

    final = await result.get_response()
    usage = await result.get_usage()

    assert usage == {
        "model_calls": 2,
        "input_tokens": 300,
        "output_tokens": 150,
        "total_tokens": 450,
        "cached_tokens": 50,
        "reasoning_tokens": 20,
        "cost": pytest.approx(0.005),
    }
    # The gap this closes: the final response alone reports only round 2.
    assert final["usage"]["total_tokens"] == 300


async def test_awaits_run_completion_without_awaiting_get_response_first() -> None:
    client = QueuedClient(
        [tool_call_response("r1", "echo", usage=_usage()), text_response("r2", "done", usage=_usage())]
    )
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()]})

    usage = await result.get_usage()

    assert usage["model_calls"] == 2
    assert usage["total_tokens"] == 300
    assert len(client.requests) == 2


async def test_accumulates_with_no_hooks_configured() -> None:
    client = QueuedClient([text_response("r1", "hello", usage=_usage())])
    result = call_model(client, {"model": "test-model", "input": "hi"})
    await result.get_text()

    assert await result.get_usage() == {
        "model_calls": 1,
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "cached_tokens": 25,
        "reasoning_tokens": 10,
        "cost": 0.002,
    }


async def test_reports_complete_totals_after_draining_the_items_stream_on_a_tool_loop() -> None:
    client = QueuedClient(
        [tool_call_response("r1", "echo", usage=_usage()), text_response("r2", "done", usage=_round_two_usage())]
    )
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()]})

    async for _item in result.get_items_stream():
        pass

    usage = await result.get_usage()
    assert usage["model_calls"] == 2
    assert usage["total_tokens"] == 450
    assert usage["cost"] == pytest.approx(0.005)


async def test_agrees_with_the_session_end_total_usage_payload() -> None:
    client = QueuedClient(
        [tool_call_response("r1", "echo", usage=_usage()), text_response("r2", "done", usage=_usage())]
    )
    ends: List[Any] = []
    hooks = HooksManager()
    hooks.on(HookName.SessionEnd.value, HookEntry(handler=lambda payload, _ctx: ends.append(payload)))

    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()], "hooks": hooks})
    await result.get_text()

    assert len(ends) == 1
    assert await result.get_usage() == ends[0]["total_usage"]


async def test_counts_usage_less_responses_in_model_calls_and_omits_cost() -> None:
    client = QueuedClient([text_response("r1", "hello")])
    result = call_model(client, {"model": "test-model", "input": "hi"})
    await result.get_text()

    usage = await result.get_usage()
    assert usage == {
        "model_calls": 1,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    assert "cost" not in usage


async def test_returns_zeroed_totals_and_warns_when_no_model_call_completed() -> None:
    class FailingResponses:
        def __init__(self) -> None:
            self.requests: List[Dict[str, Any]] = []

        async def send_async(self, **kwargs: Any) -> Any:
            self.requests.append(kwargs)
            raise RuntimeError("api down")

    client = QueuedClient([])
    # Error injection on the shared fixture: swap in a transport that raises.
    failing = FailingResponses()
    client.beta = type("Beta", (), {"responses": failing})()

    result = call_model(client, {"model": "test-model", "input": "hi"})
    with pytest.raises(RuntimeError, match="api down"):
        await result.get_text()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        usage = await result.get_usage()

    assert usage["model_calls"] == 0
    assert usage["total_tokens"] == 0
    assert "cost" not in usage
    messages = [str(w.message) for w in caught]
    assert messages == ["[get_usage] run failed; reporting totals accrued so far: api down"]


async def test_reports_only_the_calls_completed_before_an_approval_pause() -> None:
    gated = tool(name="gated", input_schema=dict, execute=lambda _p, _c: {"ok": True}, require_approval=True)
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", "gated", usage=_usage()), text_response("r2", "unused")])

    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [gated], "state": state})
    first = await result.get_usage()
    second = await result.get_usage()

    assert first == second
    assert first["model_calls"] == 1
    assert first["total_tokens"] == 150
    # Idempotent while paused: reading usage drives no further request.
    assert len(client.requests) == 1
    assert state.stored is not None
    assert state.stored.status == "awaiting_approval"


async def test_scopes_totals_per_model_result_across_an_approval_resume() -> None:
    gated = tool(name="gated", input_schema=dict, execute=lambda _p, _c: {"ok": True}, require_approval=True)
    state = MemoryStateAccessor()
    client = QueuedClient(
        [
            tool_call_response("r1", "gated", call_id="call_1", usage=_usage()),
            text_response("r2", "done", usage=_round_two_usage()),
        ]
    )
    paused = call_model(client, {"model": "test-model", "input": "hi", "tools": [gated], "state": state})
    assert (await paused.get_usage())["model_calls"] == 1

    resumed = call_model(
        client,
        {"model": "test-model", "input": [], "tools": [gated], "state": state, "approve_tool_calls": ["call_1"]},
    )
    usage = await resumed.get_usage()

    # Only the resume's own generation: summing across resumes adds rather
    # than double-counts.
    assert usage["model_calls"] == 1
    assert usage["total_tokens"] == 300
    assert len(client.requests) == 2

"""`ModelResult.get_usage()`: totals over every model call of a run.

Ports `packages/agent/tests/unit/get-usage.test.ts`. Usage blocks are snake_case, the shape
the generated Python SDK returns.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Tuple

import pytest

from openrouter_agent import HookEntry, HooksManager, call_model, tool
from openrouter_agent.model_result import ModelResult
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response, usage_block


def usage(**overrides: Any) -> Dict[str, Any]:
    details = {"input_tokens_details": {"cached_tokens": 25}, "output_tokens_details": {"reasoning_tokens": 10}}
    return usage_block(**details, **overrides)


BIGGER = usage(input_tokens=200, output_tokens=100, total_tokens=300, cost=0.003)

ONE_CALL = {
    "model_calls": 1,
    "input_tokens": 100,
    "output_tokens": 50,
    "total_tokens": 150,
    "cached_tokens": 25,
    "reasoning_tokens": 10,
    "cost": 0.002,
}
ONE_BIGGER_CALL = {**ONE_CALL, "input_tokens": 200, "output_tokens": 100, "total_tokens": 300, "cost": 0.003}
BOTH_CALLS = {
    "model_calls": 2,
    "input_tokens": 300,
    "output_tokens": 150,
    "total_tokens": 450,
    "cached_tokens": 50,
    "reasoning_tokens": 20,
    "cost": pytest.approx(0.005),
}
NO_TOKENS = {
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0,
    "cached_tokens": 0,
    "reasoning_tokens": 0,
}


def echo_run(**options: Any) -> ModelResult:
    """A run with one tool round: `ONE_CALL` then `BIGGER`."""
    client = QueuedClient([tool_call_response("r1", usage=usage()), text_response("r2", "hi", BIGGER)])
    echo = tool(name="echo", input_schema=dict, execute=lambda _params, _ctx: {"ok": True})
    return call_model(client, {"model": "m", "input": "hi", "tools": [echo], **options})


def text_run(*, usage_value: Any) -> ModelResult:
    return call_model(QueuedClient([text_response("r1", "hi", usage_value)]), {"model": "m", "input": "hi"})


async def test_sums_every_round_where_the_final_response_reports_only_the_last() -> None:
    result = echo_run()
    response = await result.get_response()
    assert await result.get_usage() == BOTH_CALLS
    assert response["usage"]["total_tokens"] == 300


async def test_awaits_completion_when_called_first() -> None:
    assert await echo_run().get_usage() == BOTH_CALLS


async def test_accumulates_without_hooks() -> None:
    result = text_run(usage_value=usage())
    await result.get_text()
    assert await result.get_usage() == ONE_CALL


async def test_is_complete_after_consuming_the_items_stream_of_a_tool_loop() -> None:
    result = echo_run()
    items = [item async for item in result.get_items_stream()]
    assert [item["type"] for item in items] == ["function_call", "function_call_output", "message"]
    assert await result.get_usage() == BOTH_CALLS


async def test_is_complete_after_consuming_the_items_stream_without_tools() -> None:
    result = text_run(usage_value=usage())
    items = [item async for item in result.get_items_stream()]
    assert [item["type"] for item in items] == ["message"]
    assert await result.get_usage() == ONE_CALL


async def test_agrees_with_the_session_end_payload() -> None:
    totals: List[Any] = []
    hooks = HooksManager()
    hooks.on("SessionEnd", HookEntry(handler=lambda payload, _ctx: totals.append(payload["total_usage"])))
    result = echo_run(hooks=hooks)
    await result.get_text()
    assert totals == [BOTH_CALLS]
    assert await result.get_usage() == totals[0]


async def test_counts_a_response_without_usage_and_omits_cost() -> None:
    result = text_run(usage_value=None)
    await result.get_text()
    assert await result.get_usage() == {"model_calls": 1, **NO_TOKENS}


async def test_a_failed_run_reports_zeros_and_warns_with_the_cause() -> None:
    # The SDK's result object for a failed request.
    client = QueuedClient([SimpleNamespace(ok=False, error=RuntimeError("api down"))])
    result = call_model(client, {"model": "m", "input": "hi"})
    with pytest.raises(RuntimeError, match="api down"):
        await result.get_text()
    with pytest.warns(UserWarning, match=r"\[get_usage\] run failed; reporting totals accrued so far: api down"):
        totals = await result.get_usage()
    assert totals == {"model_calls": 0, **NO_TOKENS}


class TestPausedAtApproval:
    async def pause(self, *later: Any) -> Tuple[QueuedClient, MemoryStateAccessor, Dict[str, Any], ModelResult]:
        """A run parked at the approval gate after one model call."""
        client = QueuedClient([tool_call_response("r1", "risky", arguments='{"target":"prod"}', usage=usage()), *later])
        state = MemoryStateAccessor()
        risky = tool(
            name="risky", input_schema=dict, require_approval=True, execute=lambda _params, _ctx: {"done": True}
        )
        request: Dict[str, Any] = {"model": "m", "tools": [risky], "state": state}
        first = call_model(client, {**request, "input": "do the risky thing"})
        assert [call.id for call in await first.get_pending_tool_calls()] == ["call_r1"]
        assert state.stored is not None and state.stored.status == "awaiting_approval"
        return client, state, {**request, "approve_tool_calls": ["call_r1"]}, first

    async def test_reports_the_calls_before_the_pause_and_drives_no_request(self) -> None:
        # The queued response makes an accidental dispatch show in both assertions.
        client, _, _, paused = await self.pause(text_response("r2", "unread", BIGGER))
        assert await paused.get_usage() == ONE_CALL
        assert await paused.get_usage() == ONE_CALL
        assert len(client.requests) == 1

    async def test_totals_are_per_model_result_across_a_resume(self) -> None:
        client, _, resume, first = await self.pause(text_response("r2", "done", BIGGER))
        resumed = call_model(client, resume)
        await resumed.get_pending_tool_calls()
        assert await resumed.get_usage() == ONE_BIGGER_CALL
        assert await first.get_usage() == ONE_CALL
        assert len(client.requests) == 2

    @pytest.mark.parametrize("streamed", [False, True])
    async def test_counts_the_resume_call_without_advancing_the_run(self, streamed: bool) -> None:
        response = text_response("r2", "done", BIGGER)

        async def events() -> AsyncIterator[Dict[str, Any]]:
            yield {"type": "response.completed", "sequenceNumber": 0, "response": response}

        client, state, resume, _ = await self.pause(events() if streamed else response)
        # The first read of the resumed run: nothing has driven its loop yet.
        assert await call_model(client, resume).get_usage() == ONE_BIGGER_CALL
        # Reading usage is an observation, so it must not settle the conversation.
        assert state.stored is not None
        assert state.stored.status == "in_progress"

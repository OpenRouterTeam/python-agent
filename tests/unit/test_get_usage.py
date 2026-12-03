"""Port of upstream tests/unit/get-usage.test.ts (#97).

`get_usage()` aggregates token/cost usage over every model call a run made,
works without hooks, agrees with `SessionEnd.total_usage`, and never raises
for a failed run.

Compatibility note (documented divergence): upstream's `getUsage()` on an
approval-*resumed* run counts the resume generation but does not drive further
tool rounds. In this port every getter drives the single `_run` task to its
end, so `get_usage()` on a resumed run reports the totals of the whole resumed
run. The two upstream cases pinning that carve-out ("does not advance an
approval-resumed run when read before the loop", "counts a STREAMING resume
generation without advancing the loop") are therefore not ported.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, tool
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response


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


_ROUND_TWO_USAGE = _usage(input_tokens=200, output_tokens=100, total_tokens=300, cost=0.003)

_TWO_ROUND_TOTALS = {
    "model_calls": 2,
    "input_tokens": 300,
    "output_tokens": 150,
    "total_tokens": 450,
    "cached_tokens": 50,
    "reasoning_tokens": 20,
    "cost": 0.005,
}

_ONE_CALL_TOTALS = {
    "model_calls": 1,
    "input_tokens": 100,
    "output_tokens": 50,
    "total_tokens": 150,
    "cached_tokens": 25,
    "reasoning_tokens": 10,
    "cost": 0.002,
}


def _echo_tool() -> Any:
    return tool(name="echo", input_schema=dict, execute=lambda _params, _ctx: {"ok": True})


def _approval_tool(executed: List[Any]) -> Any:
    def execute(params: Any, _ctx: Any) -> Dict[str, Any]:
        executed.append(params)
        return {"done": True}

    return tool(name="risky", input_schema=dict, execute=execute, require_approval=True)


def _assert_totals(actual: Dict[str, Any], expected: Dict[str, Any]) -> None:
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value), key


async def test_sums_usage_across_every_round_of_a_multi_round_tool_loop() -> None:
    client = QueuedClient(
        [
            tool_call_response("r1", "echo", usage=_usage()),
            text_response("r2", "hello back", usage=_ROUND_TWO_USAGE),
        ]
    )
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()]})

    final_response = await result.get_response()
    _assert_totals(await result.get_usage(), _TWO_ROUND_TOTALS)
    # The gap this closes: the final response alone reports only round 2.
    assert final_response["usage"]["total_tokens"] == 300


async def test_awaits_run_completion_when_called_without_awaiting_get_response_first() -> None:
    client = QueuedClient(
        [tool_call_response("r1", "echo", usage=_usage()), text_response("r2", "hello back", usage=_usage())]
    )
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()]})

    usage = await result.get_usage()

    assert usage["model_calls"] == 2
    assert usage["total_tokens"] == 300
    assert len(client.requests) == 2


async def test_accumulates_with_no_hooks_configured() -> None:
    client = QueuedClient([text_response("r1", "hello back", usage=_usage())])
    result = call_model(client, {"model": "test-model", "input": "hi"})
    await result.get_text()

    _assert_totals(await result.get_usage(), _ONE_CALL_TOTALS)


async def test_reports_complete_totals_after_consuming_get_items_stream_on_a_tool_loop() -> None:
    client = QueuedClient(
        [tool_call_response("r1", "echo", usage=_usage()), text_response("r2", "hello back", usage=_ROUND_TWO_USAGE)]
    )
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()]})

    async for _item in result.get_items_stream():
        pass

    _assert_totals(await result.get_usage(), _TWO_ROUND_TOTALS)


async def test_reports_complete_totals_after_consuming_the_no_tools_get_items_stream() -> None:
    client = QueuedClient([text_response("r1", "hello back", usage=_usage())])
    result = call_model(client, {"model": "test-model", "input": "hi"})

    async for _item in result.get_items_stream():
        pass

    usage = await result.get_usage()
    assert usage["model_calls"] == 1
    assert usage["total_tokens"] == 150


async def test_agrees_with_the_session_end_total_usage_hook_payload() -> None:
    client = QueuedClient(
        [tool_call_response("r1", "echo", usage=_usage()), text_response("r2", "hello back", usage=_usage())]
    )
    hooks = HooksManager()
    ends: List[Dict[str, Any]] = []
    hooks.on(HookName.SessionEnd.value, HookEntry(handler=lambda payload, _ctx: ends.append(payload)))

    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()], "hooks": hooks})
    await result.get_text()

    assert len(ends) == 1
    assert await result.get_usage() == ends[0]["total_usage"]


async def test_counts_usage_less_responses_in_model_calls_and_omits_cost() -> None:
    client = QueuedClient([text_response("r1", "hello back")])
    result = call_model(client, {"model": "test-model", "input": "hi"})
    await result.get_text()

    assert await result.get_usage() == {
        "model_calls": 1,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }


async def test_returns_zeroed_totals_when_no_model_call_completed_warning_with_the_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = QueuedClient([])

    async def fail(**_kwargs: Any) -> Any:
        raise RuntimeError("api down")

    monkeypatch.setattr(client.responses, "send_async", fail)
    result = call_model(client, {"model": "test-model", "input": "hi"})

    with pytest.raises(RuntimeError, match="api down"):
        await result.get_text()

    # Never-raises must not mean silent: the swallowed cause is surfaced.
    with pytest.warns(UserWarning, match=r"\[get_usage\] run failed; reporting totals accrued so far: api down"):
        usage = await result.get_usage()
    assert usage == {
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }


async def test_failed_run_after_one_call_reports_totals_accrued_so_far() -> None:
    # Second request finds no queued response -> the run raises mid-loop.
    client = QueuedClient([tool_call_response("r1", "echo", usage=_usage())])
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo_tool()]})

    with pytest.warns(UserWarning, match=r"\[get_usage\] run failed"):
        usage = await result.get_usage()

    _assert_totals(usage, _ONE_CALL_TOTALS)
    with pytest.raises(AssertionError, match="unexpected extra turn"):
        await result.get_response()


class TestPausedAtAwaitingApproval:
    async def test_reports_only_the_model_calls_that_completed_before_the_pause(self) -> None:
        executed: List[Any] = []
        state = MemoryStateAccessor()
        client = QueuedClient([tool_call_response("r1", "risky", usage=_usage())])
        result = call_model(
            client,
            {"model": "test-model", "input": "do the risky thing", "tools": [_approval_tool(executed)], "state": state},
        )

        await result.get_pending_tool_calls()

        assert state.stored is not None
        assert state.stored.status == "awaiting_approval"
        assert len(client.requests) == 1
        assert executed == []
        _assert_totals(await result.get_usage(), _ONE_CALL_TOTALS)

    async def test_is_idempotent_while_paused_and_drives_no_further_model_requests(self) -> None:
        state = MemoryStateAccessor()
        # A further scripted response is queued so an accidental dispatch would
        # show up as both a request-count bump and inflated totals.
        client = QueuedClient(
            [
                tool_call_response("r1", "risky", usage=_usage()),
                text_response("should-not-be-consumed", "nope", usage=_usage()),
            ]
        )
        result = call_model(
            client,
            {"model": "test-model", "input": "do the risky thing", "tools": [_approval_tool([])], "state": state},
        )
        await result.get_pending_tool_calls()

        first = await result.get_usage()
        assert first["model_calls"] == 1
        assert await result.get_usage() == first
        assert len(client.requests) == 1

    async def test_scopes_totals_per_model_result_across_an_approval_resume(self) -> None:
        executed: List[Any] = []
        state = MemoryStateAccessor()
        client = QueuedClient(
            [
                tool_call_response("r1", "risky", usage=_usage()),
                text_response("r2", "done", usage=_ROUND_TWO_USAGE),
            ]
        )
        first = call_model(
            client,
            {"model": "test-model", "input": "do the risky thing", "tools": [_approval_tool(executed)], "state": state},
        )
        await first.get_pending_tool_calls()
        assert state.stored is not None
        paused_call_id = (state.stored.pending_tool_calls or [])[0].id

        resumed = call_model(
            client,
            {
                "model": "test-model",
                "tools": [_approval_tool(executed)],
                "state": state,
                "approve_tool_calls": [paused_call_id],
            },
        )
        await resumed.get_response()

        assert len(executed) == 1
        assert len(client.requests) == 2
        # Per-ModelResult, not per-conversation: a caller summing across
        # resumes adds rather than double-counts.
        resumed_usage = await resumed.get_usage()
        assert resumed_usage["model_calls"] == 1
        assert resumed_usage["total_tokens"] == 300
        assert resumed_usage["cost"] == pytest.approx(0.003)
        first_usage = await first.get_usage()
        assert first_usage["model_calls"] == 1
        assert first_usage["total_tokens"] == 150
        assert first_usage["cost"] == pytest.approx(0.002)

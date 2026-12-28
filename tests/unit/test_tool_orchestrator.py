"""Port of upstream `tool-orchestrator.test.ts`."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence, Tuple

import pytest
from pydantic import BaseModel

from openrouter_agent import mark_mcp, tool
from openrouter_agent.tool_orchestrator import (
    execute_tool_loop,
    get_tool_execution_errors,
    has_tool_execution_errors,
    summarize_tool_executions,
    tool_results_to_map,
)
from tests._fixtures import function_call_item, make_response, text_response

INITIAL_INPUT = [{"role": "user", "content": "hi"}]
INITIAL_REQUEST: Dict[str, Any] = {"model": "openai/gpt-4", "input": [{"role": "user", "content": "hi"}]}


class Empty(BaseModel):
    pass


class Add(BaseModel):
    a: int
    b: int


class Echo(BaseModel):
    value: str


class Approved(BaseModel):
    approved: bool


class Percent(BaseModel):
    pct: int


class Done(BaseModel):
    done: bool


class Script(BaseModel):
    script: str


class Url(BaseModel):
    url: str


class SendRequest:
    """Returns queued responses in order and records every call."""

    def __init__(self, *responses: Dict[str, Any]) -> None:
        self._responses = list(responses)
        self.calls: List[Tuple[Any, Sequence[Any]]] = []

    async def __call__(self, input_value: Any, api_tools: Sequence[Any]) -> Dict[str, Any]:
        self.calls.append((input_value, api_tools))
        assert self._responses, "an unexpected extra request was sent"
        return self._responses.pop(0)


def _calls(*calls: Tuple[str, str, Dict[str, Any]]) -> Dict[str, Any]:
    return make_response("tools", [function_call_item(id_, name, json.dumps(args)) for id_, name, args in calls])


def _end() -> Dict[str, Any]:
    return text_response("end", "done")


async def _run(send: SendRequest, tools: Sequence[Any], **options: Any) -> Any:
    return await execute_tool_loop(send, INITIAL_INPUT, INITIAL_REQUEST, tools, [], **options)


async def test_returns_immediately_when_the_initial_response_has_no_tool_calls() -> None:
    response = _end()
    send = SendRequest(response)

    result = await _run(send, [])

    assert result.final_response is response
    assert result.all_responses == [response]
    assert result.tool_execution_results == []
    assert result.conversation_input is INITIAL_INPUT
    assert len(send.calls) == 1


async def test_executes_a_tool_call_and_loops_until_the_model_stops_calling_tools() -> None:
    add = tool(name="add", input_schema=Add, execute=lambda params, ctx: {"sum": params.a + params.b})
    first, second = _calls(("call_1", "add", {"a": 2, "b": 3})), _end()
    send = SendRequest(first, second)

    result = await _run(send, [add])

    assert len(send.calls) == 2
    assert result.all_responses == [first, second]
    assert result.final_response is second
    assert result.tool_execution_results == [
        {"tool_call_id": "call_1", "tool_name": "add", "source": "client", "result": {"sum": 5}}
    ]


async def test_supports_multiple_rounds_of_tool_calls() -> None:
    ping = tool(name="ping", input_schema=Empty, execute=lambda params, ctx: "pong")
    send = SendRequest(_calls(("call_1", "ping", {})), _calls(("call_2", "ping", {})), _end())

    result = await _run(send, [ping])

    assert len(send.calls) == 3
    assert len(result.all_responses) == 3
    assert [r["tool_call_id"] for r in result.tool_execution_results] == ["call_1", "call_2"]


async def test_executes_multiple_tool_calls_in_one_round() -> None:
    echo = tool(name="echo", input_schema=Echo, execute=lambda params, ctx: params.value)
    send = SendRequest(_calls(("call_a", "echo", {"value": "one"}), ("call_b", "echo", {"value": "two"})), _end())

    result = await _run(send, [echo])

    assert [r["result"] for r in result.tool_execution_results] == ["one", "two"]


async def test_returns_an_error_result_for_calls_to_unknown_tools() -> None:
    known = tool(name="known", input_schema=Empty, execute=lambda params, ctx: "ok")
    send = SendRequest(_calls(("call_1", "known", {}), ("call_2", "ghost", {})), _end())

    result = await _run(send, [known])

    first, ghost = result.tool_execution_results
    assert first["tool_call_id"] == "call_1"
    assert "error" not in first
    assert ghost["tool_call_id"] == "call_2"
    assert str(ghost["error"]) == 'Tool "ghost" not found in tool definitions'
    assert ghost["source"] == "client"


async def test_stops_without_executing_when_no_tool_can_be_auto_resolved() -> None:
    manual = tool(name="needs_human", input_schema=dict, execute=False)
    first = _calls(("call_1", "needs_human", {"question": "?"}))
    send = SendRequest(first)

    result = await _run(send, [manual])

    assert len(send.calls) == 1
    assert result.tool_execution_results == []
    assert result.final_response is first


async def test_captures_execute_failures_as_error_results_and_keeps_looping() -> None:
    async def explode(params: Any, ctx: Any) -> Any:
        raise RuntimeError("kaboom")

    send = SendRequest(_calls(("call_1", "explodes", {})), _end())

    result = await _run(send, [tool(name="explodes", input_schema=Empty, execute=explode)])

    assert [str(r["error"]) for r in result.tool_execution_results] == ["kaboom"]
    assert len(send.calls) == 2


async def test_marks_failures_from_mcp_branded_tools_with_source_mcp() -> None:
    async def explode(params: Any, ctx: Any) -> Any:
        raise RuntimeError("mcp failure")

    send = SendRequest(_calls(("call_1", "mcp_tool", {})), _end())

    result = await _run(send, [mark_mcp(tool(name="mcp_tool", input_schema=Empty, execute=explode))])

    (failure,) = result.tool_execution_results
    assert failure["source"] == "mcp"
    assert failure["result"] is None
    assert str(failure["error"]) == "mcp failure"


async def test_filters_out_paused_hitl_calls_but_continues_the_loop() -> None:
    hitl = tool(name="approve", input_schema=Empty, output_schema=Approved, on_tool_called=lambda params, ctx: None)
    send = SendRequest(_calls(("call_1", "approve", {})), _end())

    result = await _run(send, [hitl])

    assert result.tool_execution_results == []
    assert len(send.calls) == 2


@pytest.mark.parametrize("lifecycle", ["background", "deferred"])
async def test_rejects_async_lifecycle_tools_without_invoking_run(lifecycle: str) -> None:
    runs: List[Any] = []

    async def run(params: Any, ctx: Any) -> Dict[str, Any]:
        runs.append(params)
        return {"url": "https://example.com"}

    slow = tool(
        name="slow_render",
        lifecycle=lifecycle,
        input_schema=Script,
        output_schema=Url,
        ack="started",
        grace_ms=0,
        run=run,
    )
    send = SendRequest(_calls(("call_1", "slow_render", {"script": "x"})), _end())

    result = await _run(send, [slow])

    assert runs == []
    (refused,) = result.tool_execution_results
    assert f"Tool \"slow_render\" uses an async lifecycle ('{lifecycle}')" in str(refused["error"])
    assert "call_model" in str(refused["error"])


async def test_forwards_generator_preliminary_results() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"pct": 50}
        yield {"done": True}

    progress = tool(name="progress", input_schema=Empty, event_schema=Percent, output_schema=Done, execute=execute)
    send = SendRequest(_calls(("call_1", "progress", {})), _end())
    preliminary: List[Tuple[str, Any]] = []

    result = await _run(send, [progress], on_preliminary_result=lambda id_, value: preliminary.append((id_, value)))

    assert preliminary == [("call_1", Percent(pct=50))]
    assert [r["result"] for r in result.tool_execution_results] == [Done(done=True)]
    assert "preliminary_results" not in result.tool_execution_results[0]


async def test_applies_next_turn_params_input_changes_to_the_conversation() -> None:
    new_input = [{"role": "user", "content": "rewritten"}]
    steer = tool(
        name="steer",
        input_schema=Empty,
        execute=lambda params, ctx: "ok",
        next_turn_params={"input": lambda params, ctx: new_input},
    )
    send = SendRequest(_calls(("call_1", "steer", {})), _end())

    result = await _run(send, [steer])

    assert result.conversation_input == new_input
    assert send.calls == [(INITIAL_INPUT, []), (new_input, [])]


async def test_keeps_the_original_input_when_next_turn_params_changes_nothing() -> None:
    plain = tool(name="plain", input_schema=Empty, execute=lambda params, ctx: "ok")
    send = SendRequest(_calls(("call_1", "plain", {})), _end())

    result = await _run(send, [plain])

    assert result.conversation_input is INITIAL_INPUT


async def test_keeps_conversation_input_aligned_with_the_request_when_params_were_computed() -> None:
    tune = tool(
        name="tune",
        input_schema=Empty,
        execute=lambda params, ctx: "ok",
        next_turn_params={"temperature": lambda params, ctx: 0.2},
    )
    send = SendRequest(_calls(("call_1", "tune", {})), _end())

    result = await _run(send, [tune])

    # The computed params hold no input override, so the loop adopts the request's own input.
    assert result.conversation_input is INITIAL_REQUEST["input"]


def _result(**overrides: Any) -> Dict[str, Any]:
    return {"tool_call_id": "call_1", "tool_name": "some_tool", "source": "client", "result": "ok", **overrides}


def test_tool_results_to_map_maps_results_by_call_id() -> None:
    results = [_result(tool_call_id="a", result=1), _result(tool_call_id="b", result=2)]
    assert tool_results_to_map(results) == {"a": {"result": 1}, "b": {"result": 2}}


def test_tool_results_to_map_is_empty_for_no_results() -> None:
    assert tool_results_to_map([]) == {}


def test_summarize_tool_executions_lists_successes_and_errors() -> None:
    summary = summarize_tool_executions(
        [
            _result(tool_name="good", tool_call_id="a"),
            _result(tool_name="chatty", tool_call_id="b"),
            _result(tool_name="bad", tool_call_id="c", result=None, error=RuntimeError("nope")),
        ]
    )
    assert summary == "✅ good (a): SUCCESS\n✅ chatty (b): SUCCESS\n❌ bad (c): ERROR - nope"


def test_summarize_tool_executions_is_empty_for_no_results() -> None:
    assert summarize_tool_executions([]) == ""


def test_has_tool_execution_errors_is_false_without_errors() -> None:
    assert has_tool_execution_errors([_result()]) is False
    assert has_tool_execution_errors([]) is False


def test_has_tool_execution_errors_is_true_when_any_result_failed() -> None:
    assert has_tool_execution_errors([_result(), _result(error=RuntimeError("x"), result=None)]) is True


def test_get_tool_execution_errors_returns_only_the_errors() -> None:
    boom, pow_ = RuntimeError("boom"), RuntimeError("pow")
    errors = get_tool_execution_errors(
        [
            _result(),
            _result(tool_call_id="b", error=boom, result=None),
            _result(tool_call_id="c", error=pow_, result=None),
        ]
    )
    assert len(errors) == 2
    assert errors[0] is boom
    assert errors[1] is pow_


def test_get_tool_execution_errors_is_empty_when_nothing_failed() -> None:
    assert get_tool_execution_errors([_result()]) == []

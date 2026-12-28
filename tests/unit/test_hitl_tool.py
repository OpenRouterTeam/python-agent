"""Human-in-the-loop tools: factory, executor, response hooks, and the pause/resume flow.

Mirrors upstream `tests/unit/hitl-tool.test.ts`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel, StrictBool, TypeAdapter
from typing_extensions import Literal, TypedDict

from openrouter_agent import call_model, tool
from openrouter_agent.tool_executor import apply_on_response_received_hooks, execute_hitl_tool, execute_tool
from openrouter_agent.tool_types import (
    ConversationState,
    ParsedToolCall,
    ToolType,
    is_auto_resolvable_tool,
    is_hitl_tool,
    is_manual_tool,
)
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    text_response,
    tool_call_response,
)

TURN: Dict[str, Any] = {"number_of_turns": 1}


class Amount(BaseModel):
    amount: float


class Ok(BaseModel):
    # Strict, like z.boolean(): Pydantic would otherwise coerce "yes" to True.
    ok: StrictBool


class Reviewed(Ok):
    reviewedAt: int


class Recorder:
    """Records call arguments and returns a fixed value (or `value(*args)` when callable)."""

    def __init__(self, value: Any = None) -> None:
        self.value = value
        self.calls: List[Any] = []

    def __call__(self, *args: Any) -> Any:
        self.calls.append(args)
        return self.value(*args) if callable(self.value) else self.value


def _approve(on_tool_called: Any = None, *, output_schema: Any = Ok, **extra: Any) -> Any:
    return tool(
        name="approve",
        input_schema=Amount,
        output_schema=output_schema,
        on_tool_called=on_tool_called or (lambda _params, _ctx: None),
        **extra,
    )


def _raise(message: str) -> Any:
    def fail(*_args: Any) -> Any:
        raise ValueError(message)

    return fail


def _call(call_id: str = "c1", name: str = "approve", arguments: Any = None) -> ParsedToolCall:
    return ParsedToolCall(id=call_id, name=name, arguments=arguments if arguments is not None else {"amount": 5})


def _dumped(value: Any) -> Any:
    return value.model_dump() if isinstance(value, BaseModel) else value


# -- the tool() factory -------------------------------------------------------------------


def test_factory_builds_a_hitl_tool_from_on_tool_called() -> None:
    approve = _approve(description="Approve a payment", on_response_received=lambda raw, _ctx: raw)

    assert approve["type"] == ToolType.Function.value
    assert approve["function"]["name"] == "approve"
    assert is_hitl_tool(approve) is True
    assert is_manual_tool(approve) is False
    assert is_auto_resolvable_tool(approve) is True
    assert "execute" not in approve["function"]


def test_factory_omits_on_response_received_when_not_provided() -> None:
    assert "on_response_received" not in _approve()["function"]


def test_factory_rejects_a_hitl_tool_without_an_output_schema() -> None:
    with pytest.raises(ValueError, match="output_schema"):
        tool(name="approve", input_schema=Amount, on_tool_called=lambda _params, _ctx: {"ok": True})


def test_only_a_tool_with_neither_execute_nor_on_tool_called_is_manual() -> None:
    manual = tool(name="manual", input_schema=Amount, execute=False)
    regular = tool(name="regular", input_schema=Amount, execute=lambda _params, _ctx: {"y": 1})

    assert [is_manual_tool(candidate) for candidate in (manual, _approve(), regular)] == [True, False, False]


# -- execute_hitl_tool and the execute_tool dispatcher ------------------------------------


async def test_execute_hitl_returns_a_result_when_on_tool_called_returns_a_value() -> None:
    result = await execute_hitl_tool(_approve(lambda params, _ctx: {"ok": params.amount < 100}), _call(), TURN)

    assert result is not None
    assert "error" not in result
    assert _dumped(result["result"]) == {"ok": True}


async def test_tool_call_is_threaded_into_the_hitl_context_when_the_turn_context_omits_it() -> None:
    # Upstream fills the context in executeHITLTool; the port does so in execute_tool,
    # the only path the engine uses.
    on_tool_called = Recorder(None)

    assert await execute_tool(_approve(on_tool_called), _call("call_stream_1"), {"number_of_turns": 1}) is None

    assert on_tool_called.calls[0][1]["tool_call"] == {
        "type": "function_call",
        "id": "call_stream_1",
        "callId": "call_stream_1",
        "name": "approve",
        "arguments": '{"amount":5}',
    }


async def test_caller_provided_tool_call_is_preferred_over_the_synthesized_one() -> None:
    on_tool_called = Recorder(None)
    provided = function_call_item("call_rich_1", "approve", '{"amount":5}')

    await execute_tool(_approve(on_tool_called), _call("call_rich_1"), {"number_of_turns": 1, "tool_call": provided})

    assert on_tool_called.calls[0][1]["tool_call"] is provided


async def test_execute_hitl_returns_none_when_on_tool_called_pauses() -> None:
    assert await execute_hitl_tool(_approve(), _call(), TURN) is None


async def test_execute_hitl_captures_a_raised_error() -> None:
    result = await execute_hitl_tool(_approve(_raise("boom")), _call(), TURN)

    assert result is not None
    assert isinstance(result["error"], ValueError)
    assert str(result["error"]) == "boom"


async def test_execute_hitl_validates_the_return_value_against_output_schema() -> None:
    result = await execute_hitl_tool(_approve(lambda _params, _ctx: {"ok": "yes"}), _call(), TURN)

    assert result is not None
    assert result["result"] is None
    assert "ok" in str(result["error"])


async def test_dispatcher_routes_hitl_tools() -> None:
    result = await execute_tool(_approve(lambda _params, _ctx: {"ok": True}), _call(), TURN)

    assert _dumped(result["result"]) == {"ok": True}


async def test_dispatcher_returns_none_for_a_hitl_pause() -> None:
    assert await execute_tool(_approve(), _call(), TURN) is None


async def test_tool_call_is_threaded_into_execute_context_for_regular_tools() -> None:
    execute = Recorder({"y": 1})
    regular = tool(name="regular", input_schema=dict, execute=execute)

    await execute_tool(regular, _call("call_reg_1", "regular", {"x": 2}), {"number_of_turns": 1})

    assert execute.calls[0][1]["tool_call"] == {
        "type": "function_call",
        "id": "call_reg_1",
        "callId": "call_reg_1",
        "name": "regular",
        "arguments": '{"x":2}',
    }


# -- apply_on_response_received_hooks -----------------------------------------------------


def _output_item(call_id: str, output: Any) -> Dict[str, Any]:
    return {"type": "function_call_output", "id": f"output_{call_id}", "callId": call_id, "output": output}


def _pair(output: Any, name: str = "approve") -> List[Dict[str, Any]]:
    return [function_call_item("c1", name), _output_item("c1", output)]


async def _rewritten_output(items: List[Dict[str, Any]], hitl: Any) -> Any:
    """The hooked output. Everything else about the items must be unchanged."""
    result = await apply_on_response_received_hooks(items, [hitl], TURN)
    assert result is not items
    assert result == [items[0], {**items[1], "output": result[1]["output"]}]
    return result[1]["output"]


async def test_hook_transforms_the_output_of_its_tool() -> None:
    hitl = _approve(output_schema=Reviewed, on_response_received=lambda raw, _ctx: {**raw, "reviewedAt": 1234})

    assert await _rewritten_output(_pair('{"ok":true}'), hitl) == '{"ok":true,"reviewedAt":1234}'


async def test_no_tool_call_is_synthesized_for_on_response_received() -> None:
    hook = Recorder(lambda raw, _ctx: raw)

    await apply_on_response_received_hooks(_pair('{"ok":true}'), [_approve(on_response_received=hook)], TURN)

    assert len(hook.calls) == 1
    assert "tool_call" not in hook.calls[0][1]


@pytest.mark.parametrize(
    "candidate",
    [
        tool(name="approve", input_schema=dict, execute=lambda _params, _ctx: {"y": 1}),
        tool(name="approve", input_schema=dict, execute=False),
    ],
    ids=["regular", "manual"],
)
async def test_output_of_a_non_hitl_tool_is_left_unchanged(candidate: Any) -> None:
    items = _pair('{"y":1}')

    assert await apply_on_response_received_hooks(items, [candidate], TURN) is items


@pytest.mark.parametrize(
    ("raw", "original"),
    [('{"ok":true,"note":"carry-me-through"}', {"ok": True, "note": "carry-me-through"}), ("not-json", "not-json")],
    ids=["json", "text"],
)
async def test_raising_hook_yields_an_error_that_keeps_the_original_output(raw: str, original: Any) -> None:
    output = await _rewritten_output(_pair(raw), _approve(on_response_received=_raise("invalid result")))

    assert json.loads(output) == {"error": "invalid result", "originalOutput": original}


@pytest.mark.parametrize(
    ("raw", "schema", "expected"),
    [('{"ok":true,"note":"hi"}', dict, {"ok": True, "note": "hi"}), ("not-json", TypeAdapter(str), "not-json")],
    ids=["json", "text"],
)
async def test_hook_receives_parsed_json_or_the_raw_string(raw: str, schema: Any, expected: Any) -> None:
    hook = Recorder(lambda value, _ctx: value)

    await apply_on_response_received_hooks(
        _pair(raw), [_approve(output_schema=schema, on_response_received=hook)], TURN
    )

    assert [call[0] for call in hook.calls] == [expected]


async def test_output_without_a_matching_function_call_is_left_untouched() -> None:
    hook = Recorder({"tagged": True})
    items = [_output_item("orphan", '{"ok":true}')]

    result = await apply_on_response_received_hooks(
        items, [_approve(output_schema=dict, on_response_received=hook)], TURN
    )

    assert result is items
    assert hook.calls == []


async def test_conforming_raw_output_is_untouched_when_no_hook_is_defined() -> None:
    items = _pair('{"ok":true}')

    assert await apply_on_response_received_hooks(items, [_approve()], TURN) is items


async def test_raw_output_that_violates_the_schema_becomes_an_error_when_no_hook_is_defined() -> None:
    parsed = json.loads(await _rewritten_output(_pair('{"ok":"nope"}'), _approve()))

    assert "ok" in parsed["error"]
    assert parsed["originalOutput"] == {"ok": "nope"}


async def test_hook_return_that_violates_the_schema_becomes_an_error() -> None:
    hitl = _approve(on_response_received=lambda _raw, _ctx: {"ok": "yes"})

    parsed = json.loads(await _rewritten_output(_pair('{"ok":true}'), hitl))

    assert "ok" in parsed["error"]
    assert parsed["originalOutput"] == {"ok": True}


async def test_content_array_returned_by_a_hook_is_sent_verbatim() -> None:
    content = [
        {"type": "input_text", "text": "hello"},
        {"type": "input_image", "detail": "auto", "imageUrl": "https://example.com/img.png"},
    ]
    hitl = _approve(output_schema=TypeAdapter(List[Dict[str, Any]]), on_response_received=lambda _raw, _ctx: content)

    assert await _rewritten_output(_pair('{"ok":true}'), hitl) == content


async def test_caller_supplied_content_array_passes_validation_untouched() -> None:
    items = _pair([{"type": "input_text", "text": "plain text"}])
    hitl = _approve(output_schema=TypeAdapter(List[Dict[str, Any]]))

    assert await apply_on_response_received_hooks(items, [hitl], TURN) is items


async def test_raising_hook_keeps_a_content_array_behind_an_error_block() -> None:
    content = [{"type": "input_text", "text": "caller payload"}]

    output = await _rewritten_output(_pair(content), _approve(on_response_received=_raise("bad hook")))

    # A content array cannot be embedded in a JSON wrapper, so the error leads it as text.
    assert output[0]["type"] == "input_text"
    assert json.loads(output[0]["text"]) == {"error": "bad hook"}
    assert output[1:] == content


async def test_extra_fields_returned_by_a_hook_are_stripped() -> None:
    hitl = _approve(on_response_received=lambda raw, _ctx: {"ok": raw["ok"], "secretToken": "should-be-stripped"})

    assert await _rewritten_output(_pair('{"ok":true}'), hitl) == '{"ok":true}'


async def test_extra_fields_in_raw_output_are_stripped_when_no_hook_is_defined() -> None:
    items = _pair('{"ok":true,"internalSecret":"must-not-reach-model"}')

    assert await _rewritten_output(items, _approve()) == '{"ok":true}'


class TextBlockDict(TypedDict):
    type: Literal["input_text"]
    text: str


class TextBlockModel(BaseModel):
    type: Literal["input_text"]
    text: str


@pytest.mark.parametrize("block", [TextBlockDict, TextBlockModel], ids=["typed-dict", "model"])
async def test_extra_fields_in_a_content_array_are_stripped_when_no_hook_is_defined(block: Any) -> None:
    items = _pair([{"type": "input_text", "text": "visible", "extraSecret": "strip-me"}])

    output = await _rewritten_output(items, _approve(output_schema=TypeAdapter(List[block])))

    assert output == [{"type": "input_text", "text": "visible"}]


# -- the flow through call_model ----------------------------------------------------------


def _run(client: QueuedClient, hitl: Any, **extra: Any) -> Any:
    return call_model(client, {"model": "test-model", "input": "approve 5", "tools": [hitl], **extra})


def _model_call() -> Dict[str, Any]:
    return tool_call_response("r0", "approve", call_id="c1", arguments='{"amount":5}')


def _sent_outputs(request: Dict[str, Any]) -> Dict[str, Any]:
    # `call_id`, not upstream's `callId`: ModelResult._send normalizes it for the SDK.
    return {
        item["call_id"]: json.loads(item["output"])
        for item in request["input"]
        if item.get("type") == "function_call_output"
    }


def _saved(messages: List[Any], status: str, pending: Optional[List[ParsedToolCall]] = None) -> MemoryStateAccessor:
    accessor = MemoryStateAccessor()
    accessor.stored = ConversationState(
        id="conv_test", messages=messages, status=status, created_at=0, updated_at=0, pending_tool_calls=pending
    )
    return accessor


async def test_auto_resolved_value_feeds_the_model_on_the_next_turn() -> None:
    """Also covers upstream's "HITL tools are auto-resolvable" case: two requests mean the
    call was not treated as manual."""
    on_tool_called = Recorder({"ok": True})
    client = QueuedClient([_model_call(), text_response("r1", "approved")])

    response = await _run(client, _approve(on_tool_called)).get_response()

    assert response["id"] == "r1"
    assert len(on_tool_called.calls) == 1
    assert len(client.requests) == 2
    assert _sent_outputs(client.requests[1]) == {"c1": {"ok": True}}


async def test_pause_ends_the_loop_with_the_pending_call_readable() -> None:
    client = QueuedClient([_model_call()])
    result = _run(client, _approve())

    response = await result.get_response()

    assert len(client.requests) == 1
    assert [(call.id, call.name) for call in await result.get_tool_calls()] == [("c1", "approve")]
    assert response["output"] == [function_call_item("c1", "approve", '{"amount":5}')]


async def test_resume_output_is_transformed_before_the_model_sees_it() -> None:
    on_tool_called = Recorder(None)
    hitl = _approve(
        on_tool_called,
        output_schema=Reviewed,
        on_response_received=lambda raw, _ctx: {"ok": raw["ok"] is True, "reviewedAt": 1234},
    )
    client = QueuedClient([text_response("r1", "approved after review")])

    text = await _run(client, hitl, input=_pair('{"ok":true}')).get_text()

    assert text == "approved after review"
    assert len(client.requests) == 1
    # The call is a prior one, not a fresh one from the model.
    assert on_tool_called.calls == []
    assert _sent_outputs(client.requests[0]) == {"c1": {"ok": True, "reviewedAt": 1234}}


async def test_pause_saves_awaiting_hitl_and_the_pending_call() -> None:
    client = QueuedClient([_model_call()])
    state = MemoryStateAccessor()
    result = _run(client, _approve(), state=state)

    await result.get_response()

    assert len(client.requests) == 1
    assert state.stored is not None and state.stored.status == "awaiting_hitl"
    assert state.stored.pending_tool_calls == [_call()]
    assert await result.get_pending_tool_calls() == [_call()]
    assert await result.requires_approval() is True


async def test_approved_call_that_pauses_again_stays_pending() -> None:
    on_tool_called = Recorder(None)
    state = _saved([function_call_item("c1", "approve", '{"amount":5}')], "awaiting_approval", [_call()])
    client = QueuedClient([])

    result = _run(client, _approve(on_tool_called, require_approval=True), state=state, approve_tool_calls=["c1"])
    pending = await result.get_pending_tool_calls()

    assert len(on_tool_called.calls) == 1
    assert client.requests == []
    assert [call.id for call in pending] == ["c1"]
    assert state.stored is not None and state.stored.status == "awaiting_hitl"
    assert [call.id for call in state.stored.pending_tool_calls or []] == ["c1"]


async def test_response_hook_does_not_run_on_outputs_the_sdk_produced() -> None:
    on_tool_called = Recorder({"ok": True})
    hook = Recorder(lambda raw, _ctx: {**raw, "hooked": True})
    state = _saved([function_call_item("c1", "approve", '{"amount":5}')], "awaiting_approval", [_call()])
    client = QueuedClient([text_response("r1", "done")])

    await _run(
        client,
        _approve(on_tool_called, require_approval=True, on_response_received=hook),
        state=state,
        approve_tool_calls=["c1"],
    ).get_response()

    assert len(on_tool_called.calls) == 1
    assert hook.calls == []
    assert len(client.requests) == 1
    assert _sent_outputs(client.requests[0]) == {"c1": {"ok": True}}


async def test_response_hook_runs_for_fresh_outputs_only_not_for_saved_ones() -> None:
    hook = Recorder(lambda raw, _ctx: {**raw, "hooked": True})
    # c0 was hooked by an earlier run.
    state = _saved(
        [function_call_item("c0", "approve", '{"amount":1}'), _output_item("c0", '{"ok":true,"hooked":true}')],
        "in_progress",
    )
    client = QueuedClient([text_response("r1", "noted")])

    await _run(
        client, _approve(output_schema=dict, on_response_received=hook), state=state, input=_pair('{"ok":true}')
    ).get_response()

    assert [call[0] for call in hook.calls] == [{"ok": True}]
    assert len(client.requests) == 1
    outputs = [item for item in client.requests[0]["input"] if item.get("type") == "function_call_output"]
    assert len(outputs) == 2
    assert _sent_outputs(client.requests[0]) == {
        "c0": {"ok": True, "hooked": True},
        "c1": {"ok": True, "hooked": True},
    }

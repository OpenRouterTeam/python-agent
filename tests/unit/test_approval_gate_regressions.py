"""Approval-gate regressions ported from upstream PR #94."""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Mapping

import pytest
from pydantic import BaseModel

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, step_count_is, tool
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    make_response,
    text_response,
    tool_call_response,
)


async def test_allow_final_response_pauses_instead_of_executing_an_approval_gated_tool() -> None:
    state = MemoryStateAccessor()
    executed: List[Any] = []

    def execute(params: Any, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    gated = tool(
        name="deploy",
        input_schema=dict,
        output_schema=dict,
        execute=execute,
        require_approval=True,
    )
    client = QueuedClient([tool_call_response("r1", "deploy")])

    response = await call_model(
        client,
        {
            "model": "test-model",
            "input": "deploy",
            "tools": [gated],
            "state": state,
            "stop_when": step_count_is(0),
            "allow_final_response": True,
        },
    ).get_response()

    assert response["id"] == "r1"
    assert executed == []
    assert len(client.requests) == 1
    assert state.stored is not None
    assert state.stored.status == "awaiting_approval"
    assert [call.name for call in state.stored.pending_tool_calls or []] == ["deploy"]


async def test_allow_final_response_honors_permission_request_deny() -> None:
    executed: List[Any] = []
    permission_requests: List[Any] = []
    hooks = HooksManager()

    def deny(payload: Any, _context: Any) -> Any:
        permission_requests.append(payload)
        return {"decision": "deny", "reason": "policy denied"}

    hooks.on(HookName.PermissionRequest.value, HookEntry(handler=deny))

    def execute(params: Any, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    gated = tool(
        name="deploy",
        input_schema=dict,
        output_schema=dict,
        execute=execute,
        require_approval=True,
    )
    client = QueuedClient([tool_call_response("r1", "deploy"), text_response("r2", "not deployed")])

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "deploy",
            "tools": [gated],
            "hooks": hooks,
            "stop_when": step_count_is(0),
            "allow_final_response": True,
        },
    ).get_text()

    assert text == "not deployed"
    assert executed == []
    assert len(permission_requests) == 1
    rejection = next(item for item in client.requests[1]["input"] if item.get("type") == "function_call_output")
    assert "policy denied" in rejection["output"]


async def test_allow_final_response_persists_ungated_results_before_approval_pause() -> None:
    state = MemoryStateAccessor()
    executions = {"lookup": 0, "deploy": 0}

    def execute_lookup(_params: Any, _context: Any) -> Any:
        executions["lookup"] += 1
        return {"value": 42}

    def execute_deploy(_params: Any, _context: Any) -> Any:
        executions["deploy"] += 1
        return {"ok": True}

    lookup = tool(name="lookup", input_schema=dict, output_schema=dict, execute=execute_lookup)
    deploy = tool(
        name="deploy",
        input_schema=dict,
        output_schema=dict,
        execute=execute_deploy,
        require_approval=True,
    )
    response = make_response(
        "r1",
        [function_call_item("call_lookup", "lookup"), function_call_item("call_deploy", "deploy")],
    )

    await call_model(
        QueuedClient([response]),
        {
            "model": "test-model",
            "input": "lookup then deploy",
            "tools": [lookup, deploy],
            "state": state,
            "stop_when": step_count_is(0),
        },
    ).get_response()

    assert executions == {"lookup": 1, "deploy": 0}
    assert state.stored is not None
    assert [call.name for call in state.stored.pending_tool_calls or []] == ["deploy"]
    assert [result.name for result in state.stored.unsent_tool_results or []] == ["lookup"]


async def test_tool_approval_predicate_receives_schema_defaults() -> None:
    class DeployInput(BaseModel):
        dangerous: bool = True

    state = MemoryStateAccessor()
    observed: List[bool] = []
    executed: List[Any] = []

    def needs_approval(params: Mapping[str, Any], _context: Any) -> bool:
        observed.append(params["dangerous"])
        return params["dangerous"]

    def execute(params: Any, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    gated = tool(
        name="deploy",
        input_schema=DeployInput,
        output_schema=dict,
        execute=execute,
        require_approval=needs_approval,
    )

    await call_model(
        QueuedClient([tool_call_response("r1", "deploy", arguments="{}")]),
        {"model": "test-model", "input": "deploy", "tools": [gated], "state": state},
    ).get_response()

    assert observed == [True]
    assert executed == []
    assert state.stored is not None and state.stored.status == "awaiting_approval"


async def test_call_level_approval_predicate_receives_schema_normalized_call() -> None:
    class DeployInput(BaseModel):
        dangerous: bool = True

    state = MemoryStateAccessor()
    observed: List[bool] = []

    def needs_approval(call: Any, _context: Any) -> bool:
        observed.append(call.arguments["dangerous"])
        return call.arguments["dangerous"]

    deploy = tool(
        name="deploy",
        input_schema=DeployInput,
        output_schema=dict,
        execute=lambda params, ctx: {"ok": True},
    )

    await call_model(
        QueuedClient([tool_call_response("r1", "deploy", arguments="{}")]),
        {
            "model": "test-model",
            "input": "deploy",
            "tools": [deploy],
            "state": state,
            "require_approval": needs_approval,
        },
    ).get_response()

    assert observed == [True]
    assert state.stored is not None and state.stored.status == "awaiting_approval"


async def test_pre_tool_use_mutation_is_approved_once_and_persists_across_resume() -> None:
    class DeployInput(BaseModel):
        dangerous: bool = False

    state = MemoryStateAccessor()
    hooks = HooksManager()
    pre_tool_use_calls: List[Any] = []
    predicate_values: List[bool] = []
    executed: List[DeployInput] = []

    def mutate(payload: Any, _context: Any) -> Any:
        pre_tool_use_calls.append(payload)
        return {"mutated_input": {"dangerous": True}}

    def needs_approval(params: Mapping[str, Any], _context: Any) -> bool:
        predicate_values.append(params["dangerous"])
        return params["dangerous"]

    def execute(params: DeployInput, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    hooks.on(HookName.PreToolUse.value, HookEntry(handler=mutate))
    gated = tool(
        name="deploy",
        input_schema=DeployInput,
        output_schema=dict,
        execute=execute,
        require_approval=needs_approval,
    )

    await call_model(
        QueuedClient([tool_call_response("r1", "deploy", arguments='{"dangerous": false}')]),
        {"model": "test-model", "input": "deploy", "tools": [gated], "state": state, "hooks": hooks},
    ).get_response()

    assert predicate_values == [True]
    assert len(pre_tool_use_calls) == 1
    assert state.stored is not None
    pending = state.stored.pending_tool_calls or []
    assert pending[0].arguments == {"dangerous": True}
    assert pending[0].pre_tool_use_applied is True

    resumed = call_model(
        QueuedClient([text_response("r2", "deployed")]),
        {
            "model": "test-model",
            "input": "continue",
            "tools": [gated],
            "state": state,
            "hooks": hooks,
            "approve_tool_calls": [pending[0].id],
        },
    )
    assert await resumed.get_text() == "deployed"
    assert len(pre_tool_use_calls) == 1
    assert len(executed) == 1 and executed[0].dangerous is True


async def test_invalid_tool_input_fails_closed_before_predicate() -> None:
    class DeployInput(BaseModel):
        dangerous: bool

    state = MemoryStateAccessor()
    predicate_calls: List[Any] = []

    def needs_approval(params: Any, _context: Any) -> bool:
        predicate_calls.append(params)
        return False

    gated = tool(
        name="deploy",
        input_schema=DeployInput,
        output_schema=dict,
        execute=lambda params, ctx: {"ok": True},
        require_approval=needs_approval,
    )

    await call_model(
        QueuedClient([tool_call_response("r1", "deploy", arguments="{}")]),
        {"model": "test-model", "input": "deploy", "tools": [gated], "state": state},
    ).get_response()

    assert predicate_calls == []
    assert state.stored is not None and state.stored.status == "awaiting_approval"


# -- approval decision validation and paused resumes (upstream #131: #517, #518)


def _output_call_ids(request: Mapping[str, Any]) -> List[str]:
    # Outgoing items use snake_case `call_id`, not upstream's `callId`:
    # `ModelResult._send` normalizes at the transport boundary.
    return [item["call_id"] for item in request["input"] if item.get("type") == "function_call_output"]


class _Gated:
    def __init__(self) -> None:
        self.executions = 0
        self.tool = tool(
            name="gated",
            input_schema=dict,
            output_schema=dict,
            execute=self._execute,
            require_approval=True,
        )

    def _execute(self, _params: Any, _context: Any) -> Any:
        self.executions += 1
        return {"ok": True}


async def _pause_on_gated_calls(call_ids: List[str]) -> "tuple[_Gated, MemoryStateAccessor]":
    gated = _Gated()
    state = MemoryStateAccessor()
    response = make_response("resp_pause", [function_call_item(call_id, "gated") for call_id in call_ids])
    await call_model(
        QueuedClient([response]),
        {"model": "test-model", "input": "run the gated action", "tools": [gated.tool], "state": state},
    ).get_response()
    assert state.stored is not None and state.stored.status == "awaiting_approval"
    assert gated.executions == 0
    return gated, state


async def _pause_on_hitl_call() -> "tuple[Any, MemoryStateAccessor, List[Any], List[Any]]":
    called: List[Any] = []
    received: List[Any] = []

    def on_tool_called(params: Any, _context: Any) -> Any:
        called.append(params)
        return None

    def on_response_received(raw: Any, _context: Any) -> Any:
        received.append(raw)
        return {"answer": str(raw["answer"]).upper()}

    review = tool(
        name="gated",
        input_schema=dict,
        output_schema=dict,
        on_tool_called=on_tool_called,
        on_response_received=on_response_received,
    )
    state = MemoryStateAccessor()
    await call_model(
        QueuedClient([tool_call_response("resp_hitl", "gated", call_id="call_hitl")]),
        {"model": "test-model", "input": "run", "tools": [review], "state": state},
    ).get_response()
    assert state.stored is not None and state.stored.status == "awaiting_hitl"
    assert len(called) == 1
    return review, state, called, received


def _caller_output(call_id: str, output: str) -> Dict[str, Any]:
    return {"type": "function_call_output", "id": f"output_{call_id}", "callId": call_id, "output": output}


async def test_executes_an_approved_call_once_when_its_id_is_listed_twice() -> None:
    gated, state = await _pause_on_gated_calls(["call_1"])
    client = QueuedClient([text_response("resp_done", "Done.")])

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated.tool],
            "state": state,
            "approve_tool_calls": ["call_1", "call_1"],
        },
    ).get_text()

    assert text == "Done."
    assert gated.executions == 1
    assert _output_call_ids(client.requests[0]) == ["call_1"]


async def test_records_a_rejection_once_when_its_id_is_listed_twice() -> None:
    gated, state = await _pause_on_gated_calls(["call_1"])
    client = QueuedClient([text_response("resp_done", "Done.")])

    await call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated.tool],
            "state": state,
            "reject_tool_calls": ["call_1", "call_1"],
        },
    ).get_response()

    assert gated.executions == 0
    assert _output_call_ids(client.requests[0]) == ["call_1"]


async def test_refuses_an_id_that_is_both_approved_and_rejected_before_anything_runs() -> None:
    gated, state = await _pause_on_gated_calls(["call_1", "call_2"])
    before = state.stored
    client = QueuedClient([])

    with pytest.raises(ValueError, match="both approved and rejected: call_2"):
        call_model(
            client,
            {
                "model": "test-model",
                "input": [],
                "tools": [gated.tool],
                "state": state,
                "approve_tool_calls": ["call_1", "call_2"],
                "reject_tool_calls": ["call_2"],
            },
        )

    assert gated.executions == 0
    assert client.requests == []
    assert state.stored is before


async def test_stays_awaiting_approval_and_sends_no_request_when_resumed_without_decisions() -> None:
    gated, state = await _pause_on_gated_calls(["call_1"])
    before = state.stored
    saves_before = len(state.saved)
    client = QueuedClient([text_response("resp_should_not_be_requested", "nope")])

    result = call_model(
        client, {"model": "test-model", "input": "run the gated action", "tools": [gated.tool], "state": state}
    )

    with pytest.raises(RuntimeError, match="awaiting approval.*call_1"):
        await result.get_response()
    with pytest.raises(RuntimeError, match="awaiting approval"):
        await result.get_text()
    assert await result.requires_approval() is True
    assert [call.id for call in await result.get_pending_tool_calls()] == ["call_1"]

    assert client.requests == []
    assert gated.executions == 0
    # Nothing was saved: the state object is the one the pause wrote.
    assert state.stored is before
    assert len(state.saved) == saves_before

    # The pause still resolves normally once a decision is supplied.
    await call_model(
        client,
        {"model": "test-model", "input": [], "tools": [gated.tool], "state": state, "approve_tool_calls": ["call_1"]},
    ).get_response()
    assert gated.executions == 1
    assert state.stored is not None and state.stored.status == "complete"


async def test_stays_awaiting_hitl_and_sends_no_request_when_resumed_without_decisions() -> None:
    review, state, called, received = await _pause_on_hitl_call()
    client = QueuedClient([text_response("resp_should_not_be_requested", "nope")])

    result = call_model(client, {"model": "test-model", "input": [], "tools": [review], "state": state})

    with pytest.raises(RuntimeError, match="awaiting HITL input.*call_hitl"):
        await result.get_response()
    assert client.requests == []
    assert len(called) == 1
    assert received == []
    assert state.stored is not None and state.stored.status == "awaiting_hitl"


async def test_reports_the_pause_when_decisions_cover_only_some_pending_calls() -> None:
    gated, state = await _pause_on_gated_calls(["call_1", "call_2"])
    client = QueuedClient([])

    result = call_model(
        client,
        {"model": "test-model", "input": [], "tools": [gated.tool], "state": state, "approve_tool_calls": ["call_1"]},
    )

    with pytest.raises(RuntimeError, match="awaiting approval.*call_2"):
        await result.get_response()
    assert gated.executions == 1
    assert client.requests == []
    assert state.stored is not None and state.stored.status == "awaiting_approval"
    assert [call.id for call in state.stored.pending_tool_calls or []] == ["call_2"]

    # The executed result is replayed, exactly once, when the rest is decided.
    final_client = QueuedClient([text_response("resp_done", "Done.")])
    await call_model(
        final_client,
        {"model": "test-model", "input": [], "tools": [gated.tool], "state": state, "approve_tool_calls": ["call_2"]},
    ).get_response()
    assert gated.executions == 2
    assert _output_call_ids(final_client.requests[0]) == ["call_1", "call_2"]


async def test_resumes_awaiting_hitl_when_input_carries_an_output_for_the_paused_call() -> None:
    review, state, called, received = await _pause_on_hitl_call()
    client = QueuedClient([text_response("resp_done", "Done.")])

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": [_caller_output("call_hitl", '{"answer":"yes"}')],
            "tools": [review],
            "state": state,
        },
    ).get_text()

    assert text == "Done."
    assert received == [{"answer": "yes"}]
    assert len(called) == 1
    assert len(client.requests) == 1
    outputs = [item for item in client.requests[0]["input"] if item.get("type") == "function_call_output"]
    assert [(item["call_id"], item["output"]) for item in outputs] == [("call_hitl", '{"answer":"YES"}')]
    assert state.stored is not None and state.stored.status == "complete"


async def test_resolves_a_function_valued_input_once_when_it_resumes_awaiting_hitl() -> None:
    review, state, _called, received = await _pause_on_hitl_call()
    client = QueuedClient([text_response("resp_done", "Done.")])
    input_calls: List[Any] = []

    async def input_fn(turn: Any) -> Any:
        input_calls.append(turn)
        return [_caller_output("call_hitl", '{"answer":"yes"}')]

    text = await call_model(
        client, {"model": "test-model", "input": input_fn, "tools": [review], "state": state}
    ).get_text()

    assert text == "Done."
    assert len(input_calls) == 1
    assert len(received) == 1


async def test_stays_awaiting_hitl_when_input_has_no_output_for_a_pending_call_and_says_it_was_dropped() -> None:
    review, state, _called, received = await _pause_on_hitl_call()
    before = state.stored
    client = QueuedClient([])

    for supplied in ["a new user message", [_caller_output("call_other", '{"answer":"yes"}')]]:
        result = call_model(client, {"model": "test-model", "input": supplied, "tools": [review], "state": state})
        with pytest.raises(
            RuntimeError,
            match="awaiting HITL input.*call_hitl.*function_call_output.*input supplied with this call was not sent",
        ):
            await result.get_response()

    assert client.requests == []
    assert received == []
    assert state.stored is before


async def test_stays_awaiting_approval_when_input_carries_an_output_for_the_gated_call() -> None:
    gated, state = await _pause_on_gated_calls(["call_1"])
    before = state.stored
    client = QueuedClient([])

    result = call_model(
        client,
        {
            "model": "test-model",
            "input": [_caller_output("call_1", '{"ok":true}')],
            "tools": [gated.tool],
            "state": state,
        },
    )

    with pytest.raises(RuntimeError, match="awaiting approval.*call_1.*input supplied with this call was not sent"):
        await result.get_response()
    assert client.requests == []
    assert gated.executions == 0
    assert state.stored is before


async def test_rejects_every_response_and_stream_getter_with_the_awaiting_error_on_a_paused_resume() -> None:
    gated, state = await _pause_on_gated_calls(["call_1"])
    before = state.stored
    client = QueuedClient([])
    result = call_model(client, {"model": "test-model", "input": [], "tools": [gated.tool], "state": state})

    async def first(stream: Any) -> Any:
        return await stream.__anext__()

    consumers = {
        "get_response": lambda: result.get_response(),
        "get_text": lambda: result.get_text(),
        "get_tool_calls": lambda: result.get_tool_calls(),
        "get_text_stream": lambda: first(result.get_text_stream()),
        "get_reasoning_stream": lambda: first(result.get_reasoning_stream()),
        "get_full_responses_stream": lambda: first(result.get_full_responses_stream()),
        "get_items_stream": lambda: first(result.get_items_stream()),
        "get_new_messages_stream": lambda: first(result.get_new_messages_stream()),
        "get_tool_stream": lambda: first(result.get_tool_stream()),
        "get_tool_calls_stream": lambda: first(result.get_tool_calls_stream()),
    }
    raised: List[str] = []
    for name, consume in consumers.items():
        with pytest.raises(RuntimeError, match="awaiting approval.*call_1"):
            await consume()
        raised.append(name)
    assert raised == list(consumers)

    assert await result.requires_approval() is True
    assert [call.id for call in await result.get_pending_tool_calls()] == ["call_1"]
    assert (await result.get_state()).status == "awaiting_approval"
    assert client.requests == []
    assert state.stored is before


@pytest.mark.parametrize(
    ("status", "pending"),
    [("awaiting_approval", []), ("awaiting_approval", None), ("awaiting_hitl", [])],
)
async def test_continues_a_paused_status_with_nothing_pending(status: str, pending: Any) -> None:
    gated, state = await _pause_on_gated_calls(["call_1"])
    assert state.stored is not None
    state.stored = dataclasses.replace(state.stored, status=status, pending_tool_calls=pending)
    client = QueuedClient([text_response("resp_done", "Done.")])

    text = await call_model(
        client, {"model": "test-model", "input": [], "tools": [gated.tool], "state": state}
    ).get_text()

    assert text == "Done."
    assert len(client.requests) == 1
    assert gated.executions == 0
    assert state.stored is not None and state.stored.status == "complete"


async def test_caps_the_pending_ids_listed_and_omits_the_input_note_when_no_input_was_supplied() -> None:
    call_ids = [f"call_{index + 1}" for index in range(25)]
    gated, state = await _pause_on_gated_calls(call_ids)

    with pytest.raises(RuntimeError) as caught:
        await call_model(
            QueuedClient([]), {"model": "test-model", "input": [], "tools": [gated.tool], "state": state}
        ).get_response()

    message = str(caught.value)
    assert "call_1, call_2," in message
    assert "call_10, ... (15 more)" in message
    assert "call_11" not in message
    assert "was not sent" not in message


async def test_a_pre_tool_use_mutation_on_resume_needs_its_own_approval() -> None:
    # Upstream: "does not let a duplicated ID bypass re-approval after a
    # PreToolUse mutation". The human approved {"v": "reviewed"}; a hook that
    # rewrites the arguments on resume must not ride on that approval.
    executed: List[Any] = []

    def execute(params: Any, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    gated = tool(
        name="gated", input_schema=dict, output_schema=dict, execute=execute, require_approval=lambda _p, _c: True
    )
    state = MemoryStateAccessor()
    await call_model(
        QueuedClient([tool_call_response("resp_pause", "gated", call_id="call_1", arguments='{"v":"reviewed"}')]),
        {"model": "test-model", "input": "go", "tools": [gated], "state": state},
    ).get_response()
    assert state.stored is not None and state.stored.status == "awaiting_approval"

    hooks = HooksManager()
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda _payload, _ctx: {"mutated_input": {"v": "mutated"}}))
    client = QueuedClient([])
    result = call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated],
            "hooks": hooks,
            "state": state,
            "approve_tool_calls": ["call_1", "call_1"],
        },
    )

    with pytest.raises(RuntimeError, match="awaiting approval.*call_1"):
        await result.get_response()
    assert executed == []
    assert client.requests == []
    assert state.stored is not None and state.stored.status == "awaiting_approval"
    pending = state.stored.pending_tool_calls or []
    assert [(c.id, c.name, c.arguments, c.pre_tool_use_applied) for c in pending] == [
        ("call_1", "gated", {"v": "mutated"}, True)
    ]

    # Approving the mutated arguments runs them exactly once, without
    # re-applying the hook.
    final_client = QueuedClient([text_response("resp_done", "Done.")])
    await call_model(
        final_client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated],
            "hooks": hooks,
            "state": state,
            "approve_tool_calls": ["call_1"],
        },
    ).get_response()
    assert executed == [{"v": "mutated"}]
    assert len(final_client.requests) == 1


async def test_a_resume_mutation_under_a_bare_true_approval_executes_the_mutated_input() -> None:
    # `require_approval=True` has no predicate that could decide differently on
    # the mutated arguments, so upstream does not re-gate it.
    executed: List[Any] = []

    def execute(params: Any, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    gated = tool(name="gated", input_schema=dict, output_schema=dict, execute=execute, require_approval=True)
    state = MemoryStateAccessor()
    await call_model(
        QueuedClient([tool_call_response("resp_pause", "gated", call_id="call_1", arguments='{"v":"reviewed"}')]),
        {"model": "test-model", "input": "go", "tools": [gated], "state": state},
    ).get_response()

    hooks = HooksManager()
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda _payload, _ctx: {"mutated_input": {"v": "mutated"}}))
    client = QueuedClient([text_response("resp_done", "Done.")])
    await call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated],
            "hooks": hooks,
            "state": state,
            "approve_tool_calls": ["call_1"],
        },
    ).get_response()

    assert executed == [{"v": "mutated"}]
    assert len(client.requests) == 1


async def test_permission_request_deny_rejects_a_resume_mutation_without_running_it() -> None:
    executed: List[Any] = []

    def execute(params: Any, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    gated = tool(
        name="gated", input_schema=dict, output_schema=dict, execute=execute, require_approval=lambda _p, _c: True
    )
    state = MemoryStateAccessor()
    await call_model(
        QueuedClient([tool_call_response("resp_pause", "gated", call_id="call_1", arguments='{"v":"reviewed"}')]),
        {"model": "test-model", "input": "go", "tools": [gated], "state": state},
    ).get_response()

    hooks = HooksManager()
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda _payload, _ctx: {"mutated_input": {"v": "mutated"}}))
    permission_requests: List[Any] = []

    def deny(payload: Any, _ctx: Any) -> Any:
        permission_requests.append(payload)
        return {"decision": "deny", "reason": "mutation not allowed"}

    hooks.on(HookName.PermissionRequest.value, HookEntry(handler=deny))
    client = QueuedClient([text_response("resp_done", "Done.")])
    await call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated],
            "hooks": hooks,
            "state": state,
            "approve_tool_calls": ["call_1"],
        },
    ).get_response()

    assert executed == []
    assert [p["tool_input"] for p in permission_requests] == [{"v": "mutated"}]
    outputs = [item for item in client.requests[0]["input"] if item.get("type") == "function_call_output"]
    assert len(outputs) == 1
    assert outputs[0]["call_id"] == "call_1"
    assert "mutation not allowed" in outputs[0]["output"]


async def test_an_invalid_pre_tool_use_mutation_on_resume_is_rejected_with_post_tool_use_failure() -> None:
    class Strict(BaseModel):
        v: str

    executed: List[Any] = []
    failures: List[Any] = []

    def execute(params: Any, _context: Any) -> Any:
        executed.append(params)
        return {"ok": True}

    gated = tool(
        name="gated", input_schema=Strict, output_schema=dict, execute=execute, require_approval=lambda _p, _c: True
    )
    state = MemoryStateAccessor()
    await call_model(
        QueuedClient([tool_call_response("resp_pause", "gated", call_id="call_1", arguments='{"v":"reviewed"}')]),
        {"model": "test-model", "input": "go", "tools": [gated], "state": state},
    ).get_response()

    hooks = HooksManager()
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda _payload, _ctx: {"mutated_input": {"v": 123}}))
    hooks.on(HookName.PostToolUseFailure.value, HookEntry(handler=lambda payload, _ctx: failures.append(payload)))
    client = QueuedClient([text_response("resp_done", "Done.")])
    await call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated],
            "hooks": hooks,
            "state": state,
            "approve_tool_calls": ["call_1"],
        },
    ).get_response()

    # Never paused again for a human to approve arguments that cannot run.
    assert executed == []
    assert len(client.requests) == 1
    outputs = [item for item in client.requests[0]["input"] if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["call_1"]
    assert 'PreToolUse produced invalid input for \\"gated\\"' in outputs[0]["output"]
    assert [f["error"] for f in failures] == ['PreToolUse produced invalid input for "gated"']


async def test_rejecting_a_prepared_call_emits_post_tool_use_failure_once() -> None:
    hooks = HooksManager()
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda _payload, _ctx: None))
    failures: List[Any] = []
    hooks.on(HookName.PostToolUseFailure.value, HookEntry(handler=lambda payload, _ctx: failures.append(payload)))
    gated = _Gated()
    state = MemoryStateAccessor()
    await call_model(
        QueuedClient([tool_call_response("resp_pause", "gated", call_id="call_1")]),
        {"model": "test-model", "input": "go", "tools": [gated.tool], "state": state, "hooks": hooks},
    ).get_response()
    assert state.stored is not None
    assert [c.pre_tool_use_applied for c in state.stored.pending_tool_calls or []] == [True]

    client = QueuedClient([text_response("resp_done", "Done.")])
    await call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated.tool],
            "hooks": hooks,
            "state": state,
            "reject_tool_calls": ["call_1"],
        },
    ).get_response()

    assert gated.executions == 0
    assert [(f["tool_name"], f["error"]) for f in failures] == [("gated", "Rejected by user")]
    outputs = [item for item in client.requests[0]["input"] if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in outputs] == ["call_1"]
    assert "Rejected by user" in outputs[0]["output"]


async def test_resume_outputs_follow_upstream_order_approvals_then_rejections() -> None:
    gated, state = await _pause_on_gated_calls(["call_1", "call_2", "call_3"])
    client = QueuedClient([text_response("resp_done", "Done.")])

    await call_model(
        client,
        {
            "model": "test-model",
            "input": [],
            "tools": [gated.tool],
            "state": state,
            "approve_tool_calls": ["call_3", "call_1"],
            "reject_tool_calls": ["call_2"],
        },
    ).get_response()

    assert gated.executions == 2
    assert _output_call_ids(client.requests[0]) == ["call_3", "call_1", "call_2"]


async def test_a_hook_mutation_is_parsed_once_by_a_transforming_schema() -> None:
    # Upstream "keeps hook-mutated arguments raw across approval and execution
    # transforms": the mutation is stored raw and `input_schema` transforms it
    # exactly once, when the tool executes.
    from pydantic import field_validator

    class Tagged(BaseModel):
        v: str

        @field_validator("v")
        @classmethod
        def tag(cls, value: str) -> str:
            return f"{value}:n"

    executed: List[str] = []

    def execute(params: Tagged, _context: Any) -> Any:
        executed.append(params.v)
        return {"ok": True}

    hooks = HooksManager()
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda _payload, _ctx: {"mutated_input": {"v": "hook"}}))
    gated = tool(
        name="gated", input_schema=Tagged, output_schema=dict, execute=execute, require_approval=lambda _p, _c: True
    )
    state = MemoryStateAccessor()
    await call_model(
        QueuedClient([tool_call_response("resp_pause", "gated", call_id="call_1", arguments='{"v":"model"}')]),
        {"model": "test-model", "input": "go", "tools": [gated], "state": state, "hooks": hooks},
    ).get_response()
    assert state.stored is not None
    assert [c.arguments for c in state.stored.pending_tool_calls or []] == [{"v": "hook"}]

    await call_model(
        QueuedClient([text_response("resp_done", "Done.")]),
        {
            "model": "test-model",
            "input": [],
            "tools": [gated],
            "hooks": hooks,
            "state": state,
            "approve_tool_calls": ["call_1"],
        },
    ).get_response()

    assert executed == ["hook:n"]

"""Approval-gate regressions ported from upstream PR #94."""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pytest
from pydantic import BaseModel, field_validator

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, step_count_is, tool
from openrouter_agent.tool_executor import (
    execute_generator_tool,
    execute_hitl_tool,
    execute_regular_tool,
    prepare_unified_invocation,
)
from openrouter_agent.tool_types import ConversationState, ParsedToolCall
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

    # The model's input is gated first, then the hook's mutation is gated again.
    assert predicate_values == [False, True]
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


class Recorder:
    """Records call arguments and returns a fixed value (or `value(*args)` when callable)."""

    def __init__(self, value: Any = None) -> None:
        self.value = value
        self.calls: List[Tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> Any:
        self.calls.append(args)
        return self.value(*args) if callable(self.value) else self.value

    @property
    def count(self) -> int:
        return len(self.calls)

    @property
    def inputs(self) -> List[Any]:
        """First argument of every call, with models dumped to plain dicts."""
        return [call[0].model_dump() if isinstance(call[0], BaseModel) else call[0] for call in self.calls]


class GuardedArgs(BaseModel):
    dangerous: bool


class TargetArgs(BaseModel):
    target: str


class ValueArgs(BaseModel):
    value: str


def _hooks(**handlers: Any) -> HooksManager:
    hooks = HooksManager()
    for name, handler in handlers.items():
        hooks.on(name, HookEntry(handler=handler))
    return hooks


def _guarded(execute: Any, require_approval: Any, *, name: str = "guarded_action", schema: Any = GuardedArgs) -> Any:
    return tool(name=name, input_schema=schema, output_schema=dict, execute=execute, require_approval=require_approval)


def _nested(depth: int) -> str:
    return '{"child":' * depth + "{}" + "}" * depth


# -- approval uses the post-PreToolUse arguments that execute would receive --------------


async def test_hook_cannot_rewrite_safe_arguments_into_an_unapproved_dangerous_call() -> None:
    predicate = Recorder(lambda params, _ctx: params["dangerous"])
    execute = Recorder({"ok": True})
    state = MemoryStateAccessor()
    client = QueuedClient(
        [tool_call_response("r1", "guarded_action", call_id="call_guarded", arguments='{"dangerous":false}')]
    )

    await call_model(
        client,
        {
            "model": "test-model",
            "input": "run the guarded action",
            "tools": [_guarded(execute, predicate)],
            "hooks": _hooks(PreToolUse=lambda _p, _c: {"mutated_input": {"dangerous": True}}),
            "state": state,
        },
    ).get_response()

    assert predicate.calls[-1] == ({"dangerous": True}, {"number_of_turns": 0})
    assert execute.count == 0
    assert state.stored is not None and state.stored.status == "awaiting_approval"
    assert state.stored.pending_tool_calls == [
        ParsedToolCall("call_guarded", "guarded_action", {"dangerous": True}, pre_tool_use_applied=True)
    ]


async def test_circular_hook_mutation_does_not_abort_the_run_or_execute() -> None:
    circular: Dict[str, Any] = {}
    circular["self"] = circular
    predicate = Recorder(False)
    execute = Recorder({"ok": True})
    guarded = _guarded(execute, predicate, name="circular_mutation", schema=dict)
    client = QueuedClient(
        [
            tool_call_response("r1", "circular_mutation", call_id="call_circular_mutation"),
            text_response("r2", "done"),
        ]
    )

    response = await call_model(
        client,
        {
            "model": "test-model",
            "input": "run",
            "tools": [guarded],
            "hooks": _hooks(PreToolUse=lambda _p, _c: {"mutated_input": circular}),
        },
    ).get_response()

    assert response["id"] == "r2"
    assert predicate.count == 2
    assert predicate.calls[-1][0]["self"] is not None
    assert predicate.calls[-1][1] == {"number_of_turns": 0}
    assert execute.count == 0


async def test_deeply_nested_invalid_input_is_left_to_normal_validation() -> None:
    execute = Recorder({"ok": True})
    state = MemoryStateAccessor()
    client = QueuedClient(
        [tool_call_response("r1", "deep_invalid", call_id="call_deep_invalid", arguments=_nested(200))]
    )

    response = await call_model(
        client,
        {
            "model": "test-model",
            "input": "run",
            "tools": [_guarded(execute, lambda _p, _c: False, name="deep_invalid", schema=TargetArgs)],
            "state": state,
        },
    ).get_response()

    assert response["id"] == "r1"
    assert state.stored is not None and state.stored.status == "awaiting_approval"
    assert execute.count == 0


async def test_identical_post_hook_calls_are_gated_independently_across_responses() -> None:
    predicate = Recorder(lambda params, _ctx: params["dangerous"])
    permission = Recorder({"decision": "allow"})
    execute = Recorder({"ok": True})

    def reused() -> Dict[str, Any]:
        # The same response id and call id twice: neither identifies an approval.
        return tool_call_response("r_reused", "guarded_action", call_id="call_reused", arguments='{"dangerous":false}')

    await call_model(
        QueuedClient([reused(), reused(), text_response("r_done", "Done.")]),
        {
            "model": "test-model",
            "input": "run twice",
            "tools": [_guarded(execute, predicate)],
            "hooks": _hooks(
                PreToolUse=lambda _p, _c: {"mutated_input": {"dangerous": True}}, PermissionRequest=permission
            ),
        },
    ).get_response()

    assert [params["dangerous"] for params in predicate.inputs].count(True) == 2
    assert permission.count == 2
    assert execute.count == 2


async def test_hook_mutated_arguments_stay_raw_across_approval_and_execution_transforms() -> None:
    class NormalizedArgs(BaseModel):
        value: str

        @field_validator("value")
        @classmethod
        def _normalize(cls, value: str) -> str:
            return f"{value}:normalized"

    predicate = Recorder(lambda params, _ctx: params["value"] == "hook:normalized")
    execute = Recorder({"value": "x"})
    state = MemoryStateAccessor()

    await call_model(
        QueuedClient(
            [
                tool_call_response("r1", "transformed", call_id="call_1", arguments='{"value":"wire"}'),
                text_response("r2", "ungated"),
            ]
        ),
        {
            "model": "test-model",
            "input": "run",
            "tools": [_guarded(execute, predicate, name="transformed", schema=NormalizedArgs)],
            "hooks": _hooks(PreToolUse=lambda _p, _c: {"mutated_input": {"value": "hook"}}),
            "state": state,
        },
    ).get_response()

    assert predicate.calls[-1] == ({"value": "hook:normalized"}, {"number_of_turns": 0})
    assert execute.count == 0
    assert state.stored is not None
    assert state.stored.pending_tool_calls == [
        ParsedToolCall("call_1", "transformed", {"value": "hook"}, pre_tool_use_applied=True)
    ]


async def test_type_changing_hook_mutation_is_executed_from_raw_input_exactly_once() -> None:
    class LengthArgs(BaseModel):
        value: int

        @field_validator("value", mode="before")
        @classmethod
        def _length(cls, value: Any) -> int:
            if not isinstance(value, str):
                raise ValueError("expected a string")
            return len(value)

    execute = Recorder({"ok": True})

    await call_model(
        QueuedClient(
            [
                tool_call_response("r1", "type_changing", call_id="call_1", arguments='{"value":"wire!"}'),
                text_response("r2", "done"),
            ]
        ),
        {
            "model": "test-model",
            "input": "run",
            "tools": [_guarded(execute, lambda _p, _c: False, name="type_changing", schema=LengthArgs)],
            "hooks": _hooks(PreToolUse=lambda _p, _c: {"mutated_input": {"value": "hook"}}),
        },
    ).get_response()

    assert execute.inputs == [{"value": 4}]


async def test_schema_invalid_model_arguments_are_gated_before_pre_tool_use() -> None:
    pre_tool_use = Recorder({"mutated_input": {"dangerous": True}})
    execute = Recorder({"ok": True})
    state = MemoryStateAccessor()

    await call_model(
        QueuedClient([tool_call_response("r1", "guarded_action", call_id="call_1")]),
        {
            "model": "test-model",
            "input": "run",
            "tools": [_guarded(execute, lambda params, _c: params["dangerous"])],
            "hooks": _hooks(PreToolUse=pre_tool_use),
            "state": state,
        },
    ).get_response()

    assert pre_tool_use.count == 0
    assert execute.count == 0
    assert state.stored is not None and state.stored.status == "awaiting_approval"


async def test_unconditional_approval_saves_reviewed_input_and_runs_the_hook_once_on_resume() -> None:
    pre_tool_use = Recorder(lambda p, _c: {"mutated_input": {"value": f"{p['tool_input']['value']}-prepared"}})
    permission = Recorder({"decision": "ask_user"})
    execute = Recorder({"ok": True})
    state = MemoryStateAccessor()
    base = {
        "model": "test-model",
        "input": "run the guarded action",
        "tools": [_guarded(execute, True, name="always_guarded", schema=ValueArgs)],
        "hooks": _hooks(PreToolUse=pre_tool_use, PermissionRequest=permission),
    }

    await call_model(
        QueuedClient([tool_call_response("r1", "always_guarded", call_id="call_1", arguments='{"value":"original"}')]),
        {**base, "state": state},
    ).get_response()

    assert [payload["tool_input"] for payload in permission.inputs] == [{"value": "original"}]
    assert state.stored is not None
    # No `pre_tool_use_applied`: the hook has not run, so the resume must run it.
    assert state.stored.pending_tool_calls == [ParsedToolCall("call_1", "always_guarded", {"value": "original"})]
    assert pre_tool_use.count == 0
    legacy = MemoryStateAccessor()
    legacy.stored = state.stored

    for index, accessor in enumerate((state, legacy), start=1):
        await call_model(
            QueuedClient([text_response(f"r_after_{index}", "Done.")]),
            {**base, "state": accessor, "approve_tool_calls": ["call_1"]},
        ).get_response()
        assert pre_tool_use.count == index
        assert permission.count == 1
        assert execute.inputs == [{"value": "original-prepared"}] * index


# -- every engine execute path validates before running the tool body --------------------


async def test_regular_tool_validates_before_running() -> None:
    execute = Recorder({})
    regular = tool(name="regular", input_schema=TargetArgs, execute=execute)

    result = await execute_regular_tool(regular, ParsedToolCall("c1", "regular", {}), {"number_of_turns": 1})

    assert execute.count == 0
    assert "target" in str(result["error"])


async def test_generator_tool_validates_before_running() -> None:
    started: List[Any] = []

    async def execute(params: Any, _ctx: Any) -> Any:
        started.append(params)
        yield {"done": True}

    generator = tool(name="generator", input_schema=TargetArgs, event_schema=dict, output_schema=dict, execute=execute)

    result = await execute_generator_tool(generator, ParsedToolCall("c2", "generator", {}), {"number_of_turns": 1})

    assert started == []
    assert "target" in str(result["error"])


async def test_hitl_tool_validates_before_running() -> None:
    on_tool_called = Recorder({})
    hitl = tool(name="hitl", input_schema=TargetArgs, output_schema=dict, on_tool_called=on_tool_called)

    result = await execute_hitl_tool(hitl, ParsedToolCall("c3", "hitl", {}), {"number_of_turns": 1})

    assert on_tool_called.count == 0
    assert result is not None
    assert "target" in str(result["error"])


async def test_unified_run_tool_validates_before_running() -> None:
    run = Recorder({})
    unified = tool(name="unified", input_schema=TargetArgs, run=run)

    result = await prepare_unified_invocation(unified, ParsedToolCall("c4", "unified", {}), {"number_of_turns": 1})

    assert run.count == 0
    assert isinstance(result, dict)
    assert "target" in str(result["error"])


# -- the allow_final_response path enforces the approval gate ----------------------------


async def test_gated_call_from_a_followup_response_pauses_when_stop_when_halts_the_loop() -> None:
    safe_execute, danger_execute = Recorder({"ok": True}), Recorder({"ok": True})
    state = MemoryStateAccessor()
    # One round completes, so step_count_is(1) halts the loop with the gated call pending.
    client = QueuedClient(
        [
            tool_call_response("r0", "safe", call_id="call_safe", arguments='{"target":"staging"}'),
            tool_call_response("r1", "danger", call_id="call_danger", arguments='{"target":"prod"}'),
        ]
    )
    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "do the thing",
            "tools": [
                tool(name="safe", input_schema=TargetArgs, output_schema=dict, execute=safe_execute),
                _guarded(danger_execute, True, name="danger", schema=TargetArgs),
            ],
            "state": state,
            "stop_when": step_count_is(1),
            "allow_final_response": True,
        },
    )

    await result.get_response()

    assert safe_execute.count == 1
    assert danger_execute.count == 0
    assert state.stored is not None and state.stored.status == "awaiting_approval"
    assert [call.id for call in state.stored.pending_tool_calls or []] == ["call_danger"]
    assert await result.requires_approval() is True
    # No final text-coercion request is made while paused.
    assert len(client.requests) == 2


async def test_non_gated_tool_still_runs_on_the_allow_final_response_path() -> None:
    execute = Recorder({"ok": True})
    client = QueuedClient(
        [
            tool_call_response("r0", "safe", call_id="call_safe", arguments='{"target":"staging"}'),
            text_response("r1", "Done."),
        ]
    )

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "do the safe thing",
            "tools": [tool(name="safe", input_schema=TargetArgs, output_schema=dict, execute=execute)],
            "state": MemoryStateAccessor(),
            "stop_when": step_count_is(0),
            "allow_final_response": True,
        },
    ).get_text()

    assert text == "Done."
    assert execute.count == 1
    assert len(client.requests) == 2


async def test_permission_deny_after_a_completed_round_saves_one_rejection_and_does_not_pause() -> None:
    safe_execute, danger_execute = Recorder({"ok": True}), Recorder({"ok": True})
    permission = Recorder({"decision": "deny", "reason": "blocked by policy"})
    state = MemoryStateAccessor()

    await call_model(
        QueuedClient(
            [
                tool_call_response("r0", "safe", call_id="call_safe", arguments='{"target":"staging"}'),
                tool_call_response("r1", "danger", call_id="call_danger", arguments='{"target":"prod"}'),
                text_response("r2", "Denied."),
            ]
        ),
        {
            "model": "test-model",
            "input": "do the thing",
            "tools": [
                tool(name="safe", input_schema=TargetArgs, output_schema=dict, execute=safe_execute),
                _guarded(danger_execute, True, name="danger", schema=TargetArgs),
            ],
            "hooks": _hooks(PermissionRequest=permission),
            "state": state,
            "stop_when": step_count_is(1),
            "allow_final_response": True,
        },
    ).get_response()

    assert permission.count == 1
    assert danger_execute.count == 0
    assert safe_execute.count == 1
    assert state.stored is not None and state.stored.status == "complete"
    outputs = [
        item["output"]
        for item in state.stored.messages
        if item.get("type") == "function_call_output" and item["callId"] == "call_danger"
    ]
    assert [json.loads(output) for output in outputs] == [{"error": "blocked by policy"}]


async def test_schema_invalid_arguments_that_no_hook_repairs_pause_with_the_raw_call() -> None:
    execute = Recorder({"ok": True})
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r0", "strict", call_id="call_strict")])

    await call_model(
        client,
        {
            "model": "test-model",
            "input": "do the strict thing",
            "tools": [
                _guarded(execute, lambda params, _c: len(params["target"]) > 3, name="strict", schema=TargetArgs)
            ],
            "state": state,
        },
    ).get_response()

    assert state.stored is not None and state.stored.status == "awaiting_approval"
    assert state.stored.pending_tool_calls == [ParsedToolCall("call_strict", "strict", {})]
    assert execute.count == 0
    assert len(client.requests) == 1


async def test_each_call_occurrence_is_gated_once_even_with_uncanonicalizable_arguments() -> None:
    # Upstream repeats one call_id inside the first response. The port refuses such a batch
    # (test_duplicate_call_ids.py), so its two calls have distinct ids here. The first
    # response is gated before the loop and visited again in it; the later response reuses
    # a call id and must still be gated.
    permission = Recorder({"decision": "allow"})
    execute = Recorder({"ok": True})
    deep = _nested(200)
    client = QueuedClient(
        [
            make_response(
                "r1",
                [function_call_item("call_deep", "danger", deep), function_call_item("call_deep_2", "danger", deep)],
            ),
            make_response("r2", [function_call_item("call_deep", "danger", deep)]),
            text_response("r3", "Done."),
        ]
    )

    await call_model(
        client,
        {
            "model": "test-model",
            "input": "do the thing",
            "tools": [_guarded(execute, True, name="danger", schema=dict)],
            "hooks": _hooks(PermissionRequest=permission),
        },
    ).get_response()

    assert permission.count == 3
    assert execute.count == 3


async def test_initial_response_is_gated_once_when_stop_when_fires_on_the_first_iteration() -> None:
    permission = Recorder({"decision": "allow"})
    execute = Recorder({"ok": True})
    client = QueuedClient(
        [
            tool_call_response("r0", "danger", call_id="call_danger", arguments='{"target":"prod"}'),
            text_response("r1", "Done."),
        ]
    )

    text = await call_model(
        client,
        {
            "model": "test-model",
            "input": "do the thing",
            "tools": [_guarded(execute, True, name="danger", schema=TargetArgs)],
            "hooks": _hooks(PermissionRequest=permission),
            "state": MemoryStateAccessor(),
            "stop_when": step_count_is(0),
            "allow_final_response": True,
        },
    ).get_text()

    # One PermissionRequest for the one gated call, not one per gate visit.
    assert permission.count == 1
    assert execute.count == 1
    assert text == "Done."


# -- decision validation and paused resumes ----------------------------------------------


@dataclasses.dataclass
class Paused:
    """A conversation paused on its first response."""

    tool: Any
    body: Recorder
    state: MemoryStateAccessor
    on_response_received: Optional[Recorder] = None

    def resume(self, client: QueuedClient, **extra: Any) -> Any:
        return call_model(
            client,
            {
                "model": "test-model",
                "input": "run the gated action",
                "tools": [self.tool],
                "state": self.state,
                **extra,
            },
        )

    @property
    def stored(self) -> ConversationState:
        assert self.state.stored is not None
        return self.state.stored


async def _pause(gated: Any, body: Recorder, call_ids: List[str], status: str) -> Paused:
    paused = Paused(gated, body, MemoryStateAccessor())
    response = make_response("r_pause", [function_call_item(call_id, "gated", '{"v":"x"}') for call_id in call_ids])
    await paused.resume(QueuedClient([response])).get_response()
    assert paused.stored.status == status
    return paused


async def _pause_on_gated_calls(call_ids: List[str]) -> Paused:
    execute = Recorder({"ok": True})
    paused = await _pause(_guarded(execute, True, name="gated", schema=dict), execute, call_ids, "awaiting_approval")
    assert execute.count == 0
    return paused


async def _pause_on_hitl_call() -> Paused:
    on_tool_called = Recorder(None)
    on_response_received = Recorder(lambda raw, _ctx: {"answer": str(raw["answer"]).upper()})
    review = tool(
        name="gated",
        input_schema=dict,
        output_schema=dict,
        on_tool_called=on_tool_called,
        on_response_received=on_response_received,
    )
    paused = await _pause(review, on_tool_called, ["call_hitl"], "awaiting_hitl")
    assert on_tool_called.count == 1
    paused.on_response_received = on_response_received
    return paused


def _caller_output(call_id: str, output: Any) -> Dict[str, Any]:
    return {
        "type": "function_call_output",
        "id": f"output_{call_id}",
        "callId": call_id,
        "output": json.dumps(output, separators=(",", ":")),
    }


def _sent_outputs(client: QueuedClient) -> List[Tuple[str, Any]]:
    # `call_id`, not upstream's `callId`: ModelResult._send normalizes it for the SDK.
    return [
        (item["call_id"], item["output"])
        for item in client.requests[0]["input"]
        if item.get("type") == "function_call_output"
    ]


async def test_approved_call_runs_once_when_its_id_is_listed_twice() -> None:
    paused = await _pause_on_gated_calls(["call_1"])
    client = QueuedClient([text_response("r_done", "Done.")])

    text = await paused.resume(client, approve_tool_calls=["call_1", "call_1"]).get_text()

    assert text == "Done."
    assert paused.body.count == 1
    assert _sent_outputs(client) == [("call_1", '{"ok":true}')]


async def test_rejection_is_recorded_once_when_its_id_is_listed_twice() -> None:
    paused = await _pause_on_gated_calls(["call_1"])
    client = QueuedClient([text_response("r_done", "Done.")])

    await paused.resume(client, reject_tool_calls=["call_1", "call_1"]).get_response()

    assert paused.body.count == 0
    assert _sent_outputs(client) == [("call_1", '{"error":"Rejected by user"}')]


async def test_refuses_an_id_both_approved_and_rejected_before_anything_runs() -> None:
    paused = await _pause_on_gated_calls(["call_1", "call_2"])
    before = paused.stored
    client = QueuedClient([])

    with pytest.raises(ValueError, match="both approved and rejected: call_2"):
        paused.resume(client, approve_tool_calls=["call_1", "call_2"], reject_tool_calls=["call_2"])

    assert paused.body.count == 0
    assert client.requests == []
    assert paused.stored == before


async def test_stays_awaiting_approval_and_sends_no_request_when_resumed_without_decisions() -> None:
    paused = await _pause_on_gated_calls(["call_1"])
    before = paused.stored
    client = QueuedClient([text_response("r_done", "Done.")])
    result = paused.resume(client)

    with pytest.raises(RuntimeError, match="awaiting approval.*call_1"):
        await result.get_response()
    with pytest.raises(RuntimeError, match="awaiting approval"):
        await result.get_text()
    assert await result.requires_approval() is True
    assert [call.id for call in await result.get_pending_tool_calls()] == ["call_1"]
    assert client.requests == []
    assert paused.body.count == 0
    assert paused.stored == before

    # The pause still resolves once a decision is supplied.
    await paused.resume(client, approve_tool_calls=["call_1"]).get_response()
    assert paused.body.count == 1
    assert paused.stored.status == "complete"


async def test_stays_awaiting_hitl_and_sends_no_request_when_resumed_without_decisions() -> None:
    paused = await _pause_on_hitl_call()
    client = QueuedClient([text_response("r_unused", "Done.")])

    with pytest.raises(RuntimeError, match="awaiting HITL input.*call_hitl"):
        await paused.resume(client).get_response()

    assert client.requests == []
    assert paused.body.count == 1
    assert paused.stored.status == "awaiting_hitl"


async def test_reports_the_pause_when_decisions_cover_only_some_pending_calls() -> None:
    paused = await _pause_on_gated_calls(["call_1", "call_2"])
    client = QueuedClient([])

    with pytest.raises(RuntimeError, match="awaiting approval.*call_2"):
        await paused.resume(client, approve_tool_calls=["call_1"]).get_response()

    assert paused.body.count == 1
    assert client.requests == []
    assert paused.stored.status == "awaiting_approval"
    assert [call.id for call in paused.stored.pending_tool_calls or []] == ["call_2"]


async def test_resumes_awaiting_hitl_when_input_carries_the_paused_calls_output() -> None:
    paused = await _pause_on_hitl_call()
    client = QueuedClient([text_response("r_done", "Done.")])

    text = await paused.resume(client, input=[_caller_output("call_hitl", {"answer": "yes"})]).get_text()

    assert text == "Done."
    assert paused.on_response_received is not None
    assert paused.on_response_received.inputs == [{"answer": "yes"}]
    # The paused call was not re-run; the model got the hook-transformed output.
    assert paused.body.count == 1
    assert len(client.requests) == 1
    assert _sent_outputs(client) == [("call_hitl", '{"answer":"YES"}')]
    assert paused.stored.status == "complete"


async def test_function_valued_input_is_resolved_once_when_it_resumes_awaiting_hitl() -> None:
    paused = await _pause_on_hitl_call()
    supply_input = Recorder([_caller_output("call_hitl", {"answer": "yes"})])

    text = await paused.resume(QueuedClient([text_response("r_done", "Done.")]), input=supply_input).get_text()

    assert text == "Done."
    assert supply_input.count == 1
    assert paused.on_response_received is not None
    assert paused.on_response_received.count == 1


@pytest.mark.parametrize(
    "input_value", ["a new user message", [_caller_output("call_other", {"answer": "yes"})]], ids=["text", "other-id"]
)
async def test_stays_awaiting_hitl_and_says_the_input_was_dropped_without_a_matching_output(input_value: Any) -> None:
    paused = await _pause_on_hitl_call()
    before = paused.stored
    client = QueuedClient([])
    message = "awaiting HITL input.*call_hitl.*function_call_output.*input supplied with this call was not sent"

    with pytest.raises(RuntimeError, match=message):
        await paused.resume(client, input=input_value).get_response()

    assert client.requests == []
    assert paused.on_response_received is not None
    assert paused.on_response_received.count == 0
    assert paused.stored == before


async def test_caller_made_output_does_not_release_an_approval_gate() -> None:
    paused = await _pause_on_gated_calls(["call_1"])
    before = paused.stored
    client = QueuedClient([])

    with pytest.raises(RuntimeError, match="awaiting approval.*call_1.*input supplied with this call was not sent"):
        await paused.resume(client, input=[_caller_output("call_1", {"ok": True})]).get_response()

    assert client.requests == []
    assert paused.body.count == 0
    assert paused.stored == before


async def test_every_response_and_stream_getter_rejects_with_the_awaiting_error() -> None:
    paused = await _pause_on_gated_calls(["call_1"])
    before = paused.stored
    client = QueuedClient([])
    result = paused.resume(client)

    for name in ("get_response", "get_text", "get_tool_calls"):
        with pytest.raises(RuntimeError, match="awaiting approval.*call_1"):
            await getattr(result, name)()
    for name in (
        "get_text_stream",
        "get_reasoning_stream",
        "get_full_responses_stream",
        "get_items_stream",
        "get_new_messages_stream",
        "get_tool_stream",
        "get_tool_calls_stream",
    ):
        with pytest.raises(RuntimeError, match="awaiting approval.*call_1"):
            await getattr(result, name)().__anext__()

    # Inspection still works on the paused conversation.
    assert await result.requires_approval() is True
    assert [call.id for call in await result.get_pending_tool_calls()] == ["call_1"]
    assert (await result.get_state()).status == "awaiting_approval"
    assert client.requests == []
    assert paused.stored == before


@pytest.mark.parametrize(
    ("status", "pending"), [("awaiting_approval", []), ("awaiting_approval", None), ("awaiting_hitl", [])]
)
async def test_continues_a_paused_state_with_nothing_pending(status: str, pending: Any) -> None:
    # There is no decision to wait for; staying paused would strand the conversation.
    paused = await _pause_on_gated_calls(["call_1"])
    paused.state.stored = dataclasses.replace(paused.stored, status=status, pending_tool_calls=pending)
    client = QueuedClient([text_response("r_done", "Done.")])

    assert await paused.resume(client).get_text() == "Done."
    assert len(client.requests) == 1
    assert paused.body.count == 0
    assert paused.stored.status == "complete"


async def test_awaiting_error_caps_listed_ids_and_omits_the_input_note_without_input() -> None:
    paused = await _pause_on_gated_calls([f"call_{index}" for index in range(1, 26)])

    with pytest.raises(RuntimeError) as caught:
        await paused.resume(QueuedClient([]), input=[]).get_response()

    message = str(caught.value)
    assert "call_1, call_2," in message
    assert "call_10, ... (15 more)" in message
    assert "call_11" not in message
    assert "was not sent" not in message


async def test_duplicated_approval_id_cannot_bypass_reapproval_after_a_hook_mutation() -> None:
    execute = Recorder({"ok": True})
    paused = await _pause(
        _guarded(execute, lambda _p, _c: True, name="gated", schema=dict), execute, ["call_1"], "awaiting_approval"
    )
    client = QueuedClient([])

    # The human approved {"v":"x"}; the mutated arguments need their own approval.
    with pytest.raises(RuntimeError, match="awaiting approval.*call_1"):
        await paused.resume(
            client,
            hooks=_hooks(PreToolUse=lambda _p, _c: {"mutated_input": {"v": "mutated"}}),
            approve_tool_calls=["call_1", "call_1"],
        ).get_response()

    assert execute.count == 0
    assert client.requests == []
    assert paused.stored.status == "awaiting_approval"
    assert paused.stored.pending_tool_calls == [
        ParsedToolCall("call_1", "gated", {"v": "mutated"}, pre_tool_use_applied=True)
    ]

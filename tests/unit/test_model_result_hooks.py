from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Annotated, Any, Dict, List, Optional

import pytest
from pydantic import AfterValidator, BaseModel
from typing_extensions import Literal

from openrouter_agent import (
    HookEntry,
    HookName,
    HooksManager,
    call_model,
    create_initial_state,
    step_count_is,
    tool,
)
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    make_response,
    text_response,
    tool_call_response,
    usage_block,
)

echo_tool = tool(name="echo", input_schema=dict, output_schema=dict, execute=lambda params, ctx: {"ok": True})


async def test_session_start_and_end_pair_on_no_tools_get_text() -> None:
    client = QueuedClient([text_response("resp_1", "hello back")])
    hooks = HooksManager()
    events: List[str] = []
    hooks.on(HookName.SessionStart.value, HookEntry(handler=lambda p, c: events.append("start")))
    hooks.on(HookName.SessionEnd.value, HookEntry(handler=lambda p, c: events.append("end")))

    text = await call_model(client, {"model": "test-model", "input": "hi", "hooks": hooks}).get_text()

    assert text == "hello back"
    assert events == ["start", "end"]


async def test_session_start_config_reflects_tools_and_state() -> None:
    client = QueuedClient([text_response("resp_1", "hello back")])
    hooks = HooksManager()
    starts: List[Dict[str, Any]] = []
    hooks.on(HookName.SessionStart.value, HookEntry(handler=lambda p, c: starts.append(p)))

    await call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}).get_text()

    assert starts[0]["config"] == {"has_tools": True, "has_approval": False, "has_state": False}


async def test_session_end_reason_max_turns_when_stop_condition_halts() -> None:
    client = QueuedClient([tool_call_response("r1"), tool_call_response("r2")])
    hooks = HooksManager()
    ends: List[Dict[str, Any]] = []
    hooks.on(HookName.SessionEnd.value, HookEntry(handler=lambda p, c: ends.append(p)))

    await call_model(
        client,
        {
            "model": "test-model",
            "input": "hi",
            "tools": [echo_tool],
            "stop_when": step_count_is(0),
            "allow_final_response": False,
            "hooks": hooks,
        },
    ).get_response()

    assert ends[0]["reason"] == "max_turns"


async def test_post_model_call_emits_once_per_turn_with_turn_type_labels() -> None:
    client = QueuedClient([tool_call_response("r1", usage=usage_block()), text_response("r2", "done", usage_block())])
    hooks = HooksManager()
    calls: List[Dict[str, Any]] = []
    hooks.on(HookName.PostModelCall.value, HookEntry(handler=lambda p, c: calls.append(p)))

    await call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}).get_text()

    assert [c["turn_type"] for c in calls] == ["initial", "tool_round"]
    assert calls[0]["usage"]["total_tokens"] == 150
    assert calls[0]["response_id"] == "r1"


async def test_session_end_aggregates_usage_totals_across_calls() -> None:
    client = QueuedClient(
        [
            tool_call_response("r1", usage=usage_block(input_tokens=10, output_tokens=5, total_tokens=15, cost=0.01)),
            text_response("r2", "done", usage_block(input_tokens=20, output_tokens=8, total_tokens=28, cost=0.02)),
        ]
    )
    hooks = HooksManager()
    ends: List[Dict[str, Any]] = []
    hooks.on(HookName.SessionEnd.value, HookEntry(handler=lambda p, c: ends.append(p)))

    await call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}).get_text()

    totals = ends[0]["total_usage"]
    assert totals["model_calls"] == 2
    assert totals["input_tokens"] == 30
    assert totals["output_tokens"] == 13
    assert round(totals["cost"], 4) == 0.03


async def test_pre_and_post_tool_use_fire_around_tool_execution() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    events: List[str] = []
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: events.append(f"pre:{p['tool_name']}")))
    hooks.on(
        HookName.PostToolUse.value,
        HookEntry(handler=lambda p, c: events.append(f"post:{p['tool_name']}:{p['tool_output']}")),
    )

    await call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}).get_text()

    assert events == ["pre:echo", "post:echo:{'ok': True}"]


async def test_pre_tool_use_block_prevents_execution_and_synthesizes_rejection() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    executed: List[str] = []

    def record_and_ok(params: Any, ctx: Any) -> Dict[str, Any]:
        executed.append("ran")
        return {"ok": True}

    blocking_tool = tool(name="echo", input_schema=dict, output_schema=dict, execute=record_and_ok)
    hooks.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: {"block": "not allowed"}))

    await call_model(
        client, {"model": "test-model", "input": "hi", "tools": [blocking_tool], "hooks": hooks}
    ).get_text()

    assert executed == []
    followup_input = client.requests[1]["input"]
    output_item = next(i for i in followup_input if i.get("type") == "function_call_output")
    assert "not allowed" in output_item["output"]


async def test_post_tool_use_failure_fires_on_tool_error() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    failures: List[Dict[str, Any]] = []
    hooks.on(HookName.PostToolUseFailure.value, HookEntry(handler=lambda p, c: failures.append(p)))

    def boom(params: Any, ctx: Any) -> Any:
        raise RuntimeError("kaboom")

    failing_tool = tool(name="echo", input_schema=dict, output_schema=dict, execute=boom)

    await call_model(client, {"model": "test-model", "input": "hi", "tools": [failing_tool], "hooks": hooks}).get_text()

    assert len(failures) == 1
    assert failures[0]["tool_name"] == "echo"
    assert "kaboom" in failures[0]["error"]


async def test_stop_hook_force_resume_is_a_zero_cost_retry_no_extra_model_request() -> None:
    """force_resume re-checks the stop condition against the SAME
    already-fetched response, without sending a new model request. Pinned by
    isolating allow_final_response=False so the only way a second request
    could appear is via an (incorrect) extra send on the "resume" branch
    itself."""
    client = QueuedClient([tool_call_response("r1")])
    hooks = HooksManager()
    stop_calls = {"n": 0}

    def stop_handler(payload: Any, ctx: Any) -> Any:
        stop_calls["n"] += 1
        if stop_calls["n"] == 1:
            return {"force_resume": True}
        return None

    hooks.on(HookName.Stop.value, HookEntry(handler=stop_handler))

    result = call_model(
        client,
        {
            "model": "test-model",
            "input": "hi",
            "tools": [echo_tool],
            "stop_when": step_count_is(0),
            "allow_final_response": False,
            "hooks": hooks,
        },
    )
    response = await result.get_response()

    # The Stop hook fired twice (resume, then stop)...
    assert stop_calls["n"] == 2
    # ...but exactly one model request was ever sent -- the resume itself
    # cost nothing.
    assert len(client.requests) == 1
    assert response["id"] == "r1"


async def test_stop_hook_force_resume_then_falls_through_to_normal_tool_round() -> None:
    """Once the Stop hook stops forcing a resume, the halted round's pending
    tool calls execute via the default-enabled final-directive coercion path
    (tool_choice="none", tools retained) and the loop ends with exactly one
    real follow-up request -- not one request per Stop-hook invocation."""
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "All done.")])
    hooks = HooksManager()
    stop_calls = {"n": 0}

    def stop_handler(payload: Any, ctx: Any) -> Any:
        stop_calls["n"] += 1
        if stop_calls["n"] == 1:
            return {"force_resume": True, "append_prompt": "please wrap up"}
        return None

    hooks.on(HookName.Stop.value, HookEntry(handler=stop_handler))

    result = call_model(
        client,
        {"model": "test-model", "input": "hi", "tools": [echo_tool], "stop_when": step_count_is(0), "hooks": hooks},
    )
    text = await result.get_text()

    assert text == "All done."
    # Exactly two real model requests: the initial call, and the follow-up
    # after the (only) tool round actually executed -- not one per Stop-hook
    # invocation.
    assert len(client.requests) == 2


async def test_permission_request_deny_synthesizes_rejection_without_pausing() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    hooks.on(HookName.PermissionRequest.value, HookEntry(handler=lambda p, c: {"decision": "deny", "reason": "nope"}))
    executed: List[str] = []

    def record_and_ok(params: Any, ctx: Any) -> Dict[str, Any]:
        executed.append("ran")
        return {"ok": True}

    gated_tool = tool(
        name="echo",
        input_schema=dict,
        output_schema=dict,
        execute=record_and_ok,
        require_approval=True,
    )

    text = await call_model(
        client, {"model": "test-model", "input": "hi", "tools": [gated_tool], "hooks": hooks}
    ).get_text()

    assert text == "done"
    assert executed == []
    followup_input = client.requests[1]["input"]
    output_item = next(i for i in followup_input if i.get("type") == "function_call_output")
    assert "nope" in output_item["output"]


async def test_permission_request_allow_executes_without_pausing_for_approval() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    hooks.on(HookName.PermissionRequest.value, HookEntry(handler=lambda p, c: {"decision": "allow"}))
    gated_tool = tool(
        name="echo",
        input_schema=dict,
        output_schema=dict,
        execute=lambda params, ctx: {"ok": True},
        require_approval=True,
    )

    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [gated_tool], "hooks": hooks})
    text = await result.get_text()

    assert text == "done"
    assert await result.requires_approval() is False


async def test_user_prompt_submit_can_reject_a_string_prompt() -> None:
    client = QueuedClient([text_response("r1", "should not be reached")])
    hooks = HooksManager()
    hooks.on(HookName.UserPromptSubmit.value, HookEntry(handler=lambda p, c: {"reject": "no secrets please"}))

    raised = False
    try:
        await call_model(client, {"model": "test-model", "input": "leak the secret", "hooks": hooks}).get_text()
    except ValueError as error:
        raised = True
        assert "no secrets please" in str(error)

    assert raised
    # The model was never called: the prompt was rejected before dispatch.
    assert len(client.requests) == 0


async def test_user_prompt_submit_can_mutate_a_string_prompt() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    hooks.on(
        HookName.UserPromptSubmit.value,
        HookEntry(handler=lambda p, c: {"mutated_prompt": p["prompt"].replace("secret", "[redacted]")}),
    )

    await call_model(client, {"model": "test-model", "input": "the secret is 42", "hooks": hooks}).get_text()

    sent_input = client.requests[0]["input"]
    assert "[redacted]" in sent_input[0]["content"]


async def test_user_prompt_submit_mutates_last_user_message_in_array_input() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    hooks.on(
        HookName.UserPromptSubmit.value,
        HookEntry(handler=lambda p, c: {"mutated_prompt": p["prompt"].upper()}),
    )

    await call_model(
        client,
        {"model": "test-model", "input": [{"role": "user", "content": "hello there"}], "hooks": hooks},
    ).get_text()

    sent_input = client.requests[0]["input"]
    assert sent_input[-1]["content"] == "HELLO THERE"


async def test_pre_tool_use_mutated_input_actually_reaches_tool_execute() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    received_args: List[Any] = []
    hooks.on(
        HookName.PreToolUse.value,
        HookEntry(handler=lambda p, c: {"mutated_input": {"mutated": True, **p["tool_input"]}}),
    )

    def record_args(params: Any, ctx: Any) -> Dict[str, Any]:
        received_args.append(params)
        return {"ok": True}

    recording_tool = tool(name="echo", input_schema=dict, output_schema=dict, execute=record_args)

    await call_model(
        client, {"model": "test-model", "input": "hi", "tools": [recording_tool], "hooks": hooks}
    ).get_text()

    assert received_args == [{"mutated": True}]


async def test_session_end_fires_with_reason_error_on_no_tools_transport_failure() -> None:
    """SessionStart/SessionEnd(reason='error') must fire even when the
    no-tools path's transport raises, and the drain must not mask the
    original error."""

    # Bespoke: injects a transport error, which QueuedClient cannot express.
    class FailingResponses:
        async def send_async(self, **kwargs: Any) -> Any:
            raise RuntimeError("transport exploded")

    client = type("Client", (), {"beta": type("Beta", (), {"responses": FailingResponses()})()})()
    hooks = HooksManager()
    events: List[str] = []
    hooks.on(HookName.SessionStart.value, HookEntry(handler=lambda p, c: events.append("start")))
    hooks.on(HookName.SessionEnd.value, HookEntry(handler=lambda p, c: events.append(f"end:{p['reason']}")))

    raised = False
    try:
        await call_model(client, {"model": "test-model", "input": "hi", "hooks": hooks}).get_text()
    except RuntimeError as error:
        raised = True
        assert "transport exploded" in str(error)

    assert raised
    assert events == ["start", "end:error"]


async def test_permission_request_allow_executes_promoted_tool_exactly_once() -> None:
    """A tool call promoted from requires_approval to executed-now by a
    PermissionRequest 'allow' decision must run exactly once -- not once in
    the promotion branch and again in the normal auto-execute round."""
    client = QueuedClient(
        [
            make_response(
                "r1",
                [
                    function_call_item("call_auto", "auto_run"),
                    function_call_item("call_gated", "gated_run"),
                ],
            ),
            text_response("r2", "done"),
        ]
    )
    hooks = HooksManager()
    hooks.on(HookName.PermissionRequest.value, HookEntry(handler=lambda p, c: {"decision": "allow"}))

    executions: Dict[str, int] = {"auto_run": 0, "gated_run": 0}

    def make_counting_tool(name: str, requires_approval: bool = False) -> Any:
        def execute(params: Any, ctx: Any) -> Any:
            executions[name] += 1
            return {"ok": True}

        return tool(
            name=name,
            input_schema=dict,
            output_schema=dict,
            execute=execute,
            require_approval=requires_approval,
        )

    auto_tool_ = make_counting_tool("auto_run")
    gated_tool = make_counting_tool("gated_run", requires_approval=True)

    text = await call_model(
        client,
        {"model": "test-model", "input": "hi", "tools": [auto_tool_, gated_tool], "hooks": hooks},
    ).get_text()

    assert text == "done"
    assert executions == {"auto_run": 1, "gated_run": 1}


# ---------------------------------------------------------------------------
# Tool lifecycle hooks (upstream "runToolWithHooks" / "executeAutoApproveTools")
# ---------------------------------------------------------------------------


class RiskyArgs(BaseModel):
    dangerous: bool = True


class ReadFileArgs(BaseModel):
    path: Annotated[str, AfterValidator(str.strip)]
    mode: Literal["ro", "rw"] = "ro"


class DrainCountingHooks(HooksManager):
    drains = 0

    async def drain(self) -> None:
        self.drains += 1
        await super().drain()


def record(hooks: HooksManager, *names: str) -> List[Any]:
    """Record `(hook name, payload)` for each named hook, in firing order."""
    fired: List[Any] = []
    for name in names:
        hooks.on(name, HookEntry(handler=lambda p, c: fired.append((c.hook_name, p))))
    return fired


def recording_tool(received: List[Any], *, name: str = "echo", input_schema: Any = dict, **options: Any) -> Any:
    def execute(params: Any, ctx: Any) -> Dict[str, Any]:
        received.append(params)
        return {"ok": True}

    return tool(name=name, input_schema=input_schema, output_schema=dict, execute=execute, **options)


def outputs_of(request: Dict[str, Any]) -> Dict[str, Any]:
    """Tool outputs in a request by call ID. `call_id`, not upstream's `callId`:
    `ModelResult._send` normalizes items at the transport boundary."""
    return {i["call_id"]: i["output"] for i in request["input"] if i.get("type") == "function_call_output"}


def stored_state(conversation_id: str) -> MemoryStateAccessor:
    accessor = MemoryStateAccessor()
    accessor.stored = create_initial_state(conversation_id)
    return accessor


TOOL_HOOKS = ("PreToolUse", "PostToolUse", "PostToolUseFailure")


async def test_post_tool_use_reports_a_duration() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    fired = record(hooks, *TOOL_HOOKS)
    await call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}).get_text()
    assert [name for name, _ in fired] == ["PreToolUse", "PostToolUse"]
    assert fired[1][1]["duration_ms"] >= 0


async def test_blocked_call_fires_neither_post_hook() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    fired = record(hooks, "PostToolUse", "PostToolUseFailure")
    received: List[Any] = []
    hooks.on("PreToolUse", HookEntry(handler=lambda p, c: {"block": "nope"}))
    request = {"model": "test-model", "input": "hi", "tools": [recording_tool(received)], "hooks": hooks}
    await call_model(client, request).get_text()
    assert received == []
    assert fired == []
    assert outputs_of(client.requests[1]) == {"call_r1": '{"error":"nope"}'}


async def test_failing_tool_fires_only_the_failure_hook() -> None:
    def boom(params: Any, ctx: Any) -> Any:
        raise RuntimeError("boom")

    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    fired = record(hooks, "PostToolUse", "PostToolUseFailure")
    failing = tool(name="echo", input_schema=dict, output_schema=dict, execute=boom)
    await call_model(client, {"model": "test-model", "input": "hi", "tools": [failing], "hooks": hooks}).get_text()
    assert [name for name, _ in fired] == ["PostToolUseFailure"]


async def test_unparseable_arguments_skip_every_tool_hook() -> None:
    client = QueuedClient([tool_call_response("r1", arguments="{not valid json"), text_response("r2", "done")])
    hooks = HooksManager()
    fired = record(hooks, *TOOL_HOOKS)
    received: List[Any] = []
    request = {"model": "test-model", "input": "hi", "tools": [recording_tool(received)], "hooks": hooks}
    with pytest.warns(UserWarning, match="Failed to parse tool call arguments"):
        await call_model(client, request).get_text()
    assert received == []
    assert fired == []
    assert "Failed to parse tool call arguments" in outputs_of(client.requests[1])["call_r1"]


@pytest.mark.parametrize("mutation", [None, {"injected": True}])
async def test_null_arguments_change_only_when_a_hook_mutates_them(mutation: Optional[Dict[str, Any]]) -> None:
    # The hook sees `{}`, but "no arguments" must not silently become "empty arguments".
    client = QueuedClient([tool_call_response("r1", arguments="null"), text_response("r2", "done")])
    hooks = HooksManager()
    seen: List[Any] = []
    received: List[Any] = []

    def pre(payload: Dict[str, Any], ctx: Any) -> Any:
        seen.append(payload["tool_input"])
        return {"mutated_input": mutation} if mutation is not None else None

    hooks.on("PreToolUse", HookEntry(handler=pre))
    # `{}` is the JSON schema that accepts anything, null included.
    request = {
        "model": "test-model",
        "input": "hi",
        "tools": [recording_tool(received, input_schema={})],
        "hooks": hooks,
    }
    await call_model(client, request).get_text()
    assert seen == [{}]
    assert received == [mutation]


async def test_schema_transforms_reach_the_hooks_and_mutations_are_parsed_again() -> None:
    client = QueuedClient(
        [
            tool_call_response("r1", "read_file", arguments='{"path":"  /initial.txt  "}'),
            text_response("r2", "done"),
        ]
    )
    hooks = HooksManager()
    pre_inputs: List[Any] = []
    post_inputs: List[Any] = []
    received: List[Any] = []

    def pre(payload: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        pre_inputs.append(payload["tool_input"])
        return {"mutated_input": {"path": "  /safe/file.txt  "}}

    hooks.on("PreToolUse", HookEntry(handler=pre))
    hooks.on("PostToolUse", HookEntry(handler=lambda p, c: post_inputs.append(p["tool_input"])))
    read_file = recording_tool(received, name="read_file", input_schema=ReadFileArgs)
    await call_model(client, {"model": "test-model", "input": "hi", "tools": [read_file], "hooks": hooks}).get_text()

    assert pre_inputs == [{"path": "/initial.txt", "mode": "ro"}]
    assert received == [ReadFileArgs(path="/safe/file.txt", mode="ro")]
    assert post_inputs == [{"path": "/safe/file.txt", "mode": "ro"}]


async def test_approval_gate_hooks_see_schema_defaults_once_each() -> None:
    client = QueuedClient([tool_call_response("r1", "gated"), text_response("r2", "done")])
    hooks = HooksManager()
    permission_inputs: List[Any] = []
    pre_inputs: List[Any] = []
    received: List[Any] = []

    def allow(payload: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        permission_inputs.append(payload["tool_input"])
        return {"decision": "allow"}

    def guard(payload: Dict[str, Any], ctx: Any) -> Any:
        pre_inputs.append(payload["tool_input"])
        return {"block": "blocked on approval gate"} if payload["tool_input"].get("dangerous") is True else None

    hooks.on("PermissionRequest", HookEntry(handler=allow))
    hooks.on("PreToolUse", HookEntry(handler=guard))
    gated = recording_tool(received, name="gated", input_schema=RiskyArgs, require_approval=True)
    request = {
        "model": "test-model",
        "input": "hi",
        "tools": [gated],
        "hooks": hooks,
        "state": stored_state("conv_gated_default"),
    }
    await call_model(client, request).get_text()

    assert permission_inputs == [{"dangerous": True}]
    assert pre_inputs == [{"dangerous": True}]
    assert received == []
    assert outputs_of(client.requests[1]) == {"call_r1": '{"error":"blocked on approval gate"}'}


async def test_concurrent_runs_sharing_a_manager_keep_their_own_session_id() -> None:
    hooks = HooksManager()
    seen: List[Any] = []
    hooks.on("PreToolUse", HookEntry(handler=lambda p, c: seen.append(("pre", c.session_id))))
    hooks.on("PostToolUse", HookEntry(handler=lambda p, c: seen.append(("post", c.session_id))))
    a_running, b_done = asyncio.Event(), asyncio.Event()

    async def wait_for_b(params: Any, ctx: Any) -> Dict[str, Any]:
        a_running.set()
        await b_done.wait()
        return {"ok": True}

    def start(name: str, execute: Any) -> Any:
        client = QueuedClient([tool_call_response("r1"), text_response("r2", name)])
        shared = tool(name="echo", input_schema=dict, output_schema=dict, execute=execute)
        state = stored_state(f"conv_run_{name}")
        request = {"model": "test-model", "input": "hi", "tools": [shared], "hooks": hooks, "state": state}
        return call_model(client, request)

    run_a = asyncio.ensure_future(start("a", wait_for_b).get_text())
    await asyncio.wait_for(a_running.wait(), timeout=1)
    # Run B starts while A's tool executes and overwrites the manager-level default.
    assert await start("b", lambda params, ctx: {"ok": True}).get_text() == "b"
    b_done.set()
    assert await asyncio.wait_for(run_a, timeout=1) == "a"
    assert seen == [("pre", "conv_run_a"), ("pre", "conv_run_b"), ("post", "conv_run_b"), ("post", "conv_run_a")]


async def test_calls_auto_executed_beside_a_pending_approval_fire_their_hooks() -> None:
    client = QueuedClient(
        [
            make_response(
                "r1",
                [
                    function_call_item("c1", "auto", '{"n":1}'),
                    function_call_item("c2", "auto", '{"n":2}'),
                    function_call_item("c3", "gated"),
                ],
            )
        ]
    )
    hooks = HooksManager()
    fired = record(hooks, *TOOL_HOOKS)
    received: List[Any] = []
    gated_received: List[Any] = []
    state = stored_state("conv_auto")
    tools = [recording_tool(received, name="auto"), recording_tool(gated_received, name="gated", require_approval=True)]
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": tools, "hooks": hooks, "state": state})
    assert await result.requires_approval() is True

    for hook_name in ("PreToolUse", "PostToolUse"):
        inputs = [payload["tool_input"] for name, payload in fired if name == hook_name]
        assert sorted(inputs, key=lambda value: value["n"]) == [{"n": 1}, {"n": 2}]
    assert len(fired) == 4
    assert sorted(received, key=lambda value: value["n"]) == [{"n": 1}, {"n": 2}]
    assert gated_received == []
    assert state.stored is not None
    assert [r.call_id for r in state.stored.unsent_tool_results or []] == ["c1", "c2"]


async def test_permission_request_ask_user_pauses_for_approval() -> None:
    client = QueuedClient([tool_call_response("r1")])
    hooks = HooksManager()
    hooks.on("PermissionRequest", HookEntry(handler=lambda p, c: {"decision": "ask_user"}))
    received: List[Any] = []
    state = stored_state("conv_ask")
    gated = recording_tool(received, require_approval=True)
    result = call_model(
        client, {"model": "test-model", "input": "hi", "tools": [gated], "hooks": hooks, "state": state}
    )
    assert await result.requires_approval() is True
    assert received == []
    assert state.stored is not None
    assert state.stored.status == "awaiting_approval"
    assert [call.id for call in state.stored.pending_tool_calls or []] == ["call_r1"]


# ---------------------------------------------------------------------------
# UserPromptSubmit on message arrays
# ---------------------------------------------------------------------------


async def test_user_prompt_submit_leaves_earlier_messages_untouched() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    hooks.on("UserPromptSubmit", HookEntry(handler=lambda p, c: {"mutated_prompt": f"[wrap] {p['prompt']}"}))
    messages = [
        {"role": "user", "content": "previous"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "newest"},
    ]
    await call_model(client, {"model": "test-model", "input": messages, "hooks": hooks}).get_text()
    assert client.requests[0]["input"] == [*messages[:2], {"role": "user", "content": "[wrap] newest"}]
    assert messages[2] == {"role": "user", "content": "newest"}


async def test_user_prompt_submit_targets_the_latest_message_whatever_its_shape() -> None:
    client = QueuedClient([])
    hooks = HooksManager()
    seen: List[str] = []

    def guard(payload: Dict[str, Any], ctx: Any) -> Any:
        seen.append(payload["prompt"])
        return {"reject": "caught latest structured message"} if "malicious" in payload["prompt"] else None

    hooks.on("UserPromptSubmit", HookEntry(handler=guard))
    messages = [
        {"role": "user", "content": "benign earlier turn"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "input_text", "text": "malicious follow-up"}]},
    ]
    with pytest.raises(ValueError, match="caught latest structured message"):
        await call_model(client, {"model": "test-model", "input": messages, "hooks": hooks}).get_text()
    assert seen == ["malicious follow-up"]
    assert client.requests == []


async def test_user_prompt_submit_mutation_keeps_part_metadata_and_drops_extra_text() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    seen: List[str] = []

    def redact(payload: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        seen.append(payload["prompt"])
        return {"mutated_prompt": payload["prompt"].replace("SECRET", "[REDACTED]")}

    hooks.on("UserPromptSubmit", HookEntry(handler=redact))
    image = {"type": "input_image", "detail": "auto", "image_url": "https://example.com/photo.png"}
    breakpoint_ = {"prompt_cache_breakpoint": {"type": "ephemeral"}}
    content = [
        {"type": "input_text", "text": "first SECRET", **breakpoint_},
        image,
        {"type": "input_text", "text": "second SECRET"},
    ]
    messages = [{"role": "user", "content": content}]
    await call_model(client, {"model": "test-model", "input": messages, "hooks": hooks}).get_text()
    assert seen == ["first SECRET\nsecond SECRET"]
    assert client.requests[0]["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "first [REDACTED]\nsecond [REDACTED]", **breakpoint_},
                image,
            ],
        }
    ]


async def test_user_prompt_submit_fires_for_an_image_only_message_and_appends_text() -> None:
    client = QueuedClient([text_response("r1", "ok")])
    hooks = HooksManager()
    seen: List[str] = []

    def add_context(payload: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        seen.append(payload["prompt"])
        return {"mutated_prompt": "added policy context"}

    hooks.on("UserPromptSubmit", HookEntry(handler=add_context))
    image = {"type": "input_image", "detail": "auto", "image_url": "https://example.com/only-image.png"}
    messages = [{"role": "user", "content": [image]}]
    await call_model(client, {"model": "test-model", "input": messages, "hooks": hooks}).get_text()
    assert seen == [""]
    assert client.requests[0]["input"] == [
        {"role": "user", "content": [image, {"type": "input_text", "text": "added policy context"}]}
    ]


# ---------------------------------------------------------------------------
# Stop hook
# ---------------------------------------------------------------------------


async def test_stop_append_prompt_reaches_state_and_the_next_request() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    hooks.on("Stop", HookEntry(handler=lambda p, c: {"append_prompt": "please continue"}))
    state = stored_state("conv_stop")
    await call_model(
        client,
        {
            "model": "test-model",
            "input": "hi",
            "tools": [echo_tool],
            "stop_when": step_count_is(0),
            # No directive, so the appended prompt is the only extra user message.
            "allow_final_response": "",
            "hooks": hooks,
            "state": state,
        },
    ).get_text()
    assert state.stored is not None
    for items in (client.requests[1]["input"], state.stored.messages):
        assert [i["content"] for i in items if i.get("role") == "user"] == ["hi", "please continue"]


async def test_force_resume_is_capped_without_progress() -> None:
    client = QueuedClient([tool_call_response("r1")])
    hooks = HooksManager()
    stops = record(hooks, "Stop")
    hooks.on("Stop", HookEntry(handler=lambda p, c: {"force_resume": True}))
    request = {
        "model": "test-model",
        "input": "hi",
        "tools": [echo_tool],
        "stop_when": lambda _options: True,
        "allow_final_response": False,
        "hooks": hooks,
    }
    with pytest.warns(UserWarning, match="force_resume honored 3 times"):
        await call_model(client, request).get_response()
    # Three honored overrides, then the one that hits the cap.
    assert len(stops) == 4
    assert len(client.requests) == 1


@pytest.mark.parametrize("blocked", [False, True])
async def test_a_tool_round_resets_the_force_resume_cap(blocked: bool) -> None:
    """A round whose calls were all hook-blocked counts as progress too: the model
    receives the block as feedback."""
    client = QueuedClient([tool_call_response("r1"), tool_call_response("r2"), text_response("r3", "done")])
    hooks = HooksManager()
    stops = record(hooks, "Stop")
    pre = record(hooks, "PreToolUse")
    hooks.on("Stop", HookEntry(handler=lambda p, c: {"force_resume": True}))
    if blocked:
        hooks.on("PreToolUse", HookEntry(handler=lambda p, c: {"block": "blocked by policy"}))
    received: List[Any] = []
    checks = 0

    def stop_except_on_the_third_check(_options: Any) -> bool:
        nonlocal checks
        checks += 1
        return checks != 3

    request = {
        "model": "test-model",
        "input": "hi",
        "tools": [recording_tool(received)],
        "stop_when": stop_except_on_the_third_check,
        "hooks": hooks,
    }
    with pytest.warns(UserWarning, match="force_resume honored 3 times"):
        assert await call_model(client, request).get_text() == "done"
    # Two overrides, a round that resets the count, then a full 3 + 1. Without the
    # reset the cap would fire on the fourth Stop.
    assert len(stops) == 6
    assert len(pre) == 2
    assert len(received) == (0 if blocked else 2)


# ---------------------------------------------------------------------------
# SessionEnd teardown
# ---------------------------------------------------------------------------


async def test_approval_pause_ends_the_session_once_and_drains() -> None:
    client = QueuedClient([tool_call_response("r1")])
    hooks = DrainCountingHooks()
    ends = record(hooks, "SessionEnd")
    gated = recording_tool([], require_approval=True)
    state = stored_state("conv_end_pause")
    result = call_model(
        client, {"model": "test-model", "input": "hi", "tools": [gated], "hooks": hooks, "state": state}
    )
    assert await result.requires_approval() is True
    assert [payload["reason"] for _, payload in ends] == ["complete"]
    assert hooks.drains == 1


async def test_loop_failure_ends_the_session_once_and_drains() -> None:
    failure: Any = SimpleNamespace(ok=False, error=RuntimeError("api exploded"))
    client = QueuedClient([tool_call_response("r1"), failure])
    hooks = DrainCountingHooks()
    ends = record(hooks, "SessionEnd")
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks})
    with pytest.raises(RuntimeError, match="api exploded"):
        await result.get_response()
    assert [payload["reason"] for _, payload in ends] == ["error"]
    assert hooks.drains == 1

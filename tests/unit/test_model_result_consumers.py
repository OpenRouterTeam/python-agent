"""How getters share one run: what they execute, how they fail, and what cancelling one does."""

from __future__ import annotations

import asyncio
import gc
import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from openrouter_agent import (
    CancelSignal,
    HookEntry,
    HooksManager,
    InvalidStateError,
    call_model,
    create_initial_state,
    deserialize_conversation_state,
    extract_unsupported_content,
    serialize_conversation_state,
    step_count_is,
    to_claude_message,
    tool,
)
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    make_response,
    message_item,
    text_response,
    tool_call_response,
)


class Out(BaseModel):
    value: int


def _failure() -> Any:
    return SimpleNamespace(ok=False, error=RuntimeError("api down"))


GETTERS = [
    "get_text_stream",
    "get_reasoning_stream",
    "get_tool_stream",
    "get_tool_calls_stream",
    "get_full_responses_stream",
    "get_new_messages_stream",
    "get_items_stream",
    "get_context_updates",
]


@pytest.mark.parametrize("getter", GETTERS)
async def test_every_stream_raises_when_the_first_request_fails(getter: str) -> None:
    result = call_model(QueuedClient([_failure()]), {"model": "m", "input": "hi", "context": {"echo": {"n": 1}}})

    async def consume() -> List[Any]:
        return [item async for item in getattr(result, getter)()]

    with pytest.raises(RuntimeError, match="api down"):
        await asyncio.wait_for(consume(), timeout=1)


@pytest.mark.parametrize("getter", ["get_tool_calls", "get_tool_calls_stream"])
async def test_reading_tool_calls_does_not_execute_them(getter: str) -> None:
    executed: List[Any] = []
    echo = tool(name="echo", input_schema=dict, execute=lambda params, ctx: executed.append(params))
    client = QueuedClient([tool_call_response("r1", call_id="c1"), text_response("r2", "done")])
    result = call_model(client, {"model": "m", "input": "hi", "tools": [echo]})

    if getter == "get_tool_calls":
        calls = await result.get_tool_calls()
    else:
        calls = [call async for call in result.get_tool_calls_stream()]
    assert [call.id for call in calls] == ["c1"]
    assert executed == []
    assert len(client.requests) == 1

    assert await result.get_text() == "done"
    assert executed == [{}]
    assert [call.id for call in await result.get_tool_calls()] == ["c1"]


async def test_a_timeout_on_one_consumer_leaves_the_run_to_the_others() -> None:
    release = asyncio.Event()

    async def wait(params: Any, ctx: Any) -> Dict[str, bool]:
        await release.wait()
        return {"ok": True}

    waiting = tool(name="echo", input_schema=dict, execute=wait)
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    result = call_model(client, {"model": "m", "input": "hi", "tools": [waiting]})
    other = asyncio.ensure_future(result.get_response())

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(result.get_text(), timeout=0.01)
    release.set()
    assert (await other)["id"] == "r2"
    assert await result.get_text() == "done"


async def test_an_empty_advisor_config_still_adds_the_advisor() -> None:
    echo = tool(name="echo", input_schema=dict, execute=lambda params, ctx: {})
    client = QueuedClient([*(tool_call_response(f"r{n}") for n in (1, 2)), text_response("r3", "done")])
    doom_loop = {"ladder": {"observe": False, "escalate": 2, "block": False}, "escalation": {"advisor": {}}}
    await call_model(client, {"model": "m", "input": "hi", "tools": [echo], "doom_loop": doom_loop}).get_text()

    assert client.requests[2]["tools"][-1]["type"] == "openrouter:advisor"
    assert client.requests[2]["tools"][-1]["parameters"]["forward_transcript"] is True


async def test_an_approval_resume_resolves_request_functions_once() -> None:
    turns: List[int] = []

    def temperature(context: Dict[str, Any]) -> float:
        turns.append(context["number_of_turns"])
        return 0.5

    gated = tool(name="echo", input_schema=dict, require_approval=True, execute=lambda params, ctx: {})
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", call_id="c1"), text_response("r2", "done")])
    request = {"model": "m", "tools": [gated], "state": state, "temperature": temperature}
    await call_model(client, {**request, "input": "go"}).requires_approval()
    turns.clear()

    await call_model(client, {**request, "input": [], "approve_tool_calls": ["c1"]}).get_text()
    assert turns == [1]
    assert client.requests[1]["temperature"] == 0.5


async def test_http_headers_keep_the_call_model_marker() -> None:
    client = QueuedClient([text_response("r1", "hi")])
    await call_model(client, {"model": "m", "input": "hi"}, {"http_headers": {"x-mine": "1"}}).get_text()
    assert client.requests[0]["http_headers"] == {"x-mine": "1", "x-openrouter-callmodel": "true"}


@pytest.mark.parametrize("lifecycle", ["background", "deferred"])
async def test_an_async_call_on_the_halted_turn_gets_a_placeholder(lifecycle: str) -> None:
    """`stop_when` fires while the model starts a long-running tool."""

    async def run(params: Any, ctx: Any) -> Any:
        return ctx["defer"]("t1") if lifecycle == "deferred" else {"value": 1}

    job = tool(name="job", input_schema=dict, output_schema=Out, lifecycle=lifecycle, grace_ms=0, run=run)
    state = MemoryStateAccessor()
    client = QueuedClient(
        [tool_call_response("r1", "job"), text_response("r2", "final"), text_response("r3", "folded")]
    )
    request = {"model": "m", "input": "hi", "tools": [job], "state": state, "stop_when": step_count_is(0)}
    result = call_model(client, request)
    text = await result.get_text()

    assert state.stored is not None
    placeholder = next(i for i in state.stored.messages if i.get("type") == "function_call_output")
    assert json.loads(placeholder["output"])["status"] == "pending"
    if lifecycle == "deferred":
        # Paused for the real result: no final turn is spent.
        assert (text, len(client.requests), state.stored.status) == ("", 1, "awaiting_async_tools")
        return
    assert (text, state.stored.status) == ("folded", "complete")
    assert [r.get("tool_choice") for r in client.requests] == [None, "none", "none"]
    assert '"result":{"value":1}' in client.requests[2]["input"][-1]["content"]


def test_saved_state_tolerates_new_nested_keys_and_rejects_malformed_records() -> None:
    blob = json.loads(serialize_conversation_state(create_initial_state("conv")))
    blob["pending_tool_calls"] = [{"id": "c1", "name": "echo", "arguments": {}, "added_later": True}]
    restored = deserialize_conversation_state(json.dumps(blob))
    assert [(c.id, c.name) for c in restored.pending_tool_calls or []] == [("c1", "echo")]

    for bad in ("nope", ["nope"], [{"id": "c1"}]):
        with pytest.raises(InvalidStateError, match="pending_tool_calls"):
            deserialize_conversation_state(json.dumps({**blob, "pending_tool_calls": bad}))


def test_claude_messages_keep_citations_and_search_calls() -> None:
    annotations = [
        {"type": "url_citation", "title": "Docs", "url": "https://example.com"},
        {"type": "file_citation", "index": 2, "filename": "a.txt", "fileId": "f1"},
        {"type": "file_path", "index": 3, "file_id": "f2"},
        {"type": "brand_new"},
    ]
    content = [{"type": "output_text", "text": "See docs", "annotations": annotations}]
    response = make_response(
        "r1",
        [
            {"type": "web_search_call", "id": "ws1", "status": "completed"},
            {"type": "file_search_call", "id": "fs1", "status": "completed", "queries": ["q"]},
            {"type": "message", "id": "m1", "role": "assistant", "status": "completed", "content": content},
            {"type": "image_generation_call", "id": "ig1", "status": "completed", "result": "..."},
        ],
    )
    message = to_claude_message(response)
    span = {"start_char_index": 0, "end_char_index": 0}

    assert message["content"] == [
        {"type": "server_tool_use", "id": "ws1", "name": "web_search", "input": {"status": "completed"}},
        {
            "type": "tool_use",
            "id": "fs1",
            "name": "file_search",
            "input": {"queries": ["q"], "status": "completed"},
        },
        {
            "type": "text",
            "text": "See docs",
            "citations": [
                {
                    "type": "web_search_result_location",
                    "cited_text": "",
                    "title": "Docs",
                    "url": "https://example.com",
                    "encrypted_index": "",
                },
                {
                    "type": "char_location",
                    "cited_text": "",
                    "document_index": 2,
                    "document_title": "a.txt",
                    "file_id": "f1",
                    **span,
                },
                {
                    "type": "char_location",
                    "cited_text": "",
                    "document_index": 3,
                    "document_title": "",
                    "file_id": "f2",
                    **span,
                },
            ],
        },
    ]
    assert [e["data"]["id"] for e in extract_unsupported_content(message, "image_generation_call")] == ["ig1"]
    assert extract_unsupported_content(message, "refusal") == []


@pytest.mark.parametrize("kind", ["execute", "on_tool_called", "run"])
async def test_an_invalid_tool_context_is_a_failure_that_hooks_see(kind: str) -> None:
    class Context(BaseModel):
        key: int

    failures: List[Any] = []
    hooks = HooksManager()
    hooks.on("PostToolUseFailure", HookEntry(handler=lambda payload, ctx: failures.append(payload["tool_name"])))
    behavior: Dict[str, Any] = {kind: lambda params, ctx: {}}
    echo = tool(name="echo", input_schema=dict, output_schema=dict, context_schema=Context, **behavior)
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    request = {"model": "m", "input": "hi", "tools": [echo], "hooks": hooks, "context": {"echo": {"key": "x"}}}

    assert await call_model(client, request).get_text() == "done"
    assert failures == ["echo"]
    assert "error" in json.loads(client.requests[1]["input"][-1]["output"])


async def test_new_messages_include_the_call_of_a_paused_hitl_tool() -> None:
    ask = tool(name="ask", input_schema=dict, output_schema=dict, on_tool_called=lambda params, ctx: None)
    client = QueuedClient([tool_call_response("r1", "ask", call_id="c1")])
    result = call_model(client, {"model": "m", "input": "hi", "tools": [ask], "state": MemoryStateAccessor()})
    items = [item async for item in result.get_new_messages_stream()]
    assert [(item["type"], item["callId"]) for item in items] == [("function_call", "c1")]


@pytest.mark.parametrize("make_signal", [CancelSignal, asyncio.Event])
async def test_the_callers_signal_reaches_a_task_detached_from_the_run(make_signal: Any) -> None:
    aborted = asyncio.Event()

    async def run(params: Any, ctx: Any) -> Dict[str, int]:
        await ctx["signal"].wait()
        aborted.set()
        return {"value": 1}

    job = tool(name="job", input_schema=dict, output_schema=Out, lifecycle="background", grace_ms=0, run=run)
    signal = make_signal()
    client = QueuedClient([tool_call_response("r1", "job"), text_response("r2", "done")])
    request = {"model": "m", "input": "hi", "tools": [job], "signal": signal, "async_tools": {"on_run_end": "detach"}}
    assert await call_model(client, request).get_text() == "done"

    signal.set()
    await asyncio.wait_for(aborted.wait(), timeout=1)


async def test_a_finished_run_stops_listening_to_the_callers_signal() -> None:
    signal = CancelSignal()
    client = QueuedClient([text_response("r1", "done")])
    await call_model(client, {"model": "m", "input": "hi", "signal": signal}).get_text()
    await asyncio.sleep(0)  # the run task's done callbacks run on the next loop pass
    assert signal._listeners == []


async def test_a_forced_choice_is_not_spent_by_a_response_without_a_call() -> None:
    """The choice is spent by a tool call, not by being sent."""
    echo = tool(name="echo", input_schema=dict, execute=lambda params, ctx: {})
    forced = {"type": "function", "name": "echo"}
    choices = {0: "auto", 1: forced, 2: forced, 3: forced}
    client = QueuedClient(
        [
            tool_call_response("r1", call_id="c1"),
            tool_call_response("r2", call_id="c2"),
            tool_call_response("r3", call_id="c3"),
            text_response("r4", "done"),
        ]
    )
    request: Dict[str, Any] = {"model": "m", "input": "hi", "tools": [echo]}
    request["tool_choice"] = lambda context: choices[context["number_of_turns"]]
    await call_model(client, request).get_text()
    assert [r["tool_choice"] for r in client.requests] == ["auto", forced, "auto", "auto"]

    state = MemoryStateAccessor()
    truncated = make_response("r1", [message_item("partial")], status="incomplete")
    client = QueuedClient([truncated])
    await call_model(client, {**request, "tool_choice": forced, "state": state}).get_text()
    assert state.stored is not None
    assert all(saved.consumed_forced_tool_choice_key is None for saved in state.saved)


@pytest.mark.parametrize("version", [None, True, "1"])
def test_a_non_numeric_state_version_is_invalid(version: Any) -> None:
    blob = json.loads(serialize_conversation_state(create_initial_state("conv")))
    with pytest.raises(InvalidStateError, match="version"):
        deserialize_conversation_state(json.dumps({**blob, "version": version}))


async def test_text_comes_from_output_text_or_the_first_message() -> None:
    output = [message_item("first", item_id="m1"), message_item("second", item_id="m2")]
    result = call_model(QueuedClient([make_response("r1", output)]), {"model": "m", "input": "hi"})
    assert await result.get_text() == "first"
    combined = make_response("r1", output, outputText="combined")
    assert await call_model(QueuedClient([combined]), {"model": "m", "input": "hi"}).get_text() == "combined"


class RequiredContext(BaseModel):
    key: str


@pytest.mark.parametrize("kind", ["execute", "on_tool_called", "run"])
@pytest.mark.parametrize("shared", [True, False])
async def test_a_tool_with_a_required_context_runs_without_a_context_option(kind: str, shared: bool) -> None:
    """No `context` option means nothing to validate (upstream has no store then)."""
    seen: List[Any] = []

    def body(params: Any, ctx: Any) -> Dict[str, bool]:
        ctx["set_context"]({"key": "x"})
        ctx["set_shared_context"]({"key": "x"})
        seen.append((dict(ctx["local"]), dict(ctx["shared"])))
        return {"ok": True}

    behavior: Dict[str, Any] = {kind: body}
    if not shared:
        behavior["context_schema"] = RequiredContext
    echo = tool(name="echo", input_schema=dict, output_schema=dict, **behavior)
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    request: Dict[str, Any] = {"model": "m", "input": "hi", "tools": [echo]}
    if shared:
        request["shared_context_schema"] = RequiredContext

    assert await call_model(client, request).get_text() == "done"
    assert seen == [({}, {})]
    assert client.requests[1]["input"][-1]["output"] == '{"ok":true}'


@pytest.mark.parametrize("with_hook", [True, False])
async def test_a_hitl_tool_with_a_required_context_resumes_without_a_context_option(with_hook: bool) -> None:
    extra: Dict[str, Any] = {"on_response_received": lambda raw, ctx: {**raw, "hooked": True}} if with_hook else {}
    ask = tool(
        name="ask",
        input_schema=dict,
        output_schema=dict,
        context_schema=RequiredContext,
        on_tool_called=lambda params, ctx: None,
        **extra,
    )
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", "ask", call_id="c1"), text_response("r2", "done")])
    request: Dict[str, Any] = {"model": "m", "tools": [ask], "state": state}
    assert await call_model(client, {**request, "input": "hi"}).requires_approval() is True

    answer = {"type": "function_call_output", "callId": "c1", "output": '{"answer":1}'}
    assert await call_model(client, {**request, "input": [answer]}).get_text() == "done"
    sent = json.loads(client.requests[1]["input"][-1]["output"])
    assert sent == ({"answer": 1, "hooked": True} if with_hook else {"answer": 1})


async def test_turn_type_after_a_client_tool_pause_is_initial() -> None:
    kinds: List[str] = []
    hooks = HooksManager()
    hooks.on("PostModelCall", HookEntry(handler=lambda payload, ctx: kinds.append(payload["turn_type"])))
    manual = tool(name="manual", input_schema=dict, execute=False)
    client = QueuedClient([tool_call_response("r1", "manual", call_id="c1"), text_response("r2", "done")])
    request = {"model": "m", "tools": [manual], "state": MemoryStateAccessor(), "hooks": hooks}
    await call_model(client, {**request, "input": "hi"}).get_response()
    answer = {"type": "function_call_output", "callId": "c1", "output": "{}"}
    await call_model(client, {**request, "input": [answer]}).get_response()
    assert kinds == ["initial", "initial"]


async def test_a_later_failure_is_not_logged_as_unretrieved_by_quiet_getters() -> None:
    reports: List[Any] = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: reports.append(context))
    echo = tool(name="echo", input_schema=dict, execute=lambda params, ctx: {})
    client = QueuedClient([tool_call_response("r1"), _failure()])
    result = call_model(client, {"model": "m", "input": "hi", "tools": [echo], "context": {}})
    assert [snapshot async for snapshot in result.get_context_updates()] == []
    del result
    gc.collect()
    await asyncio.sleep(0)
    assert reports == []


async def test_a_run_that_cancels_leftover_tasks_records_their_outcome() -> None:
    async def run(params: Any, ctx: Any) -> None:
        await ctx["signal"].wait()

    job = tool(name="job", input_schema=dict, output_schema=Out, lifecycle="background", grace_ms=0, run=run)
    state = MemoryStateAccessor()
    client = QueuedClient([tool_call_response("r1", "job", call_id="c1"), text_response("r2", "done")])
    request = {"model": "m", "input": "hi", "tools": [job], "state": state, "async_tools": {"on_run_end": "cancel"}}
    result = call_model(client, request)
    assert await result.get_text() == "done"
    assert [task.status for task in result.get_async_tasks()] == ["cancelled"]
    assert state.stored is not None
    assert '"status":"cancelled"' in state.stored.messages[-1]["content"]

"""Port of upstream `hooks-session-lifecycle.test.ts`.

SessionStart/SessionEnd pairing on the no-tools `get_text()` path is covered by
`test_model_result_hooks.py`.
"""

from __future__ import annotations

import dataclasses
import re
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import pytest

from openrouter_agent import HookEntry, HooksManager, ModelResult, call_model, create_initial_state, step_count_is, tool
from openrouter_agent.tool_types import ConversationState
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response

echo_tool = tool(name="echo", input_schema=dict, output_schema=dict, execute=lambda params, ctx: {"ok": True})


def failure(message: str) -> Any:
    """What the SDK layer returns for a failed request."""
    return SimpleNamespace(ok=False, error=RuntimeError(message))


def track_session() -> Tuple[HooksManager, List[Tuple[str, Any]]]:
    """A manager that records `("start", config)` and `("end", reason)` in order."""
    hooks = HooksManager()
    events: List[Tuple[str, Any]] = []
    hooks.on("SessionStart", HookEntry(handler=lambda p, c: events.append(("start", p["config"]))))
    hooks.on("SessionEnd", HookEntry(handler=lambda p, c: events.append(("end", p["reason"]))))
    return hooks, events


NO_TOOLS = {"has_tools": False, "has_approval": False, "has_state": False}


async def test_session_start_config_and_complete_end_with_tools() -> None:
    client = QueuedClient([text_response("r1", "hello back")])
    hooks, events = track_session()
    request = {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks}
    assert await call_model(client, request).get_text() == "hello back"
    assert events == [("start", {**NO_TOOLS, "has_tools": True}), ("end", "complete")]


async def test_session_pairs_on_the_no_tools_text_stream() -> None:
    client = QueuedClient([text_response("r1", "hello back")])
    hooks, events = track_session()
    result = call_model(client, {"model": "test-model", "input": "hi", "hooks": hooks})
    assert [chunk async for chunk in result.get_text_stream()] == ["hello back"]
    assert events == [("start", NO_TOOLS), ("end", "complete")]


async def test_session_ends_with_max_turns_when_a_stop_condition_halts_the_loop() -> None:
    # Every response calls the tool, so only the stop condition ends the run.
    client = QueuedClient([tool_call_response("r1"), tool_call_response("r2"), tool_call_response("r3")])
    hooks, events = track_session()
    await call_model(
        client,
        {
            "model": "test-model",
            "input": "hi",
            "tools": [echo_tool],
            "stop_when": step_count_is(1),
            "hooks": hooks,
        },
    ).get_response()
    assert [event for event in events if event[0] == "end"] == [("end", "max_turns")]


async def test_inline_hook_config_fires_end_to_end() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "hello back")])
    starts: List[Any] = []
    matched: List[str] = []
    filtered_out: List[Any] = []
    await call_model(
        client,
        {
            "model": "test-model",
            "input": "hi",
            "tools": [echo_tool],
            "hooks": {
                "SessionStart": [HookEntry(handler=lambda p, c: starts.append(p))],
                "PreToolUse": [
                    HookEntry(handler=lambda p, c: matched.append(p["tool_name"]), matcher=re.compile("^ech")),
                    HookEntry(handler=lambda p, c: filtered_out.append(p), matcher="not-a-real-tool"),
                ],
            },
        },
    ).get_text()
    assert len(starts) == 1
    assert matched == ["echo"]
    assert filtered_out == []


async def test_session_ends_with_user_when_the_run_is_interrupted_via_state() -> None:
    class InterruptingAccessor(MemoryStateAccessor):
        """Reports an interruption from the second load on: the loop's own check."""

        loads = 0

        async def load(self) -> Optional[ConversationState]:
            self.loads += 1
            if self.loads < 2 or self.stored is None:
                return self.stored
            return dataclasses.replace(self.stored, interrupted_by="user")

    state = InterruptingAccessor()
    state.stored = create_initial_state("conv_interrupt")
    client = QueuedClient([tool_call_response("r1")])
    hooks, events = track_session()
    request = {"model": "test-model", "input": "hi", "tools": [echo_tool], "state": state, "hooks": hooks}
    await call_model(client, request).get_response()

    assert [event for event in events if event[0] == "end"] == [("end", "user")]
    assert len(client.requests) == 1


async def test_session_ends_with_error_when_the_initial_request_fails_while_streaming() -> None:
    hooks, events = track_session()
    result = call_model(
        QueuedClient([failure("initial api call failed")]), {"model": "test-model", "input": "hi", "hooks": hooks}
    )
    chunks: List[str] = []
    with pytest.raises(RuntimeError, match="initial api call failed"):
        async for chunk in result.get_text_stream():
            chunks.append(chunk)
    assert chunks == []
    assert events == [("start", NO_TOOLS), ("end", "error")]


async def test_session_ends_with_error_when_the_stream_fails_mid_iteration() -> None:
    async def dropped() -> AsyncIterator[Any]:
        yield {"type": "response.output_text.delta", "delta": "partial", "sequenceNumber": 0}
        raise RuntimeError("network dropped mid-stream")

    stream: Any = dropped()
    hooks, events = track_session()
    result = call_model(QueuedClient([stream]), {"model": "test-model", "input": "hi", "hooks": hooks})
    chunks: List[str] = []
    with pytest.raises(RuntimeError, match="network dropped mid-stream"):
        async for chunk in result.get_text_stream():
            chunks.append(chunk)
    assert chunks == ["partial"]
    assert events == [("start", NO_TOOLS), ("end", "error")]


@pytest.mark.parametrize(
    "getter",
    [
        "get_tool_calls",
        "get_state",
        "get_pending_tool_calls",
        "requires_approval",
        "get_context_updates",
        "get_new_messages_stream",
        "get_tool_calls_stream",
    ],
)
async def test_session_ends_with_error_whichever_getter_starts_the_run(getter: str) -> None:
    hooks, events = track_session()
    client = QueuedClient([failure(f"api failed for {getter}")])
    result = call_model(client, {"model": "test-model", "input": "hi", "hooks": hooks})
    with pytest.raises(RuntimeError, match=f"api failed for {getter}"):
        outcome = getattr(result, getter)()
        if hasattr(outcome, "__aiter__"):
            async for _ in outcome:
                pass
        else:
            await outcome
    assert events == [("start", NO_TOOLS), ("end", "error")]


async def test_throwing_session_end_handler_does_not_mask_the_original_error() -> None:
    def explode(payload: Any, ctx: Any) -> None:
        raise RuntimeError("teardown handler boom")

    hooks = HooksManager(throw_on_handler_error=True)
    hooks.on("SessionEnd", HookEntry(handler=explode))
    client = QueuedClient([tool_call_response("r1"), failure("api exploded")])
    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [echo_tool], "hooks": hooks})
    with pytest.warns(UserWarning, match="session teardown: teardown handler boom"):
        with pytest.raises(RuntimeError, match="api exploded"):
            await result.get_response()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_client_only_fields_on_the_request_are_never_sent(asynchronous: bool) -> None:
    # `call_model` removes these, but a directly built ModelResult may still carry them.
    async def temperature(_context: Any) -> float:
        return 0.5

    client = QueuedClient([text_response("r1", "hello back")])
    hooks = HooksManager()
    request: Dict[str, Any] = {"model": "test-model", "input": "hi", "hooks": hooks, "active_tools": ["echo"]}
    if asynchronous:
        request["temperature"] = temperature
    await ModelResult({"client": client, "request": request, "hooks": hooks}).get_text()

    assert len(client.requests) == 1
    sent = client.requests[0]
    assert "hooks" not in sent
    assert "active_tools" not in sent
    assert sent.get("temperature") == (0.5 if asynchronous else None)

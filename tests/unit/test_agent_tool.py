"""Port of upstream `agent-tool.test.ts`: `tool.agent()` runs a child conversation as a background task."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Awaitable, Callable, Dict, List, Optional

import pytest
from pydantic import BaseModel

from openrouter_agent import HookEntry, HooksManager, call_model, tool
from tests._fixtures import function_call_item, make_response, text_response, tool_call_response

#: Answers the nth (1-based) request of one side of the conversation.
Handler = Callable[[int], Any]


class RoutedClient:
    """Parent and child runs share one client; requests are told apart by `model`, as upstream does."""

    def __init__(self, *, parent: Handler, child: Handler) -> None:
        self._handlers = {"parent-model": parent, "child-model": child}
        self.sent: Dict[str, List[Dict[str, Any]]] = {"parent-model": [], "child-model": []}
        self.beta = type("Beta", (), {"responses": self})()

    async def send_async(self, **kwargs: Any) -> Any:
        requests = self.sent[kwargs["model"]]
        requests.append(kwargs)
        response = self._handlers[kwargs["model"]](len(requests))
        return await response if isinstance(response, Awaitable) else response

    @property
    def parent(self) -> List[Dict[str, Any]]:
        return self.sent["parent-model"]

    @property
    def child(self) -> List[Dict[str, Any]]:
        return self.sent["child-model"]


class Empty(BaseModel):
    pass


class Topic(BaseModel):
    topic: str


class Query(BaseModel):
    q: str


class Text(BaseModel):
    text: str


def _researcher(
    executed: Optional[List[str]] = None, *, result: Any = None, hooks: Optional[HooksManager] = None
) -> Any:
    def search(params: Query, _ctx: Any) -> Dict[str, Any]:
        if executed is not None:
            executed.append(params.q)
        return {"found": f"results for {params.q}"}

    child_search = tool(name="child_search", input_schema=Query, execute=search)
    return tool.agent(
        name="research_topic",
        description="Research a topic in the background.",
        input_schema=Topic,
        output_schema=Text,
        grace_ms=0,
        agent=lambda params, _ctx: {
            "model": "child-model",
            "input": f"Research: {params.topic}",
            "tools": [child_search],
            **({"hooks": hooks} if hooks is not None else {}),
        },
        result=result,
    )


def _research_call(topic: str) -> Dict[str, Any]:
    return tool_call_response("p1", "research_topic", call_id="call_r", arguments=json.dumps({"topic": topic}))


def _search_call(turn: int, query: str) -> Dict[str, Any]:
    return tool_call_response(f"c{turn}", "child_search", call_id=f"cc{turn}", arguments=json.dumps({"q": query}))


def _parent(first: Dict[str, Any], text: str = "done") -> Handler:
    """A parent that starts the agent, then answers in text."""
    return lambda turn: first if turn == 1 else text_response(f"p{turn}", text)


def _run(client: RoutedClient, agent_tool: Any, **request: Any) -> Any:
    return call_model(
        client,
        {
            "model": "parent-model",
            "input": "go",
            "tools": [agent_tool],
            "async_tools": {"drain_timeout_ms": 5_000},
            **request,
        },
    )


def _envelopes(request: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every `tool_task_result` envelope carried by a request's user messages."""
    found: List[Dict[str, Any]] = []
    for item in request["input"]:
        if item.get("role") == "user" and "tool_task_result" in str(item["content"]):
            found.extend(json.loads(line) for line in item["content"].split("\n")[1:])
    return found


# Outgoing items use `call_id`, not upstream's `callId`: `ModelResult._send` normalizes at the
# transport boundary. Deliberate.
def _output(request: Dict[str, Any], call_id: str) -> Dict[str, Any]:
    [output] = [
        item["output"]
        for item in request["input"]
        if item.get("type") == "function_call_output" and item["call_id"] == call_id
    ]
    parsed: Dict[str, Any] = json.loads(output)
    return parsed


async def test_a_child_that_pauses_fails_the_task_loudly() -> None:
    manual = tool(name="child_manual", input_schema=Empty, execute=False)
    mapped: List[Any] = []
    pausing = tool.agent(
        name="pausing_agent",
        input_schema=Empty,
        output_schema=Text,
        grace_ms=0,
        agent=lambda _params, _ctx: {"model": "child-model", "input": "do the thing", "tools": [manual]},
        result=mapped.append,
    )
    client = RoutedClient(
        parent=_parent(tool_call_response("p1", "pausing_agent", call_id="call_p")),
        child=lambda _turn: tool_call_response("c1", "child_manual", call_id="cc1"),
    )

    await _run(client, pausing).get_text()

    # The failure envelope names the pause; no partial answer reaches the result mapper.
    [envelope] = _envelopes(client.parent[-1])
    assert envelope["status"] == "failed"
    assert "the child run paused with status 'awaiting_client_tools'" in envelope["error"]
    assert mapped == []
    assert len(client.child) == 1


def test_rejects_the_reserved_names_at_definition_time() -> None:
    def build(name: str) -> Any:
        return tool.agent(
            name=name,
            input_schema=Empty,
            output_schema=Text,
            agent=lambda _params, _ctx: {"model": "child-model", "input": "x"},
        )

    with pytest.raises(ValueError, match="reserved for shared context"):
        build("shared")
    with pytest.raises(ValueError, match="reserved for the built-in task-interaction tool"):
        build("task")


async def test_runs_the_child_to_completion_and_maps_its_last_message_by_default() -> None:
    executed: List[str] = []
    client = RoutedClient(
        parent=_parent(_research_call("rust"), "working on it"),
        child=lambda turn: (
            _search_call(turn, "rust") if turn == 1 else text_response("c2", "Rust is a systems language.")
        ),
    )

    await _run(client, _researcher(executed)).get_text()

    # The child ran its own loop, and its tool ran exactly once.
    assert len(client.child) == 2
    assert executed == ["rust"]
    assert client.child[0]["input"] == [{"role": "user", "content": "Research: rust"}]
    [envelope] = _envelopes(client.parent[-1])
    assert (envelope["status"], envelope["result"]) == ("completed", {"text": "Rust is a systems language."})


async def test_a_custom_result_mapper_shapes_the_delivered_output() -> None:
    async def summarize(child: Any) -> Dict[str, str]:
        return {"text": f"SUMMARY: {await child.get_text()}"}

    client = RoutedClient(
        parent=_parent(_research_call("go"), "ok"), child=lambda _turn: text_response("c1", "Go is simple.")
    )

    await _run(client, _researcher(result=summarize)).get_text()

    [envelope] = _envelopes(client.parent[-1])
    assert envelope["result"] == {"text": "SUMMARY: Go is simple."}


async def test_a_check_reports_turns_completed_and_a_per_turn_transcript() -> None:
    first_turn_ran = asyncio.Event()
    release_child = asyncio.Event()

    async def parent(turn: int) -> Any:
        if turn == 1:
            return _research_call("zig")
        if turn == 2:
            # Check only once the child has made real progress.
            await first_turn_ran.wait()
            task_id = _output(client.parent[1], "call_r")["taskId"]
            arguments = json.dumps({"taskId": task_id, "view": "transcript"})
            return tool_call_response("p2", "task", call_id="call_check", arguments=arguments)
        release_child.set()
        return text_response(f"p{turn}", "done")

    async def child(turn: int) -> Any:
        if turn == 1:
            return _search_call(turn, "zig")
        first_turn_ran.set()
        # Hold the child's final turn until the parent has checked.
        await release_child.wait()
        return text_response("c2", "Zig is a low-level language.")

    client = RoutedClient(parent=parent, child=child)
    await _run(client, _researcher()).get_text()

    check = _output(client.parent[2], "call_check")
    assert check["mode"] == "agent"
    # The follow-up of the child's turn 1 is still gated: the turn has started but not
    # ended, so turnsCompleted must not count it.
    assert check["turnsStarted"] == 1
    assert check["turnsCompleted"] == 0
    assert '→ child_search({"q": "zig"})' in check["transcript"]


async def test_send_to_task_steers_the_child_as_a_user_message_in_its_next_request() -> None:
    steered = asyncio.Event()
    child_waiting = asyncio.Event()
    sent: List[bool] = []

    async def parent(turn: int) -> Any:
        if turn == 1:
            return _research_call("apl")
        if turn == 2:
            await child_waiting.wait()
            [task] = result.get_async_tasks()
            assert task.status == "working"
            sent.append(result.send_to_task(task.task_id, "focus on array semantics"))
            steered.set()
        return text_response(f"p{turn}", "done")

    async def child(turn: int) -> Any:
        if turn == 1:
            return _search_call(turn, "apl")
        if turn == 2:
            # Hold this turn until the parent steers, then call a tool again so the child
            # makes one more request for the queued message to ride on.
            child_waiting.set()
            await steered.wait()
            return _search_call(turn, "apl arrays")
        return text_response(f"c{turn}", "APL research complete.")

    client = RoutedClient(parent=parent, child=child)
    result = _run(client, _researcher())
    await result.get_text()

    assert sent == [True]
    message = {"role": "user", "content": "focus on array semantics"}
    assert [request["input"].count(message) for request in client.child] == [0, 0, 1]


async def test_cancel_task_cancels_a_running_child_mid_run() -> None:
    child_started = asyncio.Event()
    child_request_cancelled = asyncio.Event()
    cancelled: List[bool] = []

    async def parent(turn: int) -> Any:
        if turn == 1:
            return _research_call("cobol")
        if turn == 2:
            await child_started.wait()
            [task] = result.get_async_tasks()
            assert task.status == "working"
            cancelled.append(result.cancel_task(task.task_id, "changed my mind"))
        return text_response(f"p{turn}", "acknowledged")

    async def child(turn: int) -> Any:
        if turn == 1:
            return _search_call(turn, "cobol")
        child_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            child_request_cancelled.set()
            raise

    client = RoutedClient(parent=parent, child=child)
    result = _run(client, _researcher())
    await result.get_text()

    assert cancelled == [True]
    assert [task.status for task in result.get_async_tasks()] == ["cancelled"]
    [envelope] = _envelopes(client.parent[-1])
    assert (envelope["status"], envelope["error"]) == ("cancelled", "changed my mind")
    # The cancellation reached the child's in-flight request, and it sent no other.
    await asyncio.wait_for(child_request_cancelled.wait(), 2)
    assert len(client.child) == 2


async def test_parent_hooks_are_not_inherited_and_child_supplied_hooks_fire() -> None:
    parent_tools: List[str] = []
    child_tools: List[str] = []

    def recorder(names: List[str]) -> HooksManager:
        hooks = HooksManager()

        def record(payload: Dict[str, Any], _ctx: Any) -> None:
            names.append(payload["tool_name"])

        hooks.on("PreToolUse", HookEntry(handler=record))
        return hooks

    client = RoutedClient(
        parent=_parent(_research_call("hooks")),
        child=lambda turn: _search_call(turn, "hooks") if turn == 1 else text_response("c2", "child finished"),
    )

    await _run(client, _researcher(hooks=recorder(child_tools)), hooks=recorder(parent_tools)).get_text()

    assert parent_tools == ["research_topic"]
    assert child_tools == ["child_search"]


async def test_two_agent_calls_in_one_round_both_run_and_deliver() -> None:
    calls = [
        function_call_item("call_a", "research_topic", '{"topic":"alpha"}'),
        function_call_item("call_b", "research_topic", '{"topic":"beta"}'),
    ]
    client = RoutedClient(
        parent=_parent(make_response("p1", calls), "both running"),
        child=lambda turn: text_response(f"c{turn}", "topic researched"),
    )

    result = _run(client, _researcher())
    await result.get_text()

    assert [(task.call_id, task.status, task.mode) for task in result.get_async_tasks()] == [
        ("call_a", "completed", "agent"),
        ("call_b", "completed", "agent"),
    ]
    assert sorted(request["input"][0]["content"] for request in client.child) == ["Research: alpha", "Research: beta"]
    # Each result is delivered exactly once.
    assert sorted(envelope["callId"] for envelope in _envelopes(client.parent[-1])) == ["call_a", "call_b"]

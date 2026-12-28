"""The `task` tool in mixed rounds, on the event stream, in saved state, and with agent tools.
Ports `task-tool-integration.test.ts`."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

from pydantic import BaseModel

from openrouter_agent import call_model, deserialize_conversation_state, serialize_conversation_state, tool
from openrouter_agent.tool_types import is_tool_result_event
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    make_response,
    text_response,
    tool_call_response,
)
from tests._scripted_client import (
    ScriptedClient,
    ScriptedResponses,
    json_output_of,
    output_of,
    task_call,
    task_id_of,
    until,
)


class Empty(BaseModel):
    pass


class Job(BaseModel):
    job: str


class Output(BaseModel):
    output: str


class Key(BaseModel):
    key: str


class Ok(BaseModel):
    ok: bool


class Text(BaseModel):
    text: str


class Topic(BaseModel):
    topic: str


class GatedTool:
    def __init__(self, name: str) -> None:
        self.gate = asyncio.Event()

        async def run(params: Job, ctx: Any) -> Any:
            yield {"step": f"{name} running"}
            await self.gate.wait()
            yield {"output": f"{name} done"}

        self.tool = tool(name=name, lifecycle="background", input_schema=Job, output_schema=Output, grace_ms=0, run=run)


def release(*tools: GatedTool) -> Any:
    def step(request: Any) -> Any:
        for gated in tools:
            gated.gate.set()
        return text_response("r3", "ok")

    return step


FINAL = text_response("r4", "final")


def job(call_id: str, name: str) -> Dict[str, Any]:
    return function_call_item(call_id, name, '{"job":"j"}')


def check(request: Any, start_call_id: str, call_id: str) -> Dict[str, Any]:
    return function_call_item(call_id, "task", json.dumps({"taskId": task_id_of(request, start_call_id)}))


# -- mixed rounds and several tasks ---------------------------------------------


async def test_a_round_mixing_a_check_a_sync_tool_and_a_new_background_start() -> None:
    worker_a, worker_b = GatedTool("worker_a"), GatedTool("worker_b")

    async def lookup(params: Key, ctx: Any) -> Dict[str, str]:
        return {"value": f"v:{params.key}"}

    sync_tool = tool(name="lookup", input_schema=Key, run=lookup)

    def mixed(request: Any) -> Any:
        return make_response(
            "r2",
            [
                check(request, "call_a", "call_check"),
                function_call_item("call_sync", "lookup", '{"key":"k1"}'),
                job("call_b", "worker_b"),
            ],
        )

    async def finish(request: Any) -> Any:
        # Settle both before answering, so one drain turn delivers both.
        response = release(worker_a, worker_b)(request)
        await until(lambda: all(task.status == "completed" for task in result.get_async_tasks()))
        return response

    client = ScriptedClient([make_response("r1", [job("call_a", "worker_a")]), mixed, finish, FINAL])
    result = call_model(client, {"model": "m", "input": "go", "tools": [worker_a.tool, worker_b.tool, sync_tool]})

    assert await result.get_text() == "final"

    third = client.requests[2]
    assert json_output_of(third, "call_check")["status"] == "working"
    assert json_output_of(third, "call_sync") == {"value": "v:k1"}
    assert json_output_of(third, "call_b")["status"] == "pending"
    outputs = [item["call_id"] for item in third["input"] if item.get("type") == "function_call_output"]
    assert outputs == ["call_a", "call_check", "call_sync", "call_b"]
    assert [(task.name, task.status) for task in result.get_async_tasks()] == [
        ("worker_a", "completed"),
        ("worker_b", "completed"),
    ]


async def test_parallel_checks_on_different_tasks_answer_independently() -> None:
    worker_a, worker_b = GatedTool("worker_a"), GatedTool("worker_b")

    def check_both(request: Any) -> Any:
        return make_response("r2", [check(request, "call_a", "check_a"), check(request, "call_b", "check_b")])

    start = make_response("r1", [job("call_a", "worker_a"), job("call_b", "worker_b")])

    async def finish(request: Any) -> Any:
        response = release(worker_a, worker_b)(request)
        await until(lambda: all(task.status == "completed" for task in result.get_async_tasks()))
        return response

    client = ScriptedClient([start, check_both, finish, FINAL])
    result = call_model(client, {"model": "m", "input": "go", "tools": [worker_a.tool, worker_b.tool]})

    assert await result.get_text() == "final"

    third = client.requests[2]
    answers = [json_output_of(third, call_id) for call_id in ("check_a", "check_b")]
    assert [answer["toolName"] for answer in answers] == ["worker_a", "worker_b"]
    assert [answer["taskId"] for answer in answers] == [task_id_of(third, "call_a"), task_id_of(third, "call_b")]
    assert answers[0]["taskId"] != answers[1]["taskId"]


# -- events and state ------------------------------------------------------------


async def test_task_answers_are_broadcast_as_tool_results() -> None:
    worker = GatedTool("worker")
    client = ScriptedClient(
        [
            make_response("r1", [job("call_a", "worker")]),
            task_call("call_a", "call_check", view="logs"),
            release(worker),
            FINAL,
        ]
    )
    result = call_model(client, {"model": "m", "input": "go", "tools": [worker.tool]})

    events = [event async for event in result.get_full_responses_stream()]

    answers = [event for event in events if is_tool_result_event(event) and event["toolName"] == "task"]
    assert [(event["toolCallId"], event["source"], event["result"]["status"]) for event in answers] == [
        ("call_check", "client", "working")
    ]
    assert [entry["data"] for entry in answers[0]["result"]["logs"]] == [{"step": "worker running"}]


async def test_task_calls_and_their_outputs_are_saved_in_pairs() -> None:
    worker = GatedTool("worker")
    state = MemoryStateAccessor()
    client = ScriptedClient(
        [make_response("r1", [job("call_a", "worker")]), task_call("call_a", "call_check"), release(worker), FINAL]
    )

    await call_model(client, {"model": "m", "input": "go", "tools": [worker.tool], "state": state}).get_text()

    assert state.stored is not None
    # Saved items keep the internal `callId` spelling; only requests use `call_id`.
    history = [
        (item["type"], item["callId"])
        for item in state.stored.messages
        if item.get("type") in ("function_call", "function_call_output")
    ]
    assert history == [
        ("function_call", "call_a"),
        ("function_call_output", "call_a"),
        ("function_call", "call_check"),
        ("function_call_output", "call_check"),
    ]
    restored = deserialize_conversation_state(serialize_conversation_state(state.stored))
    assert restored.status == "complete"
    assert restored.messages == state.stored.messages


async def test_the_last_log_of_a_deferred_task_survives_a_restart() -> None:
    async def run(params: Any, ctx: Any) -> Any:
        ctx["log"]("validated inputs")
        ctx["log"]("submitted to external queue")
        return ctx["defer"]("pipe_1")

    pipeline = tool(name="external_pipeline", lifecycle="deferred", input_schema=Empty, output_schema=Ok, run=run)
    state = MemoryStateAccessor()
    request = {"model": "m", "tools": [pipeline], "state": state}
    first = QueuedClient([tool_call_response("r1", "external_pipeline", call_id="call_d")])
    await call_model(first, {**request, "input": "start"}).get_state()

    second = QueuedClient(
        [
            tool_call_response("r2", "task", call_id="call_check", arguments='{"taskId":"pipe_1"}'),
            text_response("r3", "still going"),
        ]
    )
    await call_model(second, {**request, "input": "status?"}).get_text()

    answer = json_output_of(second.requests[1], "call_check")
    assert (answer["status"], answer["lastLog"]) == ("working", "submitted to external queue")


# -- agent tools -------------------------------------------------------------------


class ByModelClient:
    """One script per model, so a parent run and its child agent can share a client."""

    def __init__(self, **scripts: List[Any]) -> None:
        self.models = {model: ScriptedResponses(steps) for model, steps in scripts.items()}
        self.beta = type("Beta", (), {"responses": self})()

    async def send_async(self, **kwargs: Any) -> Any:
        return await self.models[kwargs["model"]].send_async(**kwargs)

    def requests(self, model: str) -> List[Dict[str, Any]]:
        return self.models[model].requests


def researcher() -> Any:
    async def echo(params: Text, ctx: Any) -> Dict[str, str]:
        return {"echoed": params.text}

    child_echo = tool(name="echo", input_schema=Text, execute=echo)
    return tool.agent(
        name="research",
        input_schema=Topic,
        output_schema=Text,
        grace_ms=0,
        agent=lambda params, ctx: {"model": "child", "input": f"Research: {params.topic}", "tools": [child_echo]},
    )


START_RESEARCH = tool_call_response("p1", "research", call_id="call_r", arguments='{"topic":"x"}')


def echo_call(response_id: str, text: str) -> Dict[str, Any]:
    return tool_call_response(response_id, "echo", arguments=json.dumps({"text": text}))


async def test_steering_an_agent_task_adds_a_user_message_to_the_child() -> None:
    child_reached_second_turn, steer_answered = asyncio.Event(), asyncio.Event()

    async def child_second_turn(request: Any) -> Any:
        # One more tool turn, so the message has a next request to ride on.
        child_reached_second_turn.set()
        await steer_answered.wait()
        return echo_call("c2", "again")

    async def steer(request: Any) -> Any:
        await child_reached_second_turn.wait()
        return task_call("call_r", "call_steer", action="steer", message="narrow the scope")(request)

    def parent_third_turn(request: Any) -> Any:
        steer_answered.set()
        return text_response("p3", "waiting")

    client = ByModelClient(
        parent=[
            START_RESEARCH,
            steer,
            parent_third_turn,
            text_response("p4", "final"),
        ],
        child=[echo_call("c1", "hi"), child_second_turn, text_response("c3", "child done")],
    )

    text = await call_model(client, {"model": "parent", "input": "research x", "tools": [researcher()]}).get_text()

    assert text == "final"
    assert '"steered":true' in output_of(client.requests("parent")[2], "call_steer")
    steering = [
        [item["content"] for item in request["input"] if item.get("role") == "user"]
        for request in client.requests("child")
    ]
    assert steering == [["Research: x"], ["Research: x"], ["Research: x", "narrow the scope"]]


async def test_the_transcript_of_an_agent_task_shows_the_childs_tool_activity() -> None:
    child_reached_second_turn, release_child = asyncio.Event(), asyncio.Event()

    async def child_second_turn(request: Any) -> Any:
        child_reached_second_turn.set()
        await release_child.wait()
        return text_response("c2", "child done")

    async def ask_for_transcript(request: Any) -> Any:
        await child_reached_second_turn.wait()
        return task_call("call_r", "call_t", view="transcript")(request)

    def parent_third_turn(request: Any) -> Any:
        release_child.set()
        return text_response("p3", "waiting")

    client = ByModelClient(
        parent=[START_RESEARCH, ask_for_transcript, parent_third_turn, text_response("p4", "final")],
        child=[echo_call("c1", "probe"), child_second_turn],
    )

    await call_model(client, {"model": "parent", "input": "research x", "tools": [researcher()]}).get_text()

    answer = json_output_of(client.requests("parent")[2], "call_t")
    assert (answer["mode"], answer["status"]) == ("agent", "working")
    assert answer["transcript"].splitlines() == [
        "user: Research: x",
        '→ echo({"text": "probe"})',
        '  ⇒ {"echoed":"probe"}',
    ]

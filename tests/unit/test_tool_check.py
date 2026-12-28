"""Registration and dispatch of the universal `task` tool. Ports `tool-check.test.ts`."""

from __future__ import annotations

import asyncio
import warnings
from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel

from openrouter_agent import call_model, tool
from openrouter_agent.tool_check import needs_task_tool
from openrouter_agent.tool_executor import convert_tools_to_api_format
from tests._fixtures import (
    MemoryStateAccessor,
    QueuedClient,
    function_call_item,
    make_response,
    text_response,
    tool_call_response,
)
from tests._scripted_client import ScriptedClient, json_output_of, output_of, task_call


class Empty(BaseModel):
    pass


class Query(BaseModel):
    q: str


class Script(BaseModel):
    script: str


class Url(BaseModel):
    url: str


class Ok(BaseModel):
    ok: bool


async def return_ok(params: Any, ctx: Any) -> Dict[str, bool]:
    return {"ok": True}


def long_running(input_schema: Any = Empty, **options: Any) -> Any:
    return tool(
        name="lr", lifecycle="background", input_schema=input_schema, output_schema=Ok, run=return_ok, **options
    )


class ObservableTool:
    """A background tool that logs two progress steps, then blocks until released."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()

        async def run(params: Script, ctx: Any) -> Any:
            yield {"step": "downloading assets"}
            yield {"step": "rendering frames"}
            await self.gate.wait()
            # Upstream returns this; Python async generators cannot, so it is the final yield.
            yield {"url": "https://cdn/final.mp4"}

        self.tool = tool(
            name="render_video",
            lifecycle="background",
            input_schema=Script,
            output_schema=Url,
            grace_ms=0,
            run=run,
        )

    def finish(self, request: Any) -> Any:
        """A model step: release the body while answering with text."""
        self.gate.set()
        return text_response("r_done", "done")


START = tool_call_response("r1", "render_video", call_id="call_start", arguments='{"script":"hi"}')
FINAL = text_response("r_final", "final")


# -- registration --------------------------------------------------------------


def test_api_conversion_never_augments_a_tools_own_schema() -> None:
    (api,) = convert_tools_to_api_format([long_running(Query)])

    assert "anyOf" not in api["parameters"]
    assert list(api["parameters"]["properties"]) == ["q"]


def test_needs_task_tool_only_with_a_long_running_tool_and_a_free_name() -> None:
    sync_tool = tool(name="sync", input_schema=Empty, run=return_ok)
    assert needs_task_tool([long_running(), sync_tool]) is True
    assert needs_task_tool([sync_tool]) is False

    with pytest.raises(ValueError, match="reserved"):
        tool(name="task", input_schema=Empty, execute=return_ok)

    # A hand-built tool bypasses tool()'s guard: the built-in yields, with a warning.
    collider: Any = {"type": "function", "function": {"name": "task", "input_schema": Empty, "execute": return_ok}}
    with pytest.warns(UserWarning, match='a user tool is named "task"'):
        assert needs_task_tool([long_running(), collider]) is False


async def test_a_user_tool_named_task_owns_the_name() -> None:
    received: List[Any] = []

    async def execute(params: Any, ctx: Any) -> Dict[str, bool]:
        received.append(params)
        return {"fromUserTool": True}

    schema = {"type": "object", "properties": {"taskId": {"type": "string"}}, "required": ["taskId"]}
    collider: Any = {"type": "function", "function": {"name": "task", "input_schema": schema, "execute": execute}}
    client = QueuedClient(
        [
            tool_call_response("r1", "task", call_id="call_1", arguments='{"taskId":"t-1"}'),
            text_response("r2", "done"),
        ]
    )

    with pytest.warns(UserWarning, match="built-in task tool is disabled"):
        run = call_model(client, {"model": "m", "input": "go", "tools": [collider, long_running()]})
    await run.get_text()

    assert received == [{"taskId": "t-1"}]
    assert json_output_of(client.requests[1], "call_1") == {"fromUserTool": True}
    assert [item["name"] for item in client.requests[0]["tools"]] == ["task", "lr"]


@pytest.mark.parametrize(("async_tools", "expected"), [({}, ["lr", "task"]), ({"checkins": False}, ["lr"])])
async def test_the_task_tool_is_sent_once_unless_checkins_are_off(async_tools: Any, expected: List[str]) -> None:
    client = QueuedClient([text_response("r1", "hi")])

    await call_model(
        client, {"model": "m", "input": "hello", "tools": [long_running()], "async_tools": async_tools}
    ).get_text()

    assert [item["name"] for item in client.requests[0]["tools"]] == expected


# -- dispatch ------------------------------------------------------------------


async def drive_check(**arguments: Any) -> Dict[str, Any]:
    """Start a task, check on it with `arguments`, let it finish. Returns the check's answer."""
    observable = ObservableTool()
    client = ScriptedClient([START, task_call("call_start", "call_check", **arguments), observable.finish, FINAL])

    text = await call_model(client, {"model": "m", "input": "render", "tools": [observable.tool]}).get_text()

    assert text == "final"
    assert len(client.requests) == 4
    return json_output_of(client.requests[2], "call_check")


async def test_default_check_returns_the_status_view() -> None:
    result = await drive_check()

    assert (result["status"], result["toolName"], result["mode"]) == ("working", "render_video", "background")
    assert result["logCount"] == 2
    assert result["lastLog"] == {"step": "rendering frames"}
    assert isinstance(result["elapsedMs"], int)
    assert "logs" not in result and "transcript" not in result


async def test_logs_view_returns_the_requested_tail() -> None:
    result = await drive_check(view="logs", tail=1)

    assert [entry["data"] for entry in result["logs"]] == [{"step": "rendering frames"}]


async def test_transcript_view_renders_the_log_as_text() -> None:
    transcript = (await drive_check(view="transcript"))["transcript"]

    assert transcript.count("downloading assets") == transcript.count("rendering frames") == 1
    assert transcript.index("downloading assets") < transcript.index("rendering frames")


async def test_an_unknown_task_id_is_an_error_and_starts_nothing() -> None:
    observable = ObservableTool()
    check = tool_call_response("r2", "task", call_id="call_check", arguments='{"taskId":"task_nope"}')
    client = ScriptedClient([START, check, observable.finish, FINAL])
    result = call_model(client, {"model": "m", "input": "render", "tools": [observable.tool]})

    await result.get_text()

    answer = json_output_of(client.requests[2], "call_check")
    assert (answer["error"], answer["taskId"]) == ("unknown_task", "task_nope")
    assert [task.call_id for task in result.get_async_tasks()] == ["call_start"]


async def test_a_custom_check_sees_the_task_and_can_steer_it() -> None:
    steered: List[Any] = []
    gate = asyncio.Event()

    class CheckParams(BaseModel):
        focus: Optional[str] = None

    async def check(params: CheckParams, turn_context: Any) -> Dict[str, Any]:
        if params.focus is not None:
            turn_context["task"].send(params.focus)
        return {"state": turn_context["tool_call_status"], "seen": len(turn_context["accumulated_yielded_events"])}

    async def run(params: Any, ctx: Any) -> Any:
        ctx["on_message"](steered.append)
        yield "starting"
        await gate.wait()
        yield {"ok": True}

    steerable = tool(
        name="steerable",
        lifecycle="background",
        input_schema=Empty,
        output_schema=Ok,
        grace_ms=0,
        check={"schema": CheckParams, "execute": check},
        run=run,
    )

    def finish(request: Any) -> Any:
        gate.set()
        return text_response("r3", "done")

    client = ScriptedClient(
        [
            tool_call_response("r1", "steerable", call_id="call_s"),
            task_call("call_s", "call_check", params={"focus": "focus on pricing"}),
            finish,
            FINAL,
        ]
    )

    await call_model(client, {"model": "m", "input": "go", "tools": [steerable]}).get_text()

    assert steered == ["focus on pricing"]
    assert json_output_of(client.requests[2], "call_check") == {"state": "working", "seen": 1}


async def test_repeated_checks_are_exempt_from_doom_loop_detection() -> None:
    observable = ObservableTool()
    polls = 6
    checks = [task_call("call_start", f"call_check_{i}") for i in range(polls)]
    client = ScriptedClient([START, *checks, observable.finish, FINAL])
    result = call_model(client, {"model": "m", "input": "render", "tools": [observable.tool], "doom_loop": True})

    assert await result.get_text() == "final"

    assert await result.get_doom_loop_verdict() is None
    answers = [output_of(client.requests[i + 2], f"call_check_{i}") for i in range(polls)]
    assert ['"status":"working"' in answer for answer in answers] == [True] * polls
    assert not any("Doom loop" in answer for answer in answers)


async def test_checkins_off_restores_the_no_polling_placeholder() -> None:
    observable = ObservableTool()
    client = ScriptedClient([START, observable.finish, FINAL])

    await call_model(
        client,
        {"model": "m", "input": "render", "tools": [observable.tool], "async_tools": {"checkins": False}},
    ).get_text()

    placeholder = output_of(client.requests[1], "call_start")
    assert "do not call this tool again" in placeholder
    assert "To check progress" not in placeholder


async def test_checkins_off_disables_dispatch() -> None:
    """The other half of upstream's case title: a `task` call is then just an unknown tool."""
    observable = ObservableTool()
    check = make_response("r2", [function_call_item("call_check", "task", '{"taskId":"x"}')])

    def step(request: Any) -> Any:
        observable.gate.set()
        return check

    client = ScriptedClient([START, step])
    result = call_model(
        client,
        {"model": "m", "input": "render", "tools": [observable.tool], "async_tools": {"checkins": False}},
    )

    response = await result.get_response()

    assert response["id"] == "r2"
    assert len(client.requests) == 2


async def test_a_deferred_task_is_answered_from_saved_state_after_a_restart() -> None:
    class Review(BaseModel):
        id: str

    class Approved(BaseModel):
        approved: bool

    async def run(params: Review, ctx: Any) -> Any:
        return ctx["defer"](f"ticket_{params.id}", poll_after_ms=60_000)

    deferred = tool(name="legal_review", lifecycle="deferred", input_schema=Review, output_schema=Approved, run=run)
    state = MemoryStateAccessor()
    request = {"model": "m", "tools": [deferred], "state": state}

    first = QueuedClient([tool_call_response("r1", "legal_review", call_id="call_d", arguments='{"id":"c1"}')])
    paused = await call_model(first, {**request, "input": "review"}).get_state()
    assert paused.status == "awaiting_async_tools"

    second = QueuedClient(
        [
            tool_call_response(
                "r2", "task", call_id="call_check", arguments='{"taskId":"ticket_c1","view":"transcript"}'
            ),
            text_response("r3", "still waiting"),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert await call_model(second, {**request, "input": "any update?"}).get_text() == "still waiting"

    answer = json_output_of(second.requests[1], "call_check")
    assert (answer["status"], answer["mode"], answer["pollAfterMs"]) == ("working", "defer", 60_000)
    assert answer["transcript"] == ""
    assert "external system" in answer["note"]

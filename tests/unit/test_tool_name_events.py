"""Port of upstream `tool-name-events.test.ts`, driven through `call_model`.

Upstream calls the private `executeToolsIfNeeded()` and reads its broadcasters. Here the same
events are read through `get_full_responses_stream` (`tool.*`) and `get_tool_stream`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from pydantic import BaseModel

from openrouter_agent import call_model, tool
from openrouter_agent.tool_types import is_tool_preliminary_result_event, is_tool_result_event
from tests._fixtures import QueuedClient, text_response, tool_call_response


class Empty(BaseModel):
    pass


class Text(BaseModel):
    text: str


class Stage(BaseModel):
    stage: str


class Done(BaseModel):
    done: bool


class Question(BaseModel):
    q: str


class Answer(BaseModel):
    answer: str


class Ok(BaseModel):
    ok: bool


def _start(tool_: Any, name: str, call_id: str, arguments: str = "{}") -> Any:
    client = QueuedClient(
        [tool_call_response("r1", name, call_id=call_id, arguments=arguments), text_response("r2", "done")]
    )
    return call_model(client, {"model": "test-model", "input": "hello", "tools": [tool_]})


async def _events(result: Any) -> List[Any]:
    return [event async for event in result.get_full_responses_stream()]


def _assert_named(event: Dict[str, Any], call_id: str, name: str) -> None:
    # Python events carry both spellings of the ids.
    assert (event["toolCallId"], event["tool_call_id"]) == (call_id, call_id)
    assert (event["toolName"], event["tool_name"]) == (name, name)


def _plain(value: Any) -> Any:
    return value.model_dump() if isinstance(value, BaseModel) else value


async def test_includes_tool_name_on_tool_result_for_regular_tools() -> None:
    echo = tool(name="echo", input_schema=Text, output_schema=Text, execute=lambda params, ctx: {"text": params.text})

    events = await _events(_start(echo, "echo", "call_echo", json.dumps({"text": "hi"})))

    (event,) = [e for e in events if is_tool_result_event(e)]
    _assert_named(event, "call_echo", "echo")
    assert event["source"] == "client"
    assert _plain(event["result"]) == {"text": "hi"}


async def test_includes_tool_name_on_preliminary_and_final_generator_events() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"stage": "one"}
        yield {"stage": "two"}
        yield {"done": True}

    progress = tool(name="progress_tool", input_schema=Empty, event_schema=Stage, output_schema=Done, execute=execute)
    result = _start(progress, "progress_tool", "call_progress")

    events = await _events(result)
    tool_events = [e async for e in result.get_tool_stream()]

    preliminary = [e for e in events if is_tool_preliminary_result_event(e)]
    assert [_plain(e["result"]) for e in preliminary] == [{"stage": "one"}, {"stage": "two"}]
    for event in preliminary:
        _assert_named(event, "call_progress", "progress_tool")

    (final,) = [e for e in events if is_tool_result_event(e)]
    _assert_named(final, "call_progress", "progress_tool")
    assert _plain(final["result"]) == {"done": True}
    assert "preliminaryResults" not in final
    assert "preliminary_results" not in final
    assert events.index(preliminary[1]) < events.index(final)

    projected = [e for e in tool_events if e["type"] == "preliminary_result"]
    assert [_plain(e["result"]) for e in projected] == [{"stage": "one"}, {"stage": "two"}]
    for event in projected:
        _assert_named(event, "call_progress", "progress_tool")


async def test_includes_tool_name_on_tool_result_for_auto_resolved_hitl_tools() -> None:
    hitl = tool(
        name="hitl_tool",
        input_schema=Question,
        output_schema=Answer,
        on_tool_called=lambda params, ctx: {"answer": "42"},
    )

    events = await _events(_start(hitl, "hitl_tool", "call_hitl", json.dumps({"q": "life?"})))

    (event,) = [e for e in events if is_tool_result_event(e)]
    _assert_named(event, "call_hitl", "hitl_tool")
    assert _plain(event["result"]) == {"answer": "42"}


async def test_includes_tool_name_on_error_tool_result_events() -> None:
    async def explode(params: Any, ctx: Any) -> Any:
        raise RuntimeError("explode")

    boom = tool(name="boom", input_schema=Empty, output_schema=Ok, execute=explode)

    events = await _events(_start(boom, "boom", "call_boom"))

    (event,) = [e for e in events if is_tool_result_event(e)]
    _assert_named(event, "call_boom", "boom")
    assert event["result"] == {"error": "explode"}


def test_preserves_names_on_every_factory_shape() -> None:
    async def generate(params: Any, ctx: Any) -> Any:
        yield {"ok": True}

    regular = tool(name="alpha", input_schema=Empty, execute=lambda params, ctx: 1)
    generator = tool(name="beta", input_schema=Empty, event_schema=Stage, output_schema=Ok, execute=generate)
    manual = tool(name="gamma", input_schema=Empty, execute=False)
    hitl = tool(name="delta", input_schema=Empty, output_schema=Done, on_tool_called=lambda params, ctx: None)

    assert [t["function"]["name"] for t in (regular, generator, manual, hitl)] == ["alpha", "beta", "gamma", "delta"]

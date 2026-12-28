"""Port of upstream `tool-executor-return.test.ts`.

Python async generators cannot return a value, so where upstream returns the final result, these
tools yield it last (Idiomatic Divergence 3 in `.upstreamer/upstreamer.md`).
"""

from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel

from openrouter_agent import tool
from openrouter_agent.tool_executor import execute_generator_tool
from openrouter_agent.tool_types import ParsedToolCall

CONTEXT = {"number_of_turns": 1}


class Empty(BaseModel):
    pass


class Input(BaseModel):
    input: str


class Status(BaseModel):
    status: str


class Index(BaseModel):
    index: int


class Result(BaseModel):
    result: str


class Final(BaseModel):
    final_value: str


class Done(BaseModel):
    done: bool


async def _run(
    execute: Any, input_schema: Any, event_schema: Any, output_schema: Any, arguments: Dict[str, Any]
) -> Any:
    generated = tool(
        name="gen", input_schema=input_schema, event_schema=event_schema, output_schema=output_schema, execute=execute
    )
    preliminary: List[Any] = []
    result = await execute_generator_tool(
        generated,
        ParsedToolCall("call_1", "gen", arguments),
        CONTEXT,
        lambda call_id, value: preliminary.append(value),
    )
    assert "preliminary_results" not in result
    return result, preliminary


async def test_captures_the_last_yield_as_the_final_result() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"status": "working"}
        yield {"status": "almost done"}
        yield {"result": f"Done: {params.input}"}

    result, preliminary = await _run(execute, Input, Status, Result, {"input": "test"})

    assert "error" not in result
    assert result["result"] == Result(result="Done: test")
    assert preliminary == [Status(status="working"), Status(status="almost done")]


async def test_broadcasts_many_preliminary_results_without_retaining_them() -> None:
    count = 10_000

    async def execute(params: Any, ctx: Any) -> Any:
        for index in range(count):
            yield {"index": index}
        yield {"done": True}

    result, preliminary = await _run(execute, Empty, Index, Done, {})

    assert len(preliminary) == count
    assert result["result"] == Done(done=True)


async def test_captures_the_result_of_a_generator_with_no_events() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"result": f"Direct: {params.input}"}

    result, preliminary = await _run(execute, Input, Status, Result, {"input": "test"})

    assert "error" not in result
    assert result["result"] == Result(result="Direct: test")
    assert preliminary == []


async def test_prefers_the_final_yield_over_the_last_event() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"status": "progress 1"}
        yield {"status": "progress 2"}
        yield {"final_value": f"Final: {params.input}"}

    result, _ = await _run(execute, Input, Status, Final, {"input": "test"})

    assert "error" not in result
    assert result["result"] == Final(final_value="Final: test")


async def test_supports_yield_only_generators() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"status": "working"}
        yield {"done": True}

    result, preliminary = await _run(execute, Empty, Status, Done, {})

    assert "error" not in result
    assert result["result"] == Done(done=True)
    assert preliminary == [Status(status="working")]

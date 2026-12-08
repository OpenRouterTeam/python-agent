"""Port of upstream `tests/unit/tool-executor-return.test.ts` (1.0.0, #110).

Python async generators cannot `return` a value (Idiomatic Divergence 3), so
the return-value cases map onto the final output-shaped yield. The invariant
upstream 1.0.0 added is the same in both languages: yields are broadcast live
and are not retained on the terminal result or the `tool.result` event.
"""

from __future__ import annotations

from typing import Any, List, Tuple

from pydantic import BaseModel

from openrouter_agent import call_model, tool
from openrouter_agent.tool_executor import execute_generator_tool
from openrouter_agent.tool_types import ParsedToolCall
from tests._fixtures import QueuedClient, text_response, tool_call_response


class Status(BaseModel):
    status: str


class Result(BaseModel):
    result: str


async def test_final_output_yield_is_the_result_and_no_history_is_retained() -> None:
    async def execute(params: Any, _ctx: Any):
        yield {"status": "working"}
        yield {"status": "almost done"}
        yield {"result": f"Done: {params['input']}"}

    generator = tool(name="gen", input_schema=dict, event_schema=Status, output_schema=Result, execute=execute)
    seen: List[Tuple[str, Any]] = []

    result = await execute_generator_tool(
        generator,
        ParsedToolCall(id="test-call-1", name="gen", arguments={"input": "test"}),
        None,
        lambda call_id, event: seen.append((call_id, event)),
    )

    assert result.get("error") is None
    assert "preliminary_results" not in result
    assert result["result"] == Result(result="Done: test")
    assert [event.status for _, event in seen] == ["working", "almost done"]


async def test_broadcasts_many_preliminary_results_without_retaining_them() -> None:
    yield_count = 10_000

    async def execute(_params: Any, _ctx: Any):
        for index in range(yield_count):
            yield {"status": str(index)}
        yield {"result": "done"}

    generator = tool(name="stream", input_schema=dict, event_schema=Status, output_schema=Result, execute=execute)
    count = {"n": 0}

    def on_event(_call_id: str, _event: Any) -> None:
        count["n"] += 1

    result = await execute_generator_tool(
        generator, ParsedToolCall(id="c", name="stream", arguments={}), None, on_event
    )

    assert count["n"] == yield_count
    assert "preliminary_results" not in result
    assert result["result"] == Result(result="done")


async def test_tool_result_stream_event_carries_no_preliminary_history() -> None:
    async def execute(_params: Any, _ctx: Any):
        yield {"status": "working"}
        yield {"result": "done"}

    generator = tool(name="gen", input_schema=dict, event_schema=Status, output_schema=Result, execute=execute)
    client = QueuedClient([tool_call_response("r1", "gen", call_id="call_g"), text_response("r2", "ok")])
    result = call_model(client, {"model": "m", "input": "go", "tools": [generator]})

    events = [
        event async for event in result.get_tool_stream() if event["type"] in {"preliminary_result", "tool_result"}
    ]

    assert [event["type"] for event in events] == ["preliminary_result", "tool_result"]
    assert events[0]["tool_call_id"] == "call_g"
    final = events[1]
    assert "preliminary_results" not in final
    assert "preliminaryResults" not in final
    assert final["result"] == Result(result="done")

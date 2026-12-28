"""Port of upstream `create-tool.test.ts`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from typing_extensions import Literal

from openrouter_agent import ToolType, tool


class Input(BaseModel):
    input: str


class Weather(BaseModel):
    location: str
    units: Optional[Literal["celsius", "fahrenheit"]] = None


class Temperature(BaseModel):
    temperature: float
    description: str


class Numbers(BaseModel):
    a: int
    b: int


class Progress(BaseModel):
    progress: int


class Result(BaseModel):
    result: str


def _text(text: str) -> Dict[str, Any]:
    return {"type": "content", "value": [{"type": "input_text", "text": text}]}


def test_creates_a_regular_tool() -> None:
    created = tool(
        name="test_tool",
        description="A test tool",
        input_schema=Input,
        execute=lambda params, ctx: {"result": params.input},
    )
    assert created["type"] == ToolType.Function.value
    assert created["function"]["name"] == "test_tool"
    assert created["function"]["description"] == "A test tool"
    assert created["function"]["input_schema"] is Input


async def test_execute_receives_the_parsed_params() -> None:
    async def execute(params: Weather, ctx: Any) -> Dict[str, Any]:
        return {"location": params.location, "units": params.units}

    created = tool(name="weather", input_schema=Weather, execute=execute)
    params = Weather(location="NYC", units="fahrenheit")
    assert await created["function"]["execute"](params, None) == {"location": "NYC", "units": "fahrenheit"}


async def test_keeps_the_output_schema_and_return_value() -> None:
    async def execute(params: Any, ctx: Any) -> Dict[str, Any]:
        return {"temperature": 72, "description": "Sunny"}

    created = tool(name="get_temperature", input_schema=Weather, output_schema=Temperature, execute=execute)
    assert created["function"]["output_schema"] is Temperature
    assert await created["function"]["execute"](Weather(location="NYC"), None) == {
        "temperature": 72,
        "description": "Sunny",
    }


def test_supports_synchronous_execute() -> None:
    created = tool(name="sync_tool", input_schema=Numbers, execute=lambda params, ctx: {"sum": params.a + params.b})
    assert created["function"]["execute"](Numbers(a=5, b=3), None) == {"sum": 8}


async def test_passes_context_to_execute() -> None:
    received: List[Any] = []

    async def execute(params: Any, ctx: Any) -> Dict[str, Any]:
        received.append(ctx)
        return {}

    context = {"number_of_turns": 3, "model": "test-model"}
    await tool(name="context_tool", input_schema=dict, execute=execute)["function"]["execute"]({}, context)
    assert received == [context]


def _generator_tool(**options: Any) -> Dict[str, Any]:
    async def execute(params: Input, ctx: Any) -> Any:
        yield {"progress": 0}
        yield {"progress": 50}
        yield {"result": f"Processed: {params.input}"}

    return tool(
        name="streaming_tool",
        description="A streaming tool",
        input_schema=Input,
        event_schema=Progress,
        output_schema=Result,
        execute=execute,
        **options,
    )


def test_creates_a_generator_tool() -> None:
    created = _generator_tool()
    assert created["type"] == ToolType.Function.value
    assert created["function"]["name"] == "streaming_tool"
    assert created["function"]["event_schema"] is Progress
    assert created["function"]["output_schema"] is Result


async def test_generator_execute_yields_events_then_output() -> None:
    produced = _generator_tool()["function"]["execute"](Input(input="test"), {"number_of_turns": 1})
    assert [value async for value in produced] == [{"progress": 0}, {"progress": 50}, {"result": "Processed: test"}]


def test_creates_a_manual_tool_without_execute() -> None:
    created = tool(name="manual_tool", description="A manual tool", input_schema=Input, execute=False)
    assert created["type"] == ToolType.Function.value
    assert created["function"]["name"] == "manual_tool"
    assert "execute" not in created["function"]


def test_stores_to_model_output() -> None:
    def to_model_output(args: Dict[str, Any]) -> Dict[str, Any]:
        return _text("Image generated.")

    created = tool(
        name="image_gen", input_schema=Input, execute=lambda params, ctx: {}, to_model_output=to_model_output
    )
    assert created["function"]["to_model_output"] is to_model_output


def test_to_model_output_receives_output_and_input() -> None:
    received: List[Any] = []

    def to_model_output(args: Dict[str, Any]) -> Dict[str, Any]:
        received.append(args)
        return _text("Done")

    created = tool(
        name="test_tool",
        input_schema=Input,
        execute=lambda params, ctx: {"result": f"Processed: {params.input}"},
        to_model_output=to_model_output,
    )
    output = created["function"]["execute"](Input(input="hello"), None)

    assert created["function"]["to_model_output"]({"output": output, "input": {"input": "hello"}}) == _text("Done")
    assert received == [{"output": {"result": "Processed: hello"}, "input": {"input": "hello"}}]


async def test_supports_async_to_model_output() -> None:
    async def to_model_output(args: Dict[str, Any]) -> Dict[str, Any]:
        return _text(f"Processed: {args['output']['processed']}")

    created = tool(
        name="async_tool",
        input_schema=Input,
        execute=lambda params, ctx: {"processed": "yes"},
        to_model_output=to_model_output,
    )
    output = created["function"]["execute"](Input(input="test"), None)
    assert await created["function"]["to_model_output"]({"output": output, "input": {}}) == _text("Processed: yes")


def test_supports_to_model_output_without_an_output_schema() -> None:
    created = tool(
        name="no_schema_tool",
        input_schema=Input,
        execute=lambda params, ctx: {"raw": params.input},
        to_model_output=lambda args: _text(f"Output: {args['output']['raw']}"),
    )
    assert "output_schema" not in created["function"]
    output = created["function"]["execute"](Input(input="test"), None)
    assert created["function"]["to_model_output"]({"output": output, "input": {}}) == _text("Output: test")


def test_supports_to_model_output_on_generator_tools() -> None:
    created = _generator_tool(to_model_output=lambda args: _text(f"Final result: {args['output']['result']}"))
    model_output = created["function"]["to_model_output"]({"output": {"result": "completed"}, "input": {}})
    assert model_output == _text("Final result: completed")

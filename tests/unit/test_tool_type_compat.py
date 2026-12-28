"""Port of the runtime part of upstream `tool-type-compat.test.ts`.

Upstream mostly asserts that each schema shape type-checks and that `tool()` returns. Here each
shape goes through the path that can fail at runtime: JSON Schema generation, argument
validation, and execution.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from pydantic import AnyUrl, BaseModel, Field
from typing_extensions import Literal

from openrouter_agent import tool
from openrouter_agent.next_turn_params import execute_next_turn_params_functions
from openrouter_agent.tool_executor import convert_tools_to_api_format, execute_tool
from openrouter_agent.tool_types import ParsedToolCall


async def _execute(schema: Any, arguments: Dict[str, Any], execute: Any, **options: Any) -> Any:
    created = tool(name="t", input_schema=schema, execute=execute, **options)
    result = await execute_tool(created, ParsedToolCall("call_1", "t", arguments))
    assert "error" not in result, result
    return result["result"]


def _parameters(created: Dict[str, Any]) -> Dict[str, Any]:
    return convert_tools_to_api_format([created])[0]["parameters"]


def _schema_of(schema: Any) -> Dict[str, Any]:
    return _parameters(tool(name="t", input_schema=schema, execute=False))


async def test_accepts_a_simple_input_schema() -> None:
    class Simple(BaseModel):
        message: str

    assert _schema_of(Simple)["required"] == ["message"]
    assert await _execute(Simple, {"message": "hi"}, lambda p, c: f"Received: {p.message}") == "Received: hi"


async def test_accepts_a_nested_input_schema() -> None:
    class User(BaseModel):
        name: str
        age: int

    class Preferences(BaseModel):
        theme: Literal["light", "dark"]
        notifications: bool

    class Nested(BaseModel):
        user: User
        preferences: Preferences
        tags: List[str]

    assert _schema_of(Nested)["required"] == ["user", "preferences", "tags"]
    arguments = {
        "user": {"name": "Ada", "age": 36},
        "preferences": {"theme": "dark", "notifications": True},
        "tags": ["a"],
    }
    assert await _execute(Nested, arguments, lambda p, c: [p.user.name, p.preferences.theme]) == ["Ada", "dark"]


async def test_accepts_an_output_schema() -> None:
    class Query(BaseModel):
        query: str

    class Output(BaseModel):
        result: str
        count: int

    result = await _execute(
        Query,
        {"query": "abc"},
        lambda p, c: {"result": p.query.upper(), "count": len(p.query)},
        output_schema=Output,
    )
    assert result == Output(result="ABC", count=3)


async def test_accepts_sync_execute() -> None:
    class Value(BaseModel):
        value: int

    assert await _execute(Value, {"value": 4}, lambda p, c: p.value * 2) == 8


async def test_accepts_optional_nullable_and_defaulted_fields() -> None:
    class Fields(BaseModel):
        required: str
        optional: Optional[str] = None
        nullable: Optional[str]
        defaulted: str = "default"

    assert _schema_of(Fields)["required"] == ["required", "nullable"]
    result = await _execute(Fields, {"required": "x", "nullable": None}, lambda p, c: p.model_dump())
    assert result == {"required": "x", "optional": None, "nullable": None, "defaulted": "default"}


async def test_accepts_unions() -> None:
    class Unions(BaseModel):
        value: Union[str, int]
        status: Literal["active", "inactive", "pending"]

    properties = _schema_of(Unions)["properties"]
    assert properties["value"]["anyOf"] == [{"type": "string"}, {"type": "integer"}]
    assert properties["status"]["enum"] == ["active", "inactive", "pending"]
    assert await _execute(Unions, {"value": 3, "status": "active"}, lambda p, c: p.value) == 3


async def test_accepts_arrays_of_objects() -> None:
    class Item(BaseModel):
        id: int
        name: str

    class Items(BaseModel):
        items: List[Item]
        counts: List[int]

    arguments = {"items": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}], "counts": [1]}
    assert await _execute(Items, arguments, lambda p, c: [item.name for item in p.items]) == ["a", "b"]


def test_sends_field_descriptions() -> None:
    class Described(BaseModel):
        location: str = Field(description="City and country e.g. Tokyo, Japan")
        units: Literal["celsius", "fahrenheit"] = Field(description="Temperature units")

    properties = _schema_of(Described)["properties"]
    assert properties["location"]["description"] == "City and country e.g. Tokyo, Japan"
    assert properties["units"]["description"] == "Temperature units"


def test_accepts_manual_tools() -> None:
    class Metadata(BaseModel):
        reason: str

    class Permissions(BaseModel):
        admin_access: bool = Field(description="Whether to request admin access")
        permissions: List[Literal["read", "write", "delete"]]
        metadata: Optional[Metadata] = None

    manual = tool(name="complex_manual_tool", input_schema=Permissions, execute=False)
    assert manual["type"] == "function"
    assert "execute" not in manual["function"]
    assert _parameters(manual)["required"] == ["admin_access", "permissions"]


async def test_accepts_generator_tools() -> None:
    class Files(BaseModel):
        files: List[str]

    class Event(BaseModel):
        type: Literal["progress", "warning"]
        message: str
        data: Optional[Dict[str, Any]] = None

    class Output(BaseModel):
        processed_files: List[str]
        errors: List[str]

    async def execute(params: Files, ctx: Any) -> Any:
        for file in params.files:
            yield {"type": "progress", "message": f"Processing {file}"}
        yield {"processed_files": params.files, "errors": []}

    generator = tool(name="gen", input_schema=Files, event_schema=Event, output_schema=Output, execute=execute)
    events: List[Any] = []
    result = await execute_tool(
        generator,
        ParsedToolCall("call_1", "gen", {"files": ["a", "b"]}),
        on_preliminary_result=lambda call_id, event: events.append(event.message),
    )
    assert events == ["Processing a", "Processing b"]
    assert result["result"] == Output(processed_files=["a", "b"], errors=[])


async def test_accepts_next_turn_params_on_executable_tools() -> None:
    class Complexity(BaseModel):
        complexity: Literal["low", "medium", "high"]

    adaptive = tool(
        name="adaptive",
        input_schema=Complexity,
        # Like approval checks, these receive the validated arguments as a dict.
        next_turn_params={
            "temperature": lambda p, c: {"low": 0.3, "medium": 0.7, "high": 1.0}[p["complexity"]],
            "max_output_tokens": lambda p, c: 4000 if p["complexity"] == "high" else 2000,
        },
        execute=lambda p, c: "ok",
    )
    call = ParsedToolCall("call_1", "adaptive", {"complexity": "high"})
    computed = await execute_next_turn_params_functions([call], [adaptive], {"model": "m", "input": "x"})
    assert computed == {"temperature": 1.0, "max_output_tokens": 4000}


async def test_accepts_next_turn_params_on_manual_tools() -> None:
    class Preference(BaseModel):
        model_preference: str

    manual = tool(
        name="manual",
        input_schema=Preference,
        next_turn_params={"model": lambda p, c: p["model_preference"]},
        execute=False,
    )
    call = ParsedToolCall("call_1", "manual", {"model_preference": "other/model"})
    computed = await execute_next_turn_params_functions([call], [manual], {"model": "m", "input": "x"})
    assert computed == {"model": "other/model"}


async def test_handles_an_empty_object_schema() -> None:
    class Empty(BaseModel):
        pass

    assert _schema_of(Empty)["properties"] == {}
    assert await _execute(Empty, {}, lambda p, c: "No input needed") == "No input needed"


async def test_handles_deeply_nested_schemas() -> None:
    class Level3(BaseModel):
        value: str

    class Level2(BaseModel):
        level3: Level3

    class Level1(BaseModel):
        level2: Level2

    class Root(BaseModel):
        level1: Level1

    arguments = {"level1": {"level2": {"level3": {"value": "deep"}}}}
    assert await _execute(Root, arguments, lambda p, c: p.level1.level2.level3.value) == "deep"


async def test_handles_every_primitive_type() -> None:
    class Primitives(BaseModel):
        text: str
        number: float
        flag: bool
        integer: int
        date: datetime
        nothing: None
        anything: Any

    assert _schema_of(Primitives)["required"] == list(Primitives.model_fields)
    arguments = {
        "text": "x",
        "number": 1.5,
        "flag": True,
        "integer": 2**70,
        "date": "2026-01-02T03:04:05",
        "nothing": None,
        "anything": [1],
    }
    parsed = await _execute(Primitives, arguments, lambda p, c: p.model_dump())
    assert parsed == {**arguments, "date": datetime(2026, 1, 2, 3, 4, 5)}


async def test_enforces_refinements() -> None:
    class Refined(BaseModel):
        url: AnyUrl
        uuid: UUID
        positive: float = Field(gt=0)
        bounded: int = Field(ge=0, le=100)
        text: str = Field(min_length=1, max_length=255)

    refined = tool(name="refined", input_schema=Refined, execute=lambda p, c: p.text)
    properties = _parameters(refined)["properties"]
    assert (properties["bounded"]["minimum"], properties["bounded"]["maximum"]) == (0, 100)
    assert (properties["text"]["minLength"], properties["text"]["maxLength"]) == (1, 255)

    valid = {
        "url": "https://example.com",
        "uuid": "12345678-1234-5678-1234-567812345678",
        "positive": 1,
        "bounded": 5,
        "text": "ok",
    }
    assert await _execute(Refined, valid, lambda p, c: p.text) == "ok"
    rejected = await execute_tool(refined, ParsedToolCall("call_1", "refined", {**valid, "bounded": 101}))
    assert "bounded" in str(rejected["error"])

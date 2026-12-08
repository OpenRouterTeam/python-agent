"""Port of upstream `tests/unit/manual-tool-wire-schema.test.ts` (#118) and the
`wireInputSchema` half of #146 (`mark_mcp(..., wire_input_schema=...)`)."""

from __future__ import annotations

import copy

import pytest
from pydantic import BaseModel

from openrouter_agent import tool
from openrouter_agent.tool import mark_mcp
from openrouter_agent.tool_executor import convert_tools_to_api_format


class ChoiceInput(BaseModel):
    choice: str


class ValueInput(BaseModel):
    value: str


class CountInput(BaseModel):
    count: float


def test_serializes_any_of_and_one_of_while_sanitizing_tilde_prefixed_keys() -> None:
    wire_input_schema = {
        "type": "object",
        "~rootMetadata": "remove me",
        "properties": {
            "choice": {
                "~propertyMetadata": "remove me",
                "anyOf": [{"type": "string"}, {"type": "number"}],
                "oneOf": [{"const": "first"}, {"const": "second"}],
            }
        },
        "required": ["choice"],
    }
    manual = tool(
        name="choose_value",
        description="Choose a value",
        input_schema=ChoiceInput,
        wire_input_schema=wire_input_schema,
        execute=False,
        strict=True,
    )

    emitted = convert_tools_to_api_format([manual])[0]

    assert emitted["type"] == "function"
    assert emitted["name"] == "choose_value"
    assert emitted["description"] == "Choose a value"
    assert emitted["strict"] is True
    assert emitted["parameters"] == {
        "type": "object",
        "properties": {
            "choice": {
                "anyOf": [{"type": "string"}, {"type": "number"}],
                "oneOf": [{"const": "first"}, {"const": "second"}],
            }
        },
        "required": ["choice"],
    }


def test_does_not_mutate_the_caller_owned_schema_and_emits_a_copy() -> None:
    wire_input_schema = {
        "type": "object",
        "~rootMetadata": True,
        "properties": {"value": {"type": "string", "~nestedMetadata": True}},
    }
    original = copy.deepcopy(wire_input_schema)
    manual = tool(name="copy_schema", input_schema=ValueInput, wire_input_schema=wire_input_schema, execute=False)

    parameters = convert_tools_to_api_format([manual])[0]["parameters"]

    assert wire_input_schema == original
    assert parameters is not wire_input_schema
    assert parameters == {"type": "object", "properties": {"value": {"type": "string"}}}


def test_falls_back_to_the_generated_schema_without_wire_input_schema() -> None:
    manual = tool(name="fallback_schema", input_schema=ValueInput, execute=False)

    parameters = convert_tools_to_api_format([manual])[0]["parameters"]

    assert parameters["type"] == "object"
    assert parameters["properties"]["value"]["type"] == "string"


def test_executable_tools_use_the_generated_schema_and_reject_a_wire_schema() -> None:
    executable = tool(name="counter", input_schema=CountInput, execute=lambda params, _ctx: params.count)
    parameters = convert_tools_to_api_format([executable])[0]["parameters"]
    assert parameters["properties"]["count"]["type"] == "number"

    # Upstream types `wireInputSchema` as `never` on executable configs; the
    # runtime equivalent here is a construction-time error.
    with pytest.raises(ValueError, match="only supported on manual tools"):
        tool(
            name="counter",
            input_schema=CountInput,
            execute=lambda params, _ctx: params.count,
            wire_input_schema={"type": "object"},
        )


def test_mark_mcp_wire_input_schema_is_serialized_and_input_schema_still_validates() -> None:
    server_schema = {
        "type": "object",
        "properties": {"when": {"type": "string", "format": "date-time"}},
        "required": ["when"],
    }
    base = tool(name="remote", input_schema=dict, execute=lambda params, _ctx: params)

    branded = mark_mcp(base, wire_input_schema=server_schema)

    # Non-mutating: the original tool keeps its own function definition.
    assert "wire_input_schema" not in base["function"]
    assert branded["function"]["execute"] is base["function"]["execute"]
    assert convert_tools_to_api_format([branded])[0]["parameters"] == server_schema

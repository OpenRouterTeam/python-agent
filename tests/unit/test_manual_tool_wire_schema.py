"""Port of upstream `manual-tool-wire-schema.test.ts`."""

from __future__ import annotations

import copy
from typing import Any, Dict

import pytest
from pydantic import BaseModel

from openrouter_agent import tool
from openrouter_agent.tool_executor import convert_tools_to_api_format


class Choice(BaseModel):
    choice: str


class Value(BaseModel):
    value: str


class Count(BaseModel):
    count: float


def test_serializes_any_of_and_one_of_while_removing_tilde_keys() -> None:
    choice = {
        "anyOf": [{"type": "string"}, {"type": "number"}],
        "oneOf": [{"const": "first"}, {"const": "second"}],
    }
    manual = tool(
        name="choose_value",
        description="Choose a value",
        input_schema=Choice,
        wire_input_schema={
            "type": "object",
            "~rootMetadata": "remove me",
            "properties": {"choice": {"~propertyMetadata": "remove me", **choice}},
            "required": ["choice"],
        },
        execute=False,
        strict=True,
    )

    assert convert_tools_to_api_format([manual]) == [
        {
            "type": "function",
            "name": "choose_value",
            "description": "Choose a value",
            "strict": True,
            "parameters": {"type": "object", "properties": {"choice": choice}, "required": ["choice"]},
        }
    ]


def test_does_not_mutate_the_caller_owned_schema() -> None:
    schema: Dict[str, Any] = {
        "type": "object",
        "~rootMetadata": True,
        "properties": {"value": {"type": "string", "~nestedMetadata": True}},
    }
    original = copy.deepcopy(schema)
    manual = tool(name="copy_schema", input_schema=Value, wire_input_schema=schema, execute=False)

    (api,) = convert_tools_to_api_format([manual])

    assert schema == original
    assert api["parameters"] is not schema
    assert api["parameters"]["properties"] is not schema["properties"]


def test_falls_back_to_the_derived_schema() -> None:
    (api,) = convert_tools_to_api_format([tool(name="fallback_schema", input_schema=Value, execute=False)])
    assert api["parameters"]["type"] == "object"
    assert api["parameters"]["properties"]["value"]["type"] == "string"


def test_uses_the_derived_schema_for_executable_tools() -> None:
    executable = tool(name="shared_context_tool", input_schema=Count, execute=lambda params, ctx: params.count)
    (api,) = convert_tools_to_api_format([executable])
    assert api["parameters"]["type"] == "object"
    assert api["parameters"]["properties"]["count"]["type"] == "number"


def test_rejects_a_wire_schema_on_executable_tools() -> None:
    """Upstream refuses this at the type level; Python has to at runtime."""
    with pytest.raises(ValueError, match="only supported on manual tools"):
        tool(name="t", input_schema=Value, wire_input_schema={"type": "object"}, execute=lambda params, ctx: 1)

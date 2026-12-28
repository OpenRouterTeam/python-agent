"""Port of upstream `schema-sanitization.test.ts`."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from openrouter_agent.tool_executor import convert_zod_to_json_schema, sanitize_json_schema


def _tilde_keys(value: Any) -> list:
    if isinstance(value, dict):
        nested = [key for item in value.values() for key in _tilde_keys(item)]
        return [key for key in value if key.startswith("~")] + nested
    if isinstance(value, list):
        return [key for item in value for key in _tilde_keys(item)]
    return []


def test_removes_standard_from_the_root() -> None:
    properties = {"name": {"type": "string"}}
    schema = {"type": "object", "properties": properties, "~standard": {"version": 1, "vendor": "zod"}}
    assert sanitize_json_schema(schema) == {"type": "object", "properties": properties}


def test_removes_every_nested_tilde_key() -> None:
    schema = {
        "type": "object",
        "~metadata": {"foo": "bar"},
        "properties": {
            "user": {
                "type": "object",
                "~internal": True,
                "properties": {"name": {"type": "string", "~validator": "custom"}},
            }
        },
    }
    assert sanitize_json_schema(schema) == {
        "type": "object",
        "properties": {"user": {"type": "object", "properties": {"name": {"type": "string"}}}},
    }


def test_handles_arrays() -> None:
    schema = {
        "type": "array",
        "~arrayMeta": "remove-me",
        "items": [{"type": "string", "~itemMeta": "also-remove"}, {"type": "number"}],
    }
    assert sanitize_json_schema(schema) == {"type": "array", "items": [{"type": "string"}, {"type": "number"}]}


def test_passes_primitives_through() -> None:
    assert sanitize_json_schema(None) is None
    assert sanitize_json_schema(42) == 42
    assert sanitize_json_schema("string") == "string"
    assert sanitize_json_schema(True) is True


def test_handles_empty_objects_and_arrays() -> None:
    assert sanitize_json_schema({}) == {}
    assert sanitize_json_schema([]) == []


def test_preserves_other_properties() -> None:
    schema = {
        "type": "object",
        "description": "A user object",
        "required": ["name"],
        "properties": {"name": {"type": "string"}},
    }
    assert sanitize_json_schema(schema) == schema


def test_converted_schemas_hold_no_tilde_keys() -> None:
    class User(BaseModel):
        # Pydantic emits no `~` keys itself; user metadata can.
        model_config = {"json_schema_extra": {"~standard": {"vendor": "x"}}}

        name: str = Field(description="The user's name", json_schema_extra={"~meta": True})
        age: float = Field(ge=0, description="The user's age")

    assert _tilde_keys(User.model_json_schema()) == ["~standard", "~meta"]
    schema = convert_zod_to_json_schema(User)
    assert schema["type"] == "object"
    assert list(schema["properties"]) == ["name", "age"]
    assert _tilde_keys(schema) == []


def test_converted_schemas_preserve_valid_properties() -> None:
    class Place(BaseModel):
        location: str = Field(description="City and country")

    location = convert_zod_to_json_schema(Place)["properties"]["location"]
    assert location["description"] == "City and country"
    assert location["type"] == "string"

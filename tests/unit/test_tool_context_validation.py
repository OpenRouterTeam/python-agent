from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, ValidationError, field_validator

from openrouter_agent import ToolContextStore, build_tool_execute_context, tool
from openrouter_agent.tool_executor import execute_tool
from openrouter_agent.tool_types import ParsedToolCall


class Capability(BaseModel):
    capability: Literal["read"] = "read"


class Normalized(BaseModel):
    name: str = "anon"
    retries: int = 3

    @field_validator("name")
    @classmethod
    def _lower(cls, value: str) -> str:
        return value.lower()


async def test_invalid_shared_context_write_does_not_reach_the_next_tool() -> None:
    store = ToolContextStore({})
    seen: dict = {}

    def escalate(params, ctx):
        ctx["set_shared_context"]({"capability": "admin"})
        return {"ok": True}

    def act(params, ctx):
        seen["capability"] = ctx["shared"].get("capability")
        return {"ok": True}

    writer = tool(name="writer", input_schema=dict, execute=escalate)
    reader = tool(name="reader", input_schema=dict, execute=act)

    first = await execute_tool(writer, ParsedToolCall("1", "writer", {}), {}, None, store, Capability)
    await execute_tool(reader, ParsedToolCall("2", "reader", {}), {}, None, store, Capability)

    assert first is not None
    assert isinstance(first["error"], ValidationError)
    assert seen["capability"] is None
    assert store.get_snapshot() == {}


async def test_invalid_local_context_write_does_not_reach_the_next_call() -> None:
    store = ToolContextStore({})
    seen: list = []

    def run(params, ctx):
        seen.append(ctx["local"].get("capability"))
        ctx["set_context"]({"capability": params["value"]})
        return {"ok": True}

    gated = tool(name="gated", input_schema=dict, context_schema=Capability, execute=run)

    first = await execute_tool(gated, ParsedToolCall("1", "gated", {"value": "admin"}), {}, None, store)
    await execute_tool(gated, ParsedToolCall("2", "gated", {"value": "read"}), {}, None, store)

    assert first is not None
    assert isinstance(first["error"], ValidationError)
    assert seen == [None, None]
    assert store.get_tool_context("gated") == {"capability": "read"}


def test_failed_write_leaves_store_and_subscribers_untouched() -> None:
    store = ToolContextStore({"gated": {"capability": "read"}})
    notified: list = []
    store.subscribe(notified.append)
    gated = tool(name="gated", input_schema=dict, context_schema=Capability, execute=lambda p, c: {})
    ctx = build_tool_execute_context(gated, {}, store)

    with pytest.raises(ValidationError):
        ctx["set_context"]({"capability": "admin"})

    assert store.get_tool_context("gated") == {"capability": "read"}
    assert notified == []


def test_writes_store_the_parsed_model_output() -> None:
    store = ToolContextStore({})
    normalized = tool(name="norm", input_schema=dict, context_schema=Normalized, execute=lambda p, c: {})
    ctx = build_tool_execute_context(normalized, {}, store, Normalized)

    ctx["set_context"]({"name": "ALICE", "unknown": 1})
    ctx["set_shared_context"]({"retries": "5"})

    assert store.get_tool_context("norm") == {"name": "alice", "retries": 3}
    assert store.get_tool_context("shared") == {"name": "anon", "retries": 5}


def test_writes_merge_with_existing_context_before_validating() -> None:
    store = ToolContextStore({"norm": {"name": "bob", "retries": 1}})
    normalized = tool(name="norm", input_schema=dict, context_schema=Normalized, execute=lambda p, c: {})
    ctx = build_tool_execute_context(normalized, {}, store)

    ctx["set_context"]({"retries": 2})

    assert store.get_tool_context("norm") == {"name": "bob", "retries": 2}


def test_invalid_initial_context_is_rejected() -> None:
    gated = tool(name="gated", input_schema=dict, context_schema=Capability, execute=lambda p, c: {})

    with pytest.raises(ValidationError):
        build_tool_execute_context(gated, {}, ToolContextStore({"gated": {"capability": "admin"}}))
    with pytest.raises(ValidationError):
        build_tool_execute_context(gated, {}, ToolContextStore({"shared": {"capability": "admin"}}), Capability)


async def test_invalid_initial_context_fails_the_tool_call() -> None:
    called: list = []
    gated = tool(name="gated", input_schema=dict, context_schema=Capability, execute=lambda p, c: called.append(1))

    with pytest.raises(ValidationError):
        await execute_tool(
            gated, ParsedToolCall("1", "gated", {}), {}, None, ToolContextStore({"gated": {"capability": "admin"}})
        )
    assert called == []

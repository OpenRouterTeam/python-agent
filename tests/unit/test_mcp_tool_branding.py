from __future__ import annotations

import copy
import json
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from openrouter_agent import call_model, is_mcp_tool, mark_mcp, server_tool, tool
from openrouter_agent.tool_executor import convert_tools_to_api_format
from tests._fixtures import QueuedClient, function_call_item, make_response, text_response


def test_mark_mcp_is_non_mutating_and_is_mcp_tool_detects_the_brand() -> None:
    base = tool(name="remote_search", input_schema=dict, output_schema=dict, execute=lambda p, c: {"ok": True})

    branded = mark_mcp(base)

    assert base is not branded
    assert is_mcp_tool(base) is False
    assert is_mcp_tool(branded) is True
    # Runtime shape (type/function) unaffected -- only the additive brand.
    assert branded["type"] == base["type"]
    assert branded["function"] is base["function"]


def test_is_mcp_tool_false_for_plain_mappings_and_server_tools() -> None:
    from openrouter_agent import server_tool

    assert is_mcp_tool({"type": "function", "function": {"name": "x"}}) is False
    assert is_mcp_tool(server_tool({"type": "web_search"})) is False


async def test_mcp_branded_tool_result_carries_source_mcp_in_tool_result_event() -> None:
    remote_tool = mark_mcp(
        tool(name="remote_echo", input_schema=dict, output_schema=dict, execute=lambda p, c: {"ok": True})
    )
    client = QueuedClient(
        [make_response("r1", [function_call_item("call_1", "remote_echo", "{}")]), text_response("r2", "done")]
    )

    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [remote_tool]})

    events = []
    async for event in result.get_tool_stream():
        if event.get("type") == "tool_result":
            events.append(event)
    await result.get_response()

    assert events[0]["source"] == "mcp"


async def test_regular_client_tool_result_carries_source_client() -> None:
    local_tool = tool(name="local_echo", input_schema=dict, output_schema=dict, execute=lambda p, c: {"ok": True})
    client = QueuedClient(
        [make_response("r1", [function_call_item("call_1", "local_echo", "{}")]), text_response("r2", "done")]
    )

    result = call_model(client, {"model": "test-model", "input": "hi", "tools": [local_tool]})

    events = []
    async for event in result.get_tool_stream():
        if event.get("type") == "tool_result":
            events.append(event)
    await result.get_response()

    assert events[0]["source"] == "client"


# -- mark_mcp options ------------------------------------------------------------
# The parts of upstream `mcp/annotations`, `mcp/wire-input-schema`, and `mcp/loop-key` that
# `mark_mcp` itself provides. Discovery, caching, and wrapping belong to the unported MCP package.


class _Search(BaseModel):
    count: int


def _search(**options: Any) -> Dict[str, Any]:
    return tool(name="search", input_schema=_Search, execute=lambda params, ctx: {"count": params.count}, **options)


def test_mark_mcp_records_the_servers_annotations() -> None:
    annotations: Any = {"title": "Search", "readOnlyHint": True, "idempotentHint": True, "openWorldHint": False}
    base = _search()

    assert mark_mcp(base, annotations=annotations)["annotations"] == annotations
    assert "annotations" not in mark_mcp(base)
    assert "annotations" not in base


def test_annotations_are_not_sent_to_the_model() -> None:
    marked = mark_mcp(_search(), annotations={"readOnlyHint": True, "destructiveHint": False})
    assert convert_tools_to_api_format([marked]) == convert_tools_to_api_format([_search()])


async def test_wire_input_schema_is_sent_verbatim_and_calls_are_still_validated() -> None:
    schema: Dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "when": {"type": "string", "format": "date-time"},
            "count": {"type": "integer", "minimum": 1},
            "point": {"type": "array", "prefixItems": [{"type": "number"}, {"type": "number"}], "items": False},
            "filter": {"$ref": "#/$defs/Filter"},
        },
        "required": ["count"],
        "$defs": {
            "Filter": {"type": "object", "properties": {"tag": {"type": "string"}}, "additionalProperties": False}
        },
    }
    original = copy.deepcopy(schema)
    calls = [function_call_item("bad", "search", '{"count":"two"}'), function_call_item("ok", "search", '{"count":2}')]
    client = QueuedClient([make_response("r1", calls), text_response("r2", "done")])

    marked = mark_mcp(_search(), wire_input_schema=schema)
    await call_model(client, {"model": "test-model", "input": "hi", "tools": [marked]}).get_response()

    assert client.requests[0]["tools"][0]["parameters"] == original
    assert schema == original
    outputs = {
        item["call_id"]: json.loads(item["output"])
        for item in client.requests[1]["input"]
        if item.get("type") == "function_call_output"
    }
    assert list(outputs) == ["bad", "ok"]
    assert list(outputs["bad"]) == ["error"]
    assert outputs["ok"] == {"count": 2}


def _command_key(args: Any) -> Any:
    return args["command"]


@pytest.mark.parametrize("loop_key", [["command", "cwd"], _command_key, False])
def test_mark_mcp_attaches_a_loop_key_without_mutating_the_tool(loop_key: Any) -> None:
    base = _search()
    marked = mark_mcp(base, loop_key=loop_key)
    assert marked["function"]["loop_key"] is loop_key
    assert "loop_key" not in base["function"]


def test_mark_mcp_loop_key_overrides_the_tools_own() -> None:
    base = _search(loop_key=["count"])
    assert mark_mcp(base, loop_key=False)["function"]["loop_key"] is False
    assert mark_mcp(base)["function"]["loop_key"] == ["count"]


def test_mark_mcp_leaves_loop_key_absent_by_default() -> None:
    assert "loop_key" not in mark_mcp(_search())["function"]


def test_mark_mcp_attaches_a_loop_key_to_generator_tools() -> None:
    async def execute(params: Any, ctx: Any) -> Any:
        yield {"ok": True}

    generator = tool(name="gen", input_schema=dict, event_schema=dict, output_schema=dict, execute=execute)
    fields: List[str] = ["command"]
    assert mark_mcp(generator, loop_key=fields)["function"]["loop_key"] == fields


def test_mark_mcp_adds_no_function_options_to_server_tools() -> None:
    marked = mark_mcp(server_tool({"type": "web_search"}), loop_key=False, wire_input_schema={"type": "object"})
    assert is_mcp_tool(marked) is True
    assert "function" not in marked

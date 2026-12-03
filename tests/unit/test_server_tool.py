"""Port of upstream tests/unit/server-tool.test.ts -- serialization cases.

Not ported here: the stable tool-set `id` on `server_tool()` (`server:<type>`,
override, empty-id rejection) belongs to upstream's tool-set feature (#31/#102),
which this port does not have yet; the agent-tool / unified-run-tool `strict`
cases depend on `tool.agent()` / unified `run` tools, likewise not ported. The
`@ts-expect-error` cases are type-level only.
"""

from __future__ import annotations

from typing import Any, Dict

from pydantic import BaseModel

from openrouter_agent import call_model, server_tool, tool
from openrouter_agent.tool_executor import convert_tools_to_api_format
from openrouter_agent.tool_types import is_client_tool, is_server_tool
from tests._fixtures import QueuedClient, text_response


class EchoInput(BaseModel):
    msg: str


def _echo(**extra: Any) -> Dict[str, Any]:
    return tool(name="echo", input_schema=EchoInput, execute=lambda params, _ctx: params.msg, **extra)


def test_server_tool_is_branded_and_carries_the_config_through() -> None:
    t = server_tool({"type": "web_search_2025_08_26", "engine": "exa", "max_results": 10})

    assert t["_brand"] == "server-tool"
    assert t["config"]["type"] == "web_search_2025_08_26"
    assert is_server_tool(t) is True
    assert is_client_tool(t) is False


def test_passes_server_tool_configs_through_verbatim() -> None:
    api = convert_tools_to_api_format(
        [
            server_tool({"type": "openrouter:datetime"}),
            server_tool({"type": "web_search_2025_08_26", "engine": "native"}),
        ]
    )

    assert api == [{"type": "openrouter:datetime"}, {"type": "web_search_2025_08_26", "engine": "native"}]


def test_shapes_client_tools_into_the_function_call_api_format() -> None:
    api = convert_tools_to_api_format([_echo()])

    assert len(api) == 1
    assert api[0]["type"] == "function"
    assert api[0]["name"] == "echo"
    assert api[0]["parameters"]["properties"]["msg"]["type"] == "string"


def test_serializes_strict_true_from_the_tool_definition() -> None:
    api = convert_tools_to_api_format([_echo(strict=True)])

    assert api[0]["type"] == "function"
    assert api[0]["name"] == "echo"
    assert api[0]["strict"] is True


def test_serializes_strict_false_as_false_instead_of_null() -> None:
    api = convert_tools_to_api_format([_echo(strict=False)])

    assert api[0]["strict"] is False


def test_defaults_strict_to_null_when_not_declared() -> None:
    api = convert_tools_to_api_format([_echo()])

    assert "strict" in api[0]
    assert api[0]["strict"] is None


def test_mixes_client_and_server_tools_in_one_array_in_order() -> None:
    api = convert_tools_to_api_format([_echo(), server_tool({"type": "image_generation", "size": "1024x1024"})])

    assert [entry["type"] for entry in api] == ["function", "image_generation"]
    assert api[0]["name"] == "echo"
    assert api[1]["size"] == "1024x1024"


async def test_strict_reaches_the_dispatched_request() -> None:
    client = QueuedClient([text_response("r1", "ok")])

    await call_model(client, {"model": "test-model", "input": "hi", "tools": [_echo(strict=True)]}).get_text()

    assert len(client.requests) == 1
    assert [entry["strict"] for entry in client.requests[0]["tools"]] == [True]

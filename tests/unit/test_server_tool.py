"""Port of upstream `server-tool.test.ts`."""

from __future__ import annotations

from typing import Any, Dict

import pytest
from pydantic import BaseModel

from openrouter_agent import is_client_tool, is_server_tool, server_tool, tool
from openrouter_agent.tool_executor import convert_tools_to_api_format


class Message(BaseModel):
    msg: str


class Topic(BaseModel):
    topic: str


class Text(BaseModel):
    text: str


def _echo(**options: Any) -> Dict[str, Any]:
    return tool(name="echo", input_schema=Message, execute=lambda params, ctx: params.msg, **options)


def test_creates_a_branded_server_tool_carrying_the_config_through() -> None:
    config = {"type": "web_search_2025_08_26", "engine": "exa", "max_results": 10}
    created = server_tool(config)
    assert created["_brand"] == "server-tool"
    assert created["config"] == config
    assert created["id"] == "server:web_search_2025_08_26"
    assert is_server_tool(created) is True
    assert is_client_tool(created) is False


def test_allows_overriding_the_tool_set_id() -> None:
    assert server_tool({"type": "web_search_2025_08_26"}, id="server:public_search")["id"] == "server:public_search"


def test_rejects_an_empty_tool_set_id() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        server_tool({"type": "openrouter:datetime"}, id="")


def test_keeps_nested_config_values() -> None:
    clock = server_tool({"type": "openrouter:datetime", "parameters": {"timezone": "America/New_York"}})
    assert clock["config"]["parameters"] == {"timezone": "America/New_York"}


def test_passes_server_tool_configs_through_verbatim() -> None:
    api = convert_tools_to_api_format(
        [
            server_tool({"type": "openrouter:datetime"}),
            server_tool({"type": "web_search_2025_08_26", "engine": "native"}),
        ]
    )
    assert api == [{"type": "openrouter:datetime"}, {"type": "web_search_2025_08_26", "engine": "native"}]


def test_shapes_client_tools_into_the_function_call_format() -> None:
    (api,) = convert_tools_to_api_format([_echo()])
    assert api["type"] == "function"
    assert api["name"] == "echo"
    assert "description" in api
    assert api["description"] is None


def test_serializes_strict_true() -> None:
    (api,) = convert_tools_to_api_format([_echo(strict=True)])
    assert (api["type"], api["name"], api["strict"]) == ("function", "echo", True)


def test_serializes_strict_true_from_a_run_tool() -> None:
    run_echo = tool(
        name="run-echo", input_schema=Message, strict=True, lifecycle="sync", run=lambda params, ctx: params.msg
    )
    (api,) = convert_tools_to_api_format([run_echo])
    assert (api["type"], api["name"], api["strict"]) == ("function", "run-echo", True)


def test_serializes_strict_true_from_an_agent_tool() -> None:
    research = tool.agent(
        name="research",
        input_schema=Topic,
        output_schema=Text,
        strict=True,
        agent=lambda params, ctx: {"model": "test-model", "input": params.topic},
    )
    (api,) = convert_tools_to_api_format([research])
    assert (api["type"], api["name"], api["strict"]) == ("function", "research", True)


def test_serializes_strict_false_as_false() -> None:
    (api,) = convert_tools_to_api_format([_echo(strict=False)])
    assert api["strict"] is False


def test_defaults_strict_to_null_when_not_declared() -> None:
    (api,) = convert_tools_to_api_format([_echo()])
    assert "strict" in api
    assert api["strict"] is None


def test_mixes_client_and_server_tools_in_order() -> None:
    api = convert_tools_to_api_format([_echo(), server_tool({"type": "image_generation", "size": "1024x1024"})])
    assert len(api) == 2
    assert (api[0]["type"], api[0]["name"]) == ("function", "echo")
    assert api[1] == {"type": "image_generation", "size": "1024x1024"}

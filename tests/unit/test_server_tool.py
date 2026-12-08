"""Strict-flag serialization cases from upstream `tests/unit/server-tool.test.ts` (#99).

The server-tool `id` / tool-set cases in that file belong to the tool-set
feature, which this port has not taken yet (see `upstreamer-changelog.md`).
"""

from __future__ import annotations

from pydantic import BaseModel

from openrouter_agent import server_tool, tool
from openrouter_agent.tool_executor import convert_tools_to_api_format


class Msg(BaseModel):
    msg: str


def test_serializes_strict_true_from_the_tool_definition() -> None:
    strict_tool = tool(name="echo", input_schema=Msg, strict=True, execute=lambda p, _c: p.msg)

    api = convert_tools_to_api_format([strict_tool])

    assert api[0]["type"] == "function"
    assert api[0]["name"] == "echo"
    assert api[0]["strict"] is True


def test_serializes_strict_false_as_false_instead_of_dropping_it() -> None:
    non_strict = tool(name="echo", input_schema=Msg, strict=False, execute=lambda p, _c: p.msg)

    api = convert_tools_to_api_format([non_strict])

    assert api[0]["strict"] is False


def test_leaves_strict_unset_when_not_declared() -> None:
    # Upstream sends `strict: null`; this port omits the key, which the
    # Responses API treats identically (provider default).
    plain = tool(name="echo", input_schema=Msg, execute=lambda p, _c: p.msg)

    api = convert_tools_to_api_format([plain])

    assert "strict" not in api[0]


def test_strict_applies_to_generator_manual_and_hitl_tools() -> None:
    async def generate(params: Msg, _ctx: object):
        yield {"msg": params.msg}

    shapes = [
        tool(name="gen", input_schema=Msg, event_schema=dict, output_schema=Msg, strict=True, execute=generate),
        tool(name="manual", input_schema=Msg, strict=True, execute=False),
        tool(name="hitl", input_schema=Msg, output_schema=Msg, strict=True, on_tool_called=lambda p, _c: None),
    ]

    api = convert_tools_to_api_format(shapes)

    assert [entry["strict"] for entry in api] == [True, True, True]


def test_mixes_client_and_server_tools_in_one_array() -> None:
    client_tool = tool(name="echo", input_schema=Msg, strict=True, execute=lambda p, _c: p.msg)
    search = server_tool({"type": "web_search_2025_08_26"})

    api = convert_tools_to_api_format([client_tool, search])

    assert [entry["type"] for entry in api] == ["function", "web_search_2025_08_26"]
    assert "strict" not in api[1]

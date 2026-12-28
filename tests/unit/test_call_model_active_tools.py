"""Port of upstream `tests/unit/call-model-active-tools.test.ts`."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from pydantic import BaseModel

from openrouter_agent import call_model, tool
from openrouter_agent.tool_set_types import TOOL_SET_SNAPSHOT, strip_tool_set_snapshot_metadata
from tests._fixtures import QueuedClient, text_response


class EmptyInput(BaseModel):
    pass


def make_tool(name: str) -> Dict[str, Any]:
    return tool(name=name, input_schema=EmptyInput, execute=lambda params, context: {"ok": True})


tool_a = make_tool("a")
tool_b = make_tool("b")


async def capture_request(fields: Mapping[Any, Any]) -> Dict[str, Any]:
    """Run `call_model` and return the single outbound request."""
    client = QueuedClient([text_response("r1", "done")])
    await call_model(client, {"model": "openai/gpt-4o-mini", "input": "hi", **fields}).get_text()
    assert len(client.requests) == 1
    return client.requests[0]


def tool_names(request: Mapping[str, Any]) -> List[str]:
    return [item["name"] for item in request["tools"]]


# callModel activeTools filter


async def test_sends_only_active_tools_when_active_tools_is_provided() -> None:
    request = await capture_request({"tools": [tool_a, tool_b], "active_tools": ["a"]})
    assert tool_names(request) == ["a"]
    assert "active_tools" not in request


async def test_silently_ignores_unknown_active_tools_names() -> None:
    request = await capture_request({"tools": [tool_a, tool_b], "active_tools": ["a", "missing"]})
    assert tool_names(request) == ["a"]


async def test_sends_all_tools_when_active_tools_is_omitted() -> None:
    assert tool_names(await capture_request({"tools": [tool_a, tool_b]})) == ["a", "b"]


async def test_does_not_advertise_the_task_helper_when_its_background_tool_is_filtered_out() -> None:
    background = make_tool("background")
    # Set directly so this does not depend on `tool()` accepting `lifecycle`.
    background["function"]["lifecycle"] = "background"
    request = await capture_request({"tools": [background, tool_a], "active_tools": ["a"]})
    assert tool_names(request) == ["a"]


async def test_omits_the_tools_key_when_tools_is_explicitly_empty() -> None:
    assert "tools" not in await capture_request({"tools": []})


async def test_omits_the_tools_key_when_active_tools_filters_out_every_tool() -> None:
    # Several providers reject `tools: []`, so the key itself must be absent.
    assert "tools" not in await capture_request({"tools": [tool_a, tool_b], "active_tools": ["missing"]})


# callModel strips tool-set snapshot metadata


async def test_never_sends_snapshot_metadata_when_a_whole_snapshot_is_spread_in() -> None:
    request = await capture_request(
        {
            "tools": [tool_a],
            "active_tools": ["a"],
            "enabled": ["a"],
            "disabled": [],
            "status_by_tool": {"a": "enabled"},
            "call_model": {"tools": [tool_a], "active_tools": ["a"]},
            TOOL_SET_SNAPSHOT: True,
        }
    )
    assert not {"enabled", "disabled", "status_by_tool", "call_model"} & set(request)
    assert TOOL_SET_SNAPSHOT not in request
    assert tool_names(request) == ["a"]


def test_preserves_identically_named_fields_when_the_request_is_not_a_snapshot() -> None:
    request = {
        "enabled": True,
        "disabled": False,
        "status_by_tool": {"a": "request-value"},
        "call_model": "request-value",
    }
    strip_tool_set_snapshot_metadata(request)
    assert request == {
        "enabled": True,
        "disabled": False,
        "status_by_tool": {"a": "request-value"},
        "call_model": "request-value",
    }


async def test_still_sends_the_documented_tools_and_active_tools_pattern() -> None:
    assert tool_names(await capture_request({"tools": [tool_a], "active_tools": ["a"]})) == ["a"]

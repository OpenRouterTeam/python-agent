"""Port of the `activeTools` cases in upstream `tests/unit/call-model-active-tools.test.ts`.

The tool-set snapshot-stripping cases in that file belong to the tool-set
feature, which this port has not taken yet.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from openrouter_agent import call_model, server_tool, tool
from tests._fixtures import QueuedClient, text_response, tool_call_response


def _tools(executed: List[str]) -> List[Dict[str, Any]]:
    def make(name: str) -> Dict[str, Any]:
        def run(_params: Any, _ctx: Any) -> Any:
            executed.append(name)
            return {"ok": True}

        return tool(name=name, input_schema=dict, execute=run)

    return [make("a"), make("b")]


async def _outbound(tools: List[Dict[str, Any]], active_tools: Optional[List[str]] = None) -> Dict[str, Any]:
    client = QueuedClient([text_response("r1", "hi")])
    request: Dict[str, Any] = {"model": "openai/gpt-4o-mini", "input": "hi", "tools": tools}
    if active_tools is not None:
        request["active_tools"] = active_tools
    await call_model(client, request).get_text()
    assert len(client.requests) == 1
    return client.requests[0]


def _names(request: Dict[str, Any]) -> List[str]:
    return [entry.get("name", entry.get("type")) for entry in request["tools"]]


async def test_sends_only_active_tools_when_active_tools_is_provided() -> None:
    request = await _outbound(_tools([]), ["a"])

    assert _names(request) == ["a"]
    assert "active_tools" not in request


async def test_silently_ignores_unknown_active_tools_names() -> None:
    assert _names(await _outbound(_tools([]), ["a", "missing"])) == ["a"]


async def test_sends_all_tools_when_active_tools_is_omitted() -> None:
    assert _names(await _outbound(_tools([]))) == ["a", "b"]


async def test_keeps_server_tools_regardless_of_active_tools() -> None:
    search = server_tool({"type": "web_search_2025_08_26"})

    assert _names(await _outbound([*_tools([]), search], ["b"])) == ["b", "web_search_2025_08_26"]


async def test_omits_the_tools_key_when_tools_is_explicitly_empty() -> None:
    assert "tools" not in await _outbound([])


async def test_omits_the_tools_key_when_active_tools_filters_out_every_tool() -> None:
    assert "tools" not in await _outbound(_tools([]), ["missing"])


async def test_a_filtered_tool_is_not_executable_even_if_the_model_calls_it() -> None:
    executed: List[str] = []
    client = QueuedClient([tool_call_response("r1", "b", call_id="call_b"), text_response("r2", "done")])

    result = call_model(client, {"model": "m", "input": "hi", "tools": _tools(executed), "active_tools": ["a"]})
    await result.get_response()

    # `b` was filtered out before registration: the call is left unresolved
    # for the caller (awaiting client tools) rather than executed.
    assert executed == []
    assert len(client.requests) == 1
    assert [call.name for call in await result.get_tool_calls()] == ["b"]

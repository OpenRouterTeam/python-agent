"""`next_turn_params["tool_choice"]` through the real loop.

Ports `packages/agent/tests/unit/next-turn-tool-choice-loop.test.ts`. Asserts the
DISPATCHED request: the follow-up re-derives its tool choice from the caller's value, so a
correctly computed parameter can still be dropped before dispatch.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest
from pydantic import BaseModel
from typing_extensions import Literal

from openrouter_agent import HookEntry, call_model, tool
from tests._fixtures import QueuedClient, text_response, tool_call_response


class Search(BaseModel):
    pattern: str


class NewsOnly(BaseModel):
    pattern: Literal["news"]


def allowed(*names: str) -> Dict[str, Any]:
    return {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": name} for name in names]}


NARROW = allowed("tool_search")
WIDENED = allowed("tool_search", "get_weather")


class SearchTool:
    """A `tool_search` that records its executions and widens the next turn's choice."""

    def __init__(self, *, schema: Any = Search, error: Any = None, widens: bool = True) -> None:
        self.runs: List[Any] = []
        self.widenings: List[Any] = []

        def execute(params: Any, _ctx: Any) -> Dict[str, Any]:
            self.runs.append(params)
            if error is not None:
                raise error
            return {"found": ["get_weather"]}

        def widen(params: Any, _ctx: Any) -> Dict[str, Any]:
            self.widenings.append(params)
            return WIDENED

        options: Dict[str, Any] = {"next_turn_params": {"tool_choice": widen}} if widens else {}
        self.definition = tool(name="tool_search", input_schema=schema, execute=execute, **options)


async def run(search: Any, **options: Any) -> List[Dict[str, Any]]:
    """The requests of a run whose first response calls `tool_search`."""
    client = QueuedClient(
        [tool_call_response("r1", "tool_search", arguments='{"pattern":"weather"}'), text_response("r2", "done")]
    )
    weather = tool(name="get_weather", input_schema=dict, execute=lambda _params, _ctx: {"ok": True})
    request = {"model": "m", "input": "hi", "tools": [search, weather], "tool_choice": NARROW, **options}
    assert await call_model(client, request).get_text() == "done"
    return client.requests


def choices(requests: List[Dict[str, Any]]) -> List[Any]:
    return [request["tool_choice"] for request in requests]


async def test_reaches_the_follow_up_and_leaves_tools_untouched() -> None:
    requests = await run(SearchTool().definition)
    assert choices(requests) == [NARROW, WIDENED]
    # A changed tools array would lose the provider's prompt cache.
    assert [t["name"] for t in requests[0]["tools"]] == ["tool_search", "get_weather"]
    assert requests[1]["tools"] == requests[0]["tools"]


async def test_the_choice_is_undisturbed_when_no_tool_computes_one() -> None:
    assert choices(await run(SearchTool(widens=False).definition)) == [NARROW, NARROW]


async def test_a_pre_tool_use_block_does_not_widen() -> None:
    search = SearchTool()
    block = HookEntry(matcher="tool_search", handler=lambda _payload, _ctx: {"block": "blocked by policy"})
    assert choices(await run(search.definition, hooks={"PreToolUse": [block]})) == [NARROW, NARROW]
    assert search.runs == []
    assert search.widenings == []


@pytest.mark.parametrize(
    ("options", "run_count"),
    [
        pytest.param({"schema": NewsOnly}, 0, id="arguments-fail-input-schema"),
        pytest.param({"error": RuntimeError("search backend unavailable")}, 1, id="execute-raises"),
    ],
)
async def test_a_failed_call_does_not_widen(options: Dict[str, Any], run_count: int) -> None:
    search = SearchTool(**options)
    assert choices(await run(search.definition)) == [NARROW, NARROW]
    assert len(search.runs) == run_count
    assert search.widenings == []


async def test_receives_the_hook_mutated_input_the_tool_ran_on() -> None:
    seen: List[str] = []

    def widen(params: Any, _ctx: Any) -> Dict[str, Any]:
        seen.append(params["pattern"])
        return allowed("tool_search", params["pattern"])

    search = tool(
        name="tool_search",
        input_schema=Search,
        execute=lambda _params, _ctx: {"ok": True},
        next_turn_params={"tool_choice": widen},
    )
    mutate = HookEntry(
        matcher="tool_search", handler=lambda _payload, _ctx: {"mutated_input": {"pattern": "get_weather"}}
    )
    assert choices(await run(search, hooks={"PreToolUse": [mutate]})) == [NARROW, WIDENED]
    assert seen == ["get_weather"]

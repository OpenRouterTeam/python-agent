"""Port of upstream `tests/unit/next-turn-tool-choice-loop.test.ts` (#114, #153).

A tool's `next_turn_params["tool_choice"]` reaches the dispatched follow-up
request (so a tool-search tool can widen an `allowed_tools` choice while the
`tools` array stays byte-identical for the prompt cache), and only for calls
whose tool body ran and succeeded.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, tool
from tests._fixtures import QueuedClient, text_response, tool_call_response

WIDENED = ["tool_search", "get_weather"]


def _allowed(names: List[str]) -> Dict[str, Any]:
    return {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": n} for n in names]}


class SearchInput(BaseModel):
    pattern: str


def _get_weather() -> Dict[str, Any]:
    return tool(name="get_weather", input_schema=dict, execute=lambda _p, _c: {"ok": True})


async def _run(search: Dict[str, Any], hooks: Optional[HooksManager] = None) -> QueuedClient:
    client = QueuedClient(
        [
            tool_call_response("r1", "tool_search", call_id="call_1", arguments='{"pattern":"weather"}'),
            text_response("r2", "done"),
        ]
    )
    request: Dict[str, Any] = {
        "model": "test-model",
        "input": "hi",
        "tools": [search, _get_weather()],
        "tool_choice": _allowed(["tool_search"]),
    }
    if hooks is not None:
        request["hooks"] = hooks
    await call_model(client, request).get_text()
    return client


def _choices(client: QueuedClient) -> List[Any]:
    return [request.get("tool_choice") for request in client.requests]


def _search_tool(calls: List[Any], execute: Any = None, input_schema: Any = SearchInput) -> Dict[str, Any]:
    def next_choice(params: Any, _context: Any) -> Any:
        calls.append(params)
        return _allowed(WIDENED)

    return tool(
        name="tool_search",
        input_schema=input_schema,
        execute=execute or (lambda _p, _c: {"found": WIDENED}),
        next_turn_params={"tool_choice": next_choice},
    )


async def test_reaches_the_dispatched_follow_up_request() -> None:
    calls: List[Any] = []
    client = await _run(_search_tool(calls))

    assert len(client.requests) == 2
    assert _choices(client) == [_allowed(["tool_search"]), _allowed(WIDENED)]
    assert len(calls) == 1


async def test_leaves_the_tools_array_untouched_while_the_choice_widens() -> None:
    client = await _run(_search_tool([]))

    names = [[t["name"] for t in request["tools"]] for request in client.requests]
    assert names[1] == names[0] == ["tool_search", "get_weather"]
    assert client.requests[1]["tools"] == client.requests[0]["tools"]


async def test_does_not_disturb_tool_choice_when_no_tool_computes_one() -> None:
    plain = tool(name="tool_search", input_schema=SearchInput, execute=lambda _p, _c: {"ok": True})
    client = await _run(plain)

    assert _choices(client) == [_allowed(["tool_search"]), _allowed(["tool_search"])]


async def test_next_turn_function_sees_the_current_tool_choice() -> None:
    seen: List[Any] = []

    def append_names(_params: Any, context: Any) -> Any:
        seen.append(context["tool_choice"])
        current = [entry["name"] for entry in context["tool_choice"]["tools"]]
        return _allowed([*current, "get_weather"])

    search = tool(
        name="tool_search",
        input_schema=SearchInput,
        execute=lambda _p, _c: {"found": []},
        next_turn_params={"tool_choice": append_names},
    )
    client = await _run(search)

    assert seen == [_allowed(["tool_search"])]
    assert _choices(client)[1] == _allowed(WIDENED)


async def test_does_not_widen_tool_choice_when_pre_tool_use_blocks_the_call() -> None:
    calls: List[Any] = []
    executed: List[Any] = []
    hooks = HooksManager()
    hooks.on(
        HookName.PreToolUse.value,
        HookEntry(handler=lambda _payload, _ctx: {"block": "blocked by policy"}, matcher="tool_search"),
    )

    client = await _run(_search_tool(calls, execute=lambda p, _c: executed.append(p)), hooks)

    assert executed == []
    assert calls == []
    assert _choices(client)[1] == _allowed(["tool_search"])


async def test_does_not_widen_tool_choice_when_the_arguments_fail_input_schema() -> None:
    class NewsOnly(BaseModel):
        pattern: int

    calls: List[Any] = []
    executed: List[Any] = []
    client = await _run(_search_tool(calls, execute=lambda p, _c: executed.append(p), input_schema=NewsOnly))

    assert executed == []
    assert calls == []
    assert _choices(client)[1] == _allowed(["tool_search"])


async def test_does_not_widen_tool_choice_when_execute_raises() -> None:
    def fail(_params: Any, _context: Any) -> Any:
        raise RuntimeError("search backend unavailable")

    calls: List[Any] = []
    client = await _run(_search_tool(calls, execute=fail))

    assert calls == []
    assert _choices(client)[1] == _allowed(["tool_search"])


async def test_passes_the_pre_tool_use_mutated_input_that_the_tool_ran_on() -> None:
    seen: List[Any] = []

    def next_choice(params: Any, _context: Any) -> Any:
        seen.append(params)
        return _allowed(["tool_search", params.pattern if hasattr(params, "pattern") else params["pattern"]])

    search = tool(
        name="tool_search",
        input_schema=SearchInput,
        execute=lambda p, _c: {"found": [p.pattern]},
        next_turn_params={"tool_choice": next_choice},
    )
    hooks = HooksManager()
    hooks.on(
        HookName.PreToolUse.value,
        HookEntry(handler=lambda _payload, _ctx: {"mutated_input": {"pattern": "get_weather"}}, matcher="tool_search"),
    )

    client = await _run(search, hooks)

    assert len(seen) == 1
    assert _choices(client)[1] == _allowed(WIDENED)

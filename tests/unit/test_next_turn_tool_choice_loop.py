"""Port of upstream tests/unit/next-turn-tool-choice-loop.test.ts (#114, #153).

`next_turn_params.tool_choice` driven through the real `call_model` loop and
asserted against the DISPATCHED request: a tool-search tool keeps every tool
declared up front and widens an `allowed_tools` choice as it discovers what the
model needs, leaving `tools` byte-identical so the prompt-cache prefix holds.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from openrouter_agent import HookEntry, call_model, tool
from tests._fixtures import QueuedClient, text_response, tool_call_response


def _allowed(names: List[str]) -> Dict[str, Any]:
    return {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": n} for n in names]}


class SearchInput(BaseModel):
    pattern: str


_WIDENED = ["tool_search", "get_weather"]

_get_weather = tool(name="get_weather", input_schema=dict, execute=lambda _p, _c: {"ok": True})


def _client() -> QueuedClient:
    return QueuedClient(
        [
            tool_call_response("resp_tool", "tool_search", call_id="call_1", arguments='{"pattern":"weather"}'),
            text_response("resp_text", "done"),
        ]
    )


def _recording_widener(computed: List[Any]) -> Any:
    def widen(params: Any, _ctx: Any) -> Dict[str, Any]:
        computed.append(params)
        return _allowed(_WIDENED)

    return widen


def _choices(client: QueuedClient) -> List[Any]:
    return [request.get("tool_choice") for request in client.requests]


async def _run(search_tool: Any, client: QueuedClient, hooks: Optional[Dict[str, Any]] = None) -> List[Any]:
    request: Dict[str, Any] = {
        "model": "test-model",
        "input": "hi",
        "tools": [search_tool, _get_weather],
        "tool_choice": _allowed(["tool_search"]),
    }
    if hooks is not None:
        request["hooks"] = hooks
    await call_model(client, request).get_text()
    return _choices(client)


class TestNextTurnToolChoiceThroughTheLoop:
    async def test_reaches_the_dispatched_followup_request(self) -> None:
        client = _client()
        search = tool(
            name="tool_search",
            input_schema=SearchInput,
            execute=lambda _p, _c: {"found": _WIDENED},
            next_turn_params={"tool_choice": lambda _params, _ctx: _allowed(_WIDENED)},
        )

        choices = await _run(search, client)

        assert choices == [_allowed(["tool_search"]), _allowed(_WIDENED)]

    async def test_leaves_the_tools_array_untouched_while_the_choice_widens(self) -> None:
        client = _client()
        search = tool(
            name="tool_search",
            input_schema=SearchInput,
            execute=lambda _p, _c: {"found": _WIDENED},
            next_turn_params={"tool_choice": lambda _params, _ctx: _allowed(_WIDENED)},
        )

        await _run(search, client)

        assert len(client.requests) == 2
        tool_names = [[entry["name"] for entry in request["tools"]] for request in client.requests]
        assert tool_names[0] == ["tool_search", "get_weather"]
        assert tool_names[1] == tool_names[0]
        assert client.requests[1]["tools"] == client.requests[0]["tools"]

    async def test_does_not_disturb_tool_choice_when_no_tool_computes_one(self) -> None:
        client = _client()
        plain = tool(name="tool_search", input_schema=SearchInput, execute=lambda _p, _c: {"ok": True})

        choices = await _run(plain, client)

        assert choices == [_allowed(["tool_search"]), _allowed(["tool_search"])]

    async def test_context_exposes_the_current_tool_choice(self) -> None:
        client = _client()
        seen: List[Any] = []

        def compute(_params: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
            seen.append(ctx.get("tool_choice"))
            return _allowed(_WIDENED)

        search = tool(
            name="tool_search",
            input_schema=SearchInput,
            execute=lambda _p, _c: {"found": _WIDENED},
            next_turn_params={"tool_choice": compute},
        )

        await _run(search, client)

        assert seen == [_allowed(["tool_search"])]


class TestNextTurnParamsOnlyForSucceededCalls:
    async def test_does_not_widen_when_pre_tool_use_blocks_the_call(self) -> None:
        executed: List[Any] = []
        computed: List[Any] = []
        client = _client()
        search = tool(
            name="tool_search",
            input_schema=SearchInput,
            execute=lambda p, _c: executed.append(p),
            next_turn_params={"tool_choice": _recording_widener(computed)},
        )

        choices = await _run(
            search,
            client,
            hooks={
                "PreToolUse": [HookEntry(matcher="tool_search", handler=lambda _p, _c: {"block": "blocked by policy"})]
            },
        )

        assert executed == []
        assert computed == []
        assert choices == [_allowed(["tool_search"]), _allowed(["tool_search"])]

    async def test_does_not_widen_when_the_arguments_fail_input_schema(self) -> None:
        class NewsOnly(BaseModel):
            pattern: int

        executed: List[Any] = []
        computed: List[Any] = []
        client = _client()
        search = tool(
            name="tool_search",
            input_schema=NewsOnly,
            execute=lambda p, _c: executed.append(p),
            next_turn_params={"tool_choice": _recording_widener(computed)},
        )

        choices = await _run(search, client)

        assert executed == []
        assert computed == []
        assert choices == [_allowed(["tool_search"]), _allowed(["tool_search"])]

    async def test_does_not_widen_when_execute_raises(self) -> None:
        computed: List[Any] = []

        def fail(_p: Any, _c: Any) -> Any:
            raise RuntimeError("search backend unavailable")

        client = _client()
        search = tool(
            name="tool_search",
            input_schema=SearchInput,
            execute=fail,
            next_turn_params={"tool_choice": _recording_widener(computed)},
        )

        choices = await _run(search, client)

        assert computed == []
        assert choices == [_allowed(["tool_search"]), _allowed(["tool_search"])]

    async def test_passes_the_pre_tool_use_mutated_input_that_the_tool_ran_on(self) -> None:
        ran_on: List[str] = []
        client = _client()

        def execute(params: SearchInput, _ctx: Any) -> Dict[str, Any]:
            ran_on.append(params.pattern)
            return {"found": [params.pattern]}

        search = tool(
            name="tool_search",
            input_schema=SearchInput,
            execute=execute,
            next_turn_params={"tool_choice": lambda params, _c: _allowed(["tool_search", params["pattern"]])},
        )

        choices = await _run(
            search,
            client,
            hooks={
                "PreToolUse": [
                    HookEntry(
                        matcher="tool_search",
                        handler=lambda _p, _c: {"mutated_input": {"pattern": "get_weather"}},
                    )
                ]
            },
        )

        assert ran_on == ["get_weather"]
        assert choices == [_allowed(["tool_search"]), _allowed(["tool_search", "get_weather"])]

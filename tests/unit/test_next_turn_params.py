"""Ports of upstream `tests/unit/next-turn-params.test.ts` and `src/lib/next-turn-params.test.ts`."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from openrouter_agent import server_tool, tool
from openrouter_agent.next_turn_params import (
    apply_next_turn_params_to_request,
    build_next_turn_params_context,
    execute_next_turn_params_functions,
)
from openrouter_agent.tool_types import ParsedToolCall


class SearchInput(BaseModel):
    depth: int


def _request(**overrides: Any) -> Dict[str, Any]:
    return {"model": "openai/gpt-4", "input": [{"role": "user", "content": "hello"}], **overrides}


def _call(name: str, arguments: Any = None) -> ParsedToolCall:
    return ParsedToolCall(id=f"call_{name}", name=name, arguments={} if arguments is None else arguments)


def _tool(name: str, next_turn_params: Any = None, input_schema: Any = dict) -> Dict[str, Any]:
    return tool(
        name=name, input_schema=input_schema, execute=lambda params, ctx: "done", next_turn_params=next_turn_params
    )


# -- build_next_turn_params_context -------------------------------------------------


@pytest.mark.parametrize(
    "spelled",
    [
        {"max_output_tokens": 500, "top_p": 0.9, "top_k": 40, "tool_choice": "required"},
        {"maxOutputTokens": 500, "topP": 0.9, "topK": 40, "toolChoice": "required"},
    ],
)
def test_context_extracts_all_fields_from_a_populated_request(spelled: Dict[str, Any]) -> None:
    request = _request(models=["openai/gpt-4", "anthropic/claude"], temperature=0.7, instructions="Be terse", **spelled)
    assert build_next_turn_params_context(request) == {
        "input": request["input"],
        "tool_choice": "required",
        "model": "openai/gpt-4",
        "models": ["openai/gpt-4", "anthropic/claude"],
        "temperature": 0.7,
        "max_output_tokens": 500,
        "top_p": 0.9,
        "top_k": 40,
        "instructions": "Be terse",
    }


def test_context_applies_defaults_for_missing_fields() -> None:
    assert build_next_turn_params_context({}) == {
        "input": [],
        "tool_choice": None,
        "model": "",
        "models": [],
        "temperature": None,
        "max_output_tokens": None,
        "top_p": None,
        "top_k": None,
        "instructions": None,
    }


# -- execute_next_turn_params_functions ---------------------------------------------


async def test_returns_empty_when_no_tools_have_next_turn_params() -> None:
    assert await execute_next_turn_params_functions([_call("plain")], [_tool("plain")], _request()) == {}


async def test_computes_parameters_from_arguments_and_context() -> None:
    search = _tool(
        "search",
        {
            "temperature": lambda params, ctx: 0.1 if params["depth"] > 3 else 0.9,
            "instructions": lambda params, ctx: f"{ctx['instructions'] or ''} depth={params['depth']}",
        },
        input_schema=SearchInput,
    )
    result = await execute_next_turn_params_functions(
        [_call("search", {"depth": 5})], [search], _request(instructions="Base.")
    )
    assert result == {"temperature": 0.1, "instructions": "Base. depth=5"}


async def test_later_tools_see_modifications_in_tools_order_not_call_order() -> None:
    first = _tool("first", {"temperature": lambda params, ctx: 0.5})
    second = _tool("second", {"temperature": lambda params, ctx: ctx["temperature"] + 0.3})
    # Calls are reversed on purpose: upstream composes in `tools` order.
    result = await execute_next_turn_params_functions(
        [_call("second"), _call("first")], [first, second], _request(temperature=0.7)
    )
    assert result == {"temperature": pytest.approx(0.8)}


async def test_awaits_async_functions() -> None:
    async def model(_params: Any, _ctx: Any) -> str:
        return "openai/gpt-5"

    result = await execute_next_turn_params_functions([_call("t")], [_tool("t", {"model": model})], _request())
    assert result == {"model": "openai/gpt-5"}


async def test_runs_once_per_call_when_called_multiple_times() -> None:
    invocations: List[int] = []

    def count(_params: Any, _ctx: Any) -> int:
        invocations.append(1)
        return len(invocations)

    result = await execute_next_turn_params_functions(
        [_call("counter"), _call("counter")], [_tool("counter", {"max_output_tokens": count})], _request()
    )
    assert len(invocations) == 2
    assert result == {"max_output_tokens": 2}


async def test_ignores_tools_that_were_not_called() -> None:
    tools = [
        _tool("called", {"temperature": lambda params, ctx: 0.1}),
        _tool("uncalled", {"temperature": lambda params, ctx: 0.9}),
    ]
    assert await execute_next_turn_params_functions([_call("called")], tools, _request()) == {"temperature": 0.1}


async def test_skips_server_tools() -> None:
    server = {
        **server_tool({"type": "web_search_2025_08_26"}),
        "function": {"name": "server_search", "next_turn_params": {"temperature": lambda params, ctx: 0.0}},
    }
    result = await execute_next_turn_params_functions([_call("server_search")], [server], _request(temperature=0.7))
    assert result == {}


@pytest.mark.parametrize(("arguments", "kind"), [(["not", "an", "object"], "array"), ("a-string", "string")])
async def test_raises_when_arguments_are_not_an_object(arguments: Any, kind: str) -> None:
    strict = _tool("strict", {"temperature": lambda params, ctx: 0.5})
    with pytest.raises(ValueError, match=f"Tool call arguments for strict must be an object, got {kind}"):
        await execute_next_turn_params_functions([_call("strict", arguments)], [strict], _request())


async def test_warns_and_skips_invalid_keys() -> None:
    odd = _tool("odd", {"bogus_key": lambda params, ctx: 42, "temperature": lambda params, ctx: 0.3})
    with pytest.warns(UserWarning, match='Invalid next_turn_params key "bogus_key" in tool "odd"'):
        result = await execute_next_turn_params_functions([_call("odd")], [odd], _request())
    assert result == {"temperature": 0.3}


async def test_ignores_non_function_values() -> None:
    weird = _tool("weird", {"temperature": 0.5})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert await execute_next_turn_params_functions([_call("weird")], [weird], _request()) == {}


@pytest.mark.parametrize("key", ["tool_choice", "toolChoice"])
async def test_tool_choice_is_readable_and_settable_under_either_spelling(key: str) -> None:
    def widen(_params: Any, ctx: Any) -> Dict[str, Any]:
        return {**ctx["tool_choice"], "tools": [*ctx["tool_choice"]["tools"], {"type": "function", "name": "weather"}]}

    current = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "tool_search"}]}
    result = await execute_next_turn_params_functions(
        [_call("tool_search")], [_tool("tool_search", {key: widen})], _request(**{key: current})
    )
    assert result == {
        "tool_choice": {
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "function", "name": "tool_search"}, {"type": "function", "name": "weather"}],
        }
    }


# -- apply_next_turn_params_to_request ----------------------------------------------


def test_apply_passes_non_null_values_through() -> None:
    params = {"temperature": 0.5, "max_output_tokens": 1000, "instructions": "Be helpful"}
    assert apply_next_turn_params_to_request(_request(), params) == {**_request(), **params}


def test_apply_unsets_none_values() -> None:
    result = apply_next_turn_params_to_request(
        _request(temperature=0.7), {"temperature": None, "max_output_tokens": None, "instructions": None}
    )
    # Upstream sets these to `undefined`, which never reaches the wire; here the keys are removed.
    assert result == _request()


def test_apply_preserves_fields_that_were_not_computed() -> None:
    request = _request(model="anthropic/claude-3", temperature=0.9)
    assert apply_next_turn_params_to_request(request, {"max_output_tokens": 500}) == {
        **request,
        "max_output_tokens": 500,
    }
    assert apply_next_turn_params_to_request(request, {}) == request


def test_apply_handles_mixed_values_without_mutating_the_request() -> None:
    request = _request(temperature=0.7, top_p=0.9)
    result = apply_next_turn_params_to_request(
        request, {"temperature": None, "top_p": 0.5, "max_output_tokens": None, "instructions": "Updated"}
    )
    assert result == _request(top_p=0.5, instructions="Updated")
    assert request == _request(temperature=0.7, top_p=0.9)


def test_apply_preserves_zero_and_empty_string() -> None:
    params = {"temperature": 0, "max_output_tokens": 0, "instructions": ""}
    assert apply_next_turn_params_to_request(_request(), params) == {**_request(), **params}


def test_apply_replaces_the_camel_case_spelling_instead_of_duplicating_it() -> None:
    result = apply_next_turn_params_to_request(_request(maxOutputTokens=10, topP=0.1), {"maxOutputTokens": 20})
    assert result == _request(max_output_tokens=20, topP=0.1)


def _allowed(*names: str) -> Dict[str, Any]:
    return {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": n} for n in names]}


def test_apply_widens_allowed_tools_and_leaves_the_tools_array_untouched() -> None:
    tools = [{"type": "function", "name": "tool_search"}, {"type": "function", "name": "get_weather"}]
    request = _request(tools=tools, toolChoice=_allowed("tool_search"))
    result = apply_next_turn_params_to_request(request, {"tool_choice": _allowed("tool_search", "get_weather")})

    assert result == _request(tools=tools, tool_choice=_allowed("tool_search", "get_weather"))
    # Same object: rewriting `tools` would invalidate the provider's prompt-cache prefix.
    assert result["tools"] is tools


def test_apply_leaves_tool_choice_alone_when_no_tool_computed_one() -> None:
    request = _request(tool_choice=_allowed("tool_search"))
    assert apply_next_turn_params_to_request(request, {"temperature": 0.2}) == {**request, "temperature": 0.2}

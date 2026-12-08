"""Port of upstream `tests/unit/next-turn-params.test.ts` (added with #114)."""

from __future__ import annotations

import warnings
from typing import Any, Dict

import pytest

from openrouter_agent import server_tool, tool
from openrouter_agent.next_turn_params import build_next_turn_params_context, execute_next_turn_params_functions
from openrouter_agent.tool_types import ParsedToolCall


def _request(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {"model": "openai/gpt-4", "input": [{"role": "user", "content": "hi"}]}
    base.update(overrides)
    return base


def _call(name: str, arguments: Any, call_id: str = "call_1") -> ParsedToolCall:
    return ParsedToolCall(id=call_id, name=name, arguments=arguments)


def _noop(_params: Any, _ctx: Any) -> str:
    return "done"


def test_extracts_all_fields_from_a_fully_populated_request() -> None:
    choice = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "a"}]}
    request = _request(
        models=["openai/gpt-4", "anthropic/claude"],
        temperature=0.7,
        max_output_tokens=500,
        top_p=0.9,
        top_k=40,
        instructions="Be terse",
        tool_choice=choice,
    )

    assert build_next_turn_params_context(request) == {
        "input": request["input"],
        "tool_choice": choice,
        "model": "openai/gpt-4",
        "models": ["openai/gpt-4", "anthropic/claude"],
        "temperature": 0.7,
        "max_output_tokens": 500,
        "top_p": 0.9,
        "top_k": 40,
        "instructions": "Be terse",
    }


def test_applies_defaults_for_missing_fields() -> None:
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


async def test_returns_an_empty_dict_when_no_tools_have_next_turn_params() -> None:
    plain = tool(name="plain", input_schema=dict, execute=_noop)

    assert await execute_next_turn_params_functions([_call("plain", {})], [plain], _request()) == {}


async def test_computes_parameters_from_arguments_and_context() -> None:
    seen: Dict[str, Any] = {}

    def instructions(params: Any, context: Any) -> str:
        seen["model"] = context["model"]
        return f"Focus on {params['topic']}"

    focus = tool(name="focus", input_schema=dict, execute=_noop, next_turn_params={"instructions": instructions})

    result = await execute_next_turn_params_functions([_call("focus", {"topic": "cats"})], [focus], _request())

    assert result == {"instructions": "Focus on cats"}
    assert seen == {"model": "openai/gpt-4"}


async def test_composes_later_tools_see_modifications_made_by_earlier_tools() -> None:
    first = tool(
        name="first", input_schema=dict, execute=_noop, next_turn_params={"model": lambda _p, _c: "openai/gpt-5"}
    )
    second = tool(
        name="second",
        input_schema=dict,
        execute=_noop,
        next_turn_params={"model": lambda _p, context: f"{context['model']}-mini"},
    )

    result = await execute_next_turn_params_functions(
        [_call("second", {}, "c2"), _call("first", {}, "c1")], [first, second], _request()
    )

    # `tools` order, not call order, decides composition.
    assert result == {"model": "openai/gpt-5-mini"}


async def test_awaits_async_functions() -> None:
    async def model(_params: Any, _context: Any) -> str:
        return "openai/gpt-5"

    async_tool = tool(name="async_tool", input_schema=dict, execute=_noop, next_turn_params={"model": model})

    result = await execute_next_turn_params_functions([_call("async_tool", {})], [async_tool], _request())

    assert result == {"model": "openai/gpt-5"}


async def test_runs_a_tool_once_per_call_when_it_was_called_multiple_times() -> None:
    invocations = {"count": 0}

    def bump(_params: Any, _context: Any) -> int:
        invocations["count"] += 1
        return invocations["count"]

    counter = tool(name="counter", input_schema=dict, execute=_noop, next_turn_params={"max_output_tokens": bump})

    result = await execute_next_turn_params_functions(
        [_call("counter", {}, "c1"), _call("counter", {}, "c2")], [counter], _request()
    )

    assert invocations["count"] == 2
    assert result == {"max_output_tokens": 2}


async def test_ignores_tools_that_were_not_called_and_server_tools() -> None:
    called = tool(name="called", input_schema=dict, execute=_noop, next_turn_params={"temperature": lambda _p, _c: 0.1})
    uncalled = tool(
        name="uncalled", input_schema=dict, execute=_noop, next_turn_params={"temperature": lambda _p, _c: 0.9}
    )
    search = server_tool({"type": "web_search_2025_08_26"})

    result = await execute_next_turn_params_functions(
        [_call("called", {}), _call("web_search_2025_08_26", {}, "c2")], [search, called, uncalled], _request()
    )

    assert result == {"temperature": 0.1}


async def test_raises_a_descriptive_error_when_arguments_are_not_an_object() -> None:
    strict = tool(name="strict", input_schema=dict, execute=_noop, next_turn_params={"temperature": lambda _p, _c: 0.5})

    with pytest.raises(TypeError, match="Tool call arguments for strict must be an object, got array"):
        await execute_next_turn_params_functions([_call("strict", ["not", "an", "object"])], [strict], _request())
    with pytest.raises(TypeError, match="Tool call arguments for strict must be an object, got string"):
        await execute_next_turn_params_functions([_call("strict", "a-string")], [strict], _request())


async def test_warns_and_skips_invalid_keys() -> None:
    odd = tool(
        name="odd",
        input_schema=dict,
        execute=_noop,
        next_turn_params={"bogus_key": lambda _p, _c: 42, "temperature": lambda _p, _c: 0.3},
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = await execute_next_turn_params_functions([_call("odd", {})], [odd], _request())

    assert result == {"temperature": 0.3}
    assert [str(w.message).split(".")[0] for w in caught] == ['Invalid next_turn_params key "bogus_key" in tool "odd"']


async def test_ignores_non_function_values() -> None:
    weird = tool(name="weird", input_schema=dict, execute=_noop, next_turn_params={"temperature": 0.5})

    assert await execute_next_turn_params_functions([_call("weird", {})], [weird], _request()) == {}


async def test_accepts_upstream_camel_case_keys_as_aliases() -> None:
    aliased = tool(
        name="aliased",
        input_schema=dict,
        execute=_noop,
        next_turn_params={"toolChoice": lambda _p, _c: "auto", "maxOutputTokens": lambda _p, _c: 64},
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = await execute_next_turn_params_functions([_call("aliased", {})], [aliased], _request())

    assert result == {"tool_choice": "auto", "max_output_tokens": 64}

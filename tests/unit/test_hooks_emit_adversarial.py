"""Port of upstream `hooks-emit-adversarial.test.ts`.

Not applicable to Python: sparse-array holes, `__proto__` pollution, and thrown
non-Error values (Python can only raise exceptions).
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from openrouter_agent import HookEntry
from openrouter_agent.hooks_emit import execute_handler_chain
from openrouter_agent.hooks_types import AsyncOutput, EmitResult, LifecycleHookContext


def make_context() -> LifecycleHookContext:
    return LifecycleHookContext(cancel_event=asyncio.Event(), hook_name="Test", session_id="test-session")


async def run_chain(entries: List[HookEntry], payload: Dict[str, Any], hook_name: str = "Test", **options: Any) -> Any:
    options.setdefault("throw_on_handler_error", False)
    context = options.pop("context", None) or make_context()
    result: EmitResult = await execute_handler_chain(entries, payload, context, hook_name=hook_name, **options)
    return result


def returning(value: Any) -> HookEntry:
    return HookEntry(handler=lambda payload, ctx: value)


def recording(calls: List[Any]) -> HookEntry:
    return HookEntry(handler=lambda payload, ctx: calls.append(payload))


def raising(message: str) -> Any:
    def fail(*_args: Any) -> Any:
        raise RuntimeError(message)

    return fail


async def test_empty_entries_return_a_clean_result() -> None:
    result = await run_chain([], {"v": 1})
    assert result == EmitResult(results=[], pending=[], final_payload={"v": 1}, blocked=False, mutated=False)


# -- return values ----------------------------------------------------------------------


async def test_none_return_is_not_collected() -> None:
    assert (await run_chain([returning(None)], {})).results == []


async def test_primitive_results_are_collected_without_mutating() -> None:
    result = await run_chain([returning(42), returning(99)], {"tool_input": {"a": 1}}, "PreToolUse")
    assert result.results == [42, 99]
    assert result.final_payload == {"tool_input": {"a": 1}}


async def test_block_field_is_ignored_on_non_blocking_hooks() -> None:
    result = await run_chain([returning({"block": True})], {}, "PostToolUse")
    assert result.blocked is False
    assert result.results == [{"block": True}]


@pytest.mark.parametrize("block", [False, 0, ""])
async def test_falsy_block_does_not_short_circuit(block: Any) -> None:
    # An empty string is not a usable reason, so it is not a block either.
    second: List[Any] = []
    result = await run_chain([returning({"block": block}), recording(second)], {"tool_input": {}}, "PreToolUse")
    assert result.blocked is False
    assert len(second) == 1


# -- mutation piping --------------------------------------------------------------------


async def test_absent_mutated_input_keeps_the_existing_tool_input() -> None:
    entry = returning({"mutated_input": None})
    result = await run_chain([entry], {"tool_input": {"original": True}}, "PreToolUse")
    assert result.final_payload == {"tool_input": {"original": True}}
    assert result.mutated is False


async def test_mutated_prompt_pipes_through_user_prompt_submit() -> None:
    entries = [
        returning({"mutated_prompt": "rewritten-1"}),
        HookEntry(handler=lambda p, c: {"mutated_prompt": f"{p['prompt']}+appended"}),
    ]
    result = await run_chain(entries, {"prompt": "original"}, "UserPromptSubmit")
    assert result.final_payload == {"prompt": "rewritten-1+appended"}


# -- matchers and filters ---------------------------------------------------------------


@pytest.mark.parametrize("gate", ["filter", "matcher"])
async def test_throwing_gate_warns_and_skips_only_its_entry(gate: str) -> None:
    skipped: List[Any] = []
    later: List[Any] = []
    gates: Dict[str, Any] = {gate: raising(f"{gate} boom")}
    entries = [HookEntry(handler=recording(skipped).handler, **gates), recording(later)]
    with pytest.warns(UserWarning, match=f"Matcher/filter for handler 0 .*{gate} boom"):
        result = await run_chain(entries, {}, tool_name="Bash")
    assert result.blocked is False
    assert skipped == []
    assert len(later) == 1


async def test_throwing_filter_propagates_in_strict_mode() -> None:
    calls: List[Any] = []
    entry = HookEntry(handler=recording(calls).handler, filter=raising("filter fail"))
    with pytest.raises(RuntimeError, match="filter fail"):
        await run_chain([entry], {}, throw_on_handler_error=True)
    assert calls == []


async def test_mismatched_matcher_skips_the_filter_call() -> None:
    filtered: List[Any] = []

    def record_filter(payload: Any) -> bool:
        filtered.append(payload)
        return True

    entry = HookEntry(handler=lambda p, c: None, matcher="Bash", filter=record_filter)
    await run_chain([entry], {}, tool_name="ReadFile")
    assert filtered == []
    await run_chain([entry], {}, tool_name="Bash")
    assert len(filtered) == 1


async def test_matcher_without_a_tool_name_fails_closed() -> None:
    calls: List[Any] = []
    await run_chain([HookEntry(handler=recording(calls).handler, matcher="Bash")], {})
    assert calls == []


# -- async output -----------------------------------------------------------------------


async def test_result_dict_with_an_async_key_still_blocks() -> None:
    # Only an `AsyncOutput` instance detaches, so a result dict is never dropped.
    result = await run_chain([returning({"async": True, "block": True})], {"tool_input": {}}, "PreToolUse")
    assert result.pending == []
    assert result.blocked is True
    assert result.results == [{"async": True, "block": True}]


async def test_async_output_without_work_tracks_nothing() -> None:
    result = await run_chain([returning(AsyncOutput())], {})
    assert result.pending == []
    assert result.results == []


async def test_string_async_field_is_a_plain_result() -> None:
    result = await run_chain([returning({"async": "true"})], {})
    assert result.pending == []
    assert result.results == [{"async": "true"}]


# -- errors and cancellation ------------------------------------------------------------


async def test_async_handler_failure_is_caught_by_default() -> None:
    async def fail(payload: Any, ctx: Any) -> None:
        raise RuntimeError("async boom")

    second: List[Any] = []
    with pytest.warns(UserWarning, match="threw: async boom"):
        await run_chain([HookEntry(handler=fail), recording(second)], {})
    assert len(second) == 1


async def test_chain_stops_when_the_cancel_event_fires_mid_chain() -> None:
    context = make_context()
    ran: List[str] = []

    async def first(payload: Any, ctx: LifecycleHookContext) -> None:
        ran.append("first")
        ctx.cancel_event.set()

    entries = [
        HookEntry(handler=first),
        HookEntry(handler=lambda p, c: ran.append("second")),
        HookEntry(handler=lambda p, c: ran.append("third")),
    ]
    await run_chain(entries, {}, context=context)
    assert ran == ["first"]


async def test_no_handler_runs_when_already_cancelled() -> None:
    context = make_context()
    context.cancel_event.set()
    calls: List[Any] = []
    await run_chain([recording(calls)], {}, context=context)
    assert calls == []


async def test_a_thousand_handlers_each_run_once_in_order() -> None:
    ran: List[int] = []

    def numbered(n: int) -> HookEntry:
        return HookEntry(handler=lambda payload, ctx: ran.append(n))

    entries = [numbered(n) for n in range(1000)]
    result = await run_chain(entries, {"count": 0})
    assert result.results == []
    assert ran == list(range(1000))

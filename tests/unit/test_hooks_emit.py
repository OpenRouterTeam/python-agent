"""Port of upstream `hooks-emit.test.ts`.

A `work` promise is an `AsyncOutput(work=...)` here, and `console.warn` is `warnings.warn`.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

import pytest
from pydantic import BaseModel

from openrouter_agent import HookEntry
from openrouter_agent.hooks_emit import execute_handler_chain
from openrouter_agent.hooks_types import AsyncOutput, EmitResult, LifecycleHookContext


class OkResult(BaseModel):
    ok: bool


async def run_chain(entries: List[HookEntry], payload: Dict[str, Any], hook_name: str = "Test", **options: Any) -> Any:
    context = LifecycleHookContext(cancel_event=asyncio.Event(), hook_name=hook_name, session_id="test-session")
    options.setdefault("throw_on_handler_error", False)
    result: EmitResult = await execute_handler_chain(entries, payload, context, hook_name=hook_name, **options)
    return result


def returning(value: Any) -> HookEntry:
    return HookEntry(handler=lambda payload, ctx: value)


def recording(calls: List[Any], result: Optional[Callable[[Any], Any]] = None) -> HookEntry:
    def handler(payload: Any, ctx: Any) -> Any:
        calls.append(payload)
        return result(payload) if result is not None else None

    return HookEntry(handler=handler)


def boom(payload: Any, ctx: Any) -> Any:
    raise RuntimeError("boom")


async def test_executes_handlers_in_registration_order() -> None:
    order: List[int] = []
    entries = [
        HookEntry(handler=lambda p, c: order.append(1)),
        HookEntry(handler=lambda p, c: order.append(2)),
        HookEntry(handler=lambda p, c: order.append(3)),
    ]
    await run_chain(entries, {"value": 0})
    assert order == [1, 2, 3]


@pytest.mark.parametrize(("tool_name", "expected"), [("ReadFile", 0), ("Bash", 1)])
async def test_matcher_decides_whether_the_handler_runs(tool_name: str, expected: int) -> None:
    calls: List[Any] = []
    entry = HookEntry(handler=recording(calls).handler, matcher="Bash")
    await run_chain([entry], {"tool_name": tool_name}, tool_name=tool_name)
    assert len(calls) == expected


async def test_skips_handlers_when_filter_returns_false() -> None:
    calls: List[Any] = []
    entry = HookEntry(handler=recording(calls).handler, filter=lambda payload: payload["value"] > 5)
    await run_chain([entry], {"value": 3})
    assert calls == []
    await run_chain([entry], {"value": 6})
    assert calls == [{"value": 6}]


async def test_collects_sync_results_in_order() -> None:
    entries = [
        HookEntry(handler=lambda p, c: {"doubled": p["v"] * 2}),
        HookEntry(handler=lambda p, c: {"doubled": p["v"] * 3}),
    ]
    result = await run_chain(entries, {"v": 5})
    assert result.results == [{"doubled": 10}, {"doubled": 15}]


async def test_pipes_mutated_input_through_successive_handlers() -> None:
    entries = [
        HookEntry(handler=lambda p, c: {"mutated_input": {**p["tool_input"], "added": True}}),
        HookEntry(handler=lambda p, c: {"mutated_input": {**p["tool_input"], "second": True}}),
    ]
    payload = {"tool_input": {"original": True}}
    result = await run_chain(entries, payload, "PreToolUse")
    assert result.final_payload == {"tool_input": {"original": True, "added": True, "second": True}}
    # The caller's payload is cloned at the top level, never written to.
    assert payload == {"tool_input": {"original": True}}


@pytest.mark.parametrize(
    ("hook_name", "payload", "result_field"),
    [("PreToolUse", {"tool_input": {}}, "block"), ("UserPromptSubmit", {"prompt": "test"}, "reject")],
)
async def test_block_field_short_circuits(hook_name: str, payload: Dict[str, Any], result_field: str) -> None:
    second: List[Any] = []
    result = await run_chain([returning({result_field: "not allowed"}), recording(second)], payload, hook_name)
    assert result.blocked is True
    assert second == []


async def test_async_output_work_is_tracked_as_pending() -> None:
    release = asyncio.Event()
    result = await run_chain([returning(AsyncOutput(work=release.wait()))], {})
    assert len(result.pending) == 1
    assert result.pending[0].done() is False
    assert result.results == []
    release.set()
    await asyncio.gather(*result.pending)


@pytest.mark.parametrize("strict", [False, True])
async def test_rejected_async_work_warns_once_and_never_raises(strict: bool) -> None:
    # Strict mode governs synchronous handler failures only.
    async def work() -> None:
        raise RuntimeError("detached boom")

    result = await run_chain([returning(AsyncOutput(work=work()))], {}, "MyHook", throw_on_handler_error=strict)
    assert len(result.pending) == 1
    with pytest.warns(UserWarning) as caught:
        settled = await asyncio.gather(*result.pending, return_exceptions=True)
    assert settled == [None]
    assert [str(w.message) for w in caught] == [
        '[HooksManager] Async work for hook "MyHook" rejected: detached boom',
    ]


async def test_handler_error_warns_and_the_chain_continues_by_default() -> None:
    second: List[Any] = []
    with pytest.warns(UserWarning, match='Handler 0 for hook "Test" threw: boom'):
        await run_chain([HookEntry(handler=boom), recording(second)], {})
    assert len(second) == 1


async def test_handler_error_raises_in_strict_mode() -> None:
    second: List[Any] = []
    with pytest.raises(RuntimeError, match="^boom$"):
        await run_chain([HookEntry(handler=boom), recording(second)], {}, throw_on_handler_error=True)
    assert second == []


async def test_mutated_input_is_not_piped_for_user_prompt_submit() -> None:
    payload = {"prompt": "hello", "tool_input": {"original": True}}
    result = await run_chain([returning({"mutated_input": {"forbidden": True}})], payload, "UserPromptSubmit")
    assert result.final_payload == payload
    assert result.mutated is False


async def test_mutation_fields_are_not_piped_for_custom_hooks() -> None:
    payload = {"prompt": "original", "tool_input": {"original": True}}
    entry = returning({"mutated_input": {"injected": True}, "mutated_prompt": "hijacked"})
    result = await run_chain([entry], payload, "MyCustomHook")
    assert result.final_payload == payload
    assert result.mutated is False


async def test_invalid_result_is_dropped_with_a_warning_by_default() -> None:
    entries = [returning({"ok": "not-a-boolean"}), returning({"ok": True})]
    with pytest.warns(UserWarning, match='Handler 0 for hook "Test" returned an invalid result'):
        result = await run_chain(entries, {}, result_schema=OkResult)
    assert result.results == [{"ok": True}]


async def test_invalid_result_raises_in_strict_mode() -> None:
    with pytest.raises(RuntimeError, match="invalid result"):
        await run_chain([returning({"ok": "nope"})], {}, result_schema=OkResult, throw_on_handler_error=True)

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, tool
from openrouter_agent.hooks_types import AsyncOutput
from tests._fixtures import QueuedClient, text_response, tool_call_response

pytestmark = pytest.mark.filterwarnings("ignore:.*exceeded its timeout.*:UserWarning")


def _register_timeout_then_guard(manager: HooksManager, hook_name: str, block_field: str, guard: List[str]) -> None:
    async def never() -> None:
        await asyncio.Event().wait()

    async def slow(payload: Any, ctx: Any) -> None:
        await asyncio.sleep(0.05)

    def deny(payload: Any, ctx: Any) -> Dict[str, Any]:
        guard.append("ran")
        return {block_field: "policy forbids this"}

    manager.on(hook_name, HookEntry(handler=lambda p, c: AsyncOutput(work=never(), async_timeout_ms=10)))
    manager.on(hook_name, HookEntry(handler=slow))
    manager.on(hook_name, HookEntry(handler=deny))


async def test_pre_tool_use_is_blocked_when_a_detached_timeout_skips_a_later_guard() -> None:
    manager = HooksManager()
    guard: List[str] = []
    _register_timeout_then_guard(manager, HookName.PreToolUse.value, "block", guard)

    result = await manager.emit(HookName.PreToolUse.value, {"tool_name": "t", "tool_input": {}}, tool_name="t")

    assert guard == []
    assert result.blocked is True


async def test_pre_tool_use_is_blocked_when_abort_inflight_fires_mid_chain() -> None:
    manager = HooksManager()
    guard: List[str] = []

    def deny(payload: Any, ctx: Any) -> Dict[str, Any]:
        guard.append("ran")
        return {"block": "policy forbids this"}

    manager.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: manager.abort_inflight()))
    manager.on(HookName.PreToolUse.value, HookEntry(handler=deny))

    result = await manager.emit(HookName.PreToolUse.value, {"tool_name": "t", "tool_input": {}}, tool_name="t")

    assert guard == []
    assert result.blocked is True


async def test_user_prompt_submit_is_blocked_when_the_chain_is_aborted() -> None:
    manager = HooksManager()
    guard: List[str] = []
    _register_timeout_then_guard(manager, HookName.UserPromptSubmit.value, "reject", guard)

    result = await manager.emit(HookName.UserPromptSubmit.value, {"prompt": "hi"})

    assert guard == []
    assert result.blocked is True


async def test_pre_tool_use_runs_every_handler_when_detached_work_settles_in_time() -> None:
    manager = HooksManager()
    ran: List[str] = []

    async def quick() -> None:
        return None

    manager.on(
        HookName.PreToolUse.value, HookEntry(handler=lambda p, c: AsyncOutput(work=quick(), async_timeout_ms=1000))
    )
    manager.on(HookName.PreToolUse.value, HookEntry(handler=lambda p, c: ran.append("guard")))

    result = await manager.emit(HookName.PreToolUse.value, {"tool_name": "t", "tool_input": {}}, tool_name="t")

    assert ran == ["guard"]
    assert result.blocked is False


async def test_non_blocking_hook_is_not_reported_blocked_when_aborted() -> None:
    manager = HooksManager()
    ran: List[str] = []
    manager.on(HookName.PostToolUse.value, HookEntry(handler=lambda p, c: manager.abort_inflight()))
    manager.on(HookName.PostToolUse.value, HookEntry(handler=lambda p, c: ran.append("second")))

    result = await manager.emit(
        HookName.PostToolUse.value,
        {"tool_name": "t", "tool_input": {}, "tool_output": {}, "duration_ms": 1},
        tool_name="t",
    )

    assert ran == []
    assert result.blocked is False


async def test_tool_does_not_execute_when_an_aborted_chain_skips_the_deny_guard() -> None:
    client = QueuedClient([tool_call_response("r1"), text_response("r2", "done")])
    hooks = HooksManager()
    guard: List[str] = []
    executed: List[str] = []
    _register_timeout_then_guard(hooks, HookName.PreToolUse.value, "block", guard)

    def record_and_ok(params: Any, ctx: Any) -> Dict[str, Any]:
        executed.append("ran")
        return {"ok": True}

    guarded_tool = tool(name="echo", input_schema=dict, output_schema=dict, execute=record_and_ok)

    await call_model(client, {"model": "test-model", "input": "hi", "tools": [guarded_tool], "hooks": hooks}).get_text()

    assert guard == []
    assert executed == []
    followup_input = client.requests[1]["input"]
    output_item = next(i for i in followup_input if i.get("type") == "function_call_output")
    assert "Blocked by PreToolUse hook" in output_item["output"]


async def test_drain_returns_when_detached_work_finished_before_emit_returned() -> None:
    manager = HooksManager()
    guard: List[str] = []
    _register_timeout_then_guard(manager, HookName.PreToolUse.value, "block", guard)
    await manager.emit(HookName.PreToolUse.value, {"tool_name": "t", "tool_input": {}}, tool_name="t")

    await asyncio.wait_for(manager.drain(), timeout=1)

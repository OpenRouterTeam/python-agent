"""Port of upstream `hooks-manager-adversarial.test.ts`.

The "internal registrar is not publicly reachable" case does not apply: Python's
`on()` accepts any hook name, so the port has no internal registrar to hide.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from openrouter_agent import HookDefinition, HookEntry, HookName, HooksManager
from openrouter_agent.hooks_types import AsyncOutput

PRE = HookName.PreToolUse.value
POST = HookName.PostToolUse.value
START = HookName.SessionStart.value
POST_PAYLOAD: Dict[str, Any] = {"tool_name": "T", "tool_input": {}, "tool_output": None, "duration_ms": 0}


class EmptyPayload(BaseModel):
    pass


def noop(payload: Any, ctx: Any) -> None:
    return None


# -- unsubscribe and off ----------------------------------------------------------------


def test_unsubscribing_twice_is_harmless() -> None:
    manager = HooksManager()
    unsubscribe = manager.on(POST, HookEntry(handler=noop))
    unsubscribe()
    unsubscribe()
    assert manager.has_handlers(POST) is False


def test_unsubscribing_twice_keeps_an_equal_entry_registered_separately() -> None:
    # Upstream removes by reference (`indexOf(entry)`), so two registrations of the
    # same handler are independent.
    manager = HooksManager()
    unsubscribe = manager.on(POST, HookEntry(handler=noop))
    manager.on(POST, HookEntry(handler=noop))
    unsubscribe()
    unsubscribe()
    assert manager.has_handlers(POST) is True


async def test_unsubscribing_one_handler_keeps_the_others() -> None:
    manager = HooksManager()
    ran: List[str] = []
    unsubscribe = manager.on(POST, HookEntry(handler=lambda p, c: ran.append("first")))
    manager.on(POST, HookEntry(handler=lambda p, c: ran.append("second")))
    unsubscribe()
    assert manager.has_handlers(POST) is True
    await manager.emit(POST, POST_PAYLOAD)
    assert ran == ["second"]


def test_off_with_a_different_function_returns_false() -> None:
    manager = HooksManager()
    manager.on(POST, HookEntry(handler=lambda p, c: None))
    assert manager.off(POST, lambda p, c: None) is False
    assert manager.has_handlers(POST) is True


def test_off_for_a_never_registered_hook_returns_false() -> None:
    assert HooksManager().off(HookName.SessionEnd.value, noop) is False


# -- re-entrancy ------------------------------------------------------------------------


async def test_handler_registered_during_emit_only_joins_later_emits() -> None:
    manager = HooksManager()
    late: List[Any] = []

    def register(payload: Any, ctx: Any) -> None:
        manager.on(POST, HookEntry(handler=lambda p, c: late.append(p)))

    manager.on(POST, HookEntry(handler=register))
    await manager.emit(POST, POST_PAYLOAD)
    assert late == []
    await manager.emit(POST, POST_PAYLOAD)
    assert len(late) == 1


async def test_recursive_emit_does_not_deadlock() -> None:
    manager = HooksManager()
    depth = 0

    async def recurse(payload: Any, ctx: Any) -> None:
        nonlocal depth
        depth += 1
        if depth < 3:
            await manager.emit(START, {})

    manager.on(START, HookEntry(handler=recurse))
    await asyncio.wait_for(manager.emit(START, {}), timeout=1)
    assert depth == 3


async def test_remove_all_from_within_a_handler_clears_every_hook() -> None:
    manager = HooksManager()
    manager.on(START, HookEntry(handler=lambda p, c: manager.remove_all()))
    manager.on(POST, HookEntry(handler=noop))
    await manager.emit(START, {})
    assert manager.has_handlers(START) is False
    assert manager.has_handlers(POST) is False


# -- custom hook names ------------------------------------------------------------------


@pytest.mark.parametrize("name", [name.value for name in HookName])
def test_custom_hook_cannot_reuse_a_built_in_name(name: str) -> None:
    with pytest.raises(ValueError, match="collides with a built-in hook"):
        HooksManager({name: HookDefinition(payload=EmptyPayload, result=None)})


def test_custom_hook_name_must_be_non_empty() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        HooksManager({"": HookDefinition(payload=EmptyPayload, result=None)})


# -- emit -------------------------------------------------------------------------------


async def test_emit_without_handlers_returns_a_clean_result() -> None:
    result = await HooksManager().emit(PRE, {"tool_name": "Test", "tool_input": {}})
    assert (result.results, result.blocked, result.pending) == ([], False, [])


async def test_emit_for_an_unknown_hook_returns_a_clean_result() -> None:
    result = await HooksManager().emit("NonExistentHook", POST_PAYLOAD)
    assert result.results == []


async def test_handler_error_propagates_through_emit_in_strict_mode() -> None:
    def explode(payload: Any, ctx: Any) -> None:
        raise RuntimeError("handler explosion")

    manager = HooksManager(throw_on_handler_error=True)
    manager.on(POST, HookEntry(handler=explode))
    with pytest.raises(RuntimeError, match="handler explosion"):
        await manager.emit(POST, POST_PAYLOAD)


async def test_handler_error_does_not_fail_emit_by_default() -> None:
    def fail(payload: Any, ctx: Any) -> None:
        raise RuntimeError("soft failure")

    manager = HooksManager()
    manager.on(POST, HookEntry(handler=fail))
    with pytest.warns(UserWarning, match="soft failure"):
        result = await manager.emit(POST, POST_PAYLOAD)
    assert result.results == []


async def test_string_block_short_circuits_and_is_reported() -> None:
    manager = HooksManager()
    second: List[Any] = []
    manager.on(PRE, HookEntry(handler=lambda p, c: {"block": "dangerous tool"}))
    manager.on(PRE, HookEntry(handler=lambda p, c: second.append(p)))
    result = await manager.emit(PRE, {"tool_name": "rm", "tool_input": {"path": "/"}}, tool_name="rm")
    assert result.blocked is True
    assert second == []
    # Validated results are full model dumps, so the unset field is present as None.
    assert result.results == [{"mutated_input": None, "block": "dangerous tool"}]


# -- drain ------------------------------------------------------------------------------


async def test_drain_with_nothing_pending_returns_every_time() -> None:
    manager = HooksManager()
    await asyncio.wait_for(manager.drain(), timeout=1)
    await asyncio.wait_for(manager.drain(), timeout=1)


async def test_drain_waits_for_work_whose_handler_was_removed() -> None:
    manager = HooksManager()
    release = asyncio.Event()
    finished: List[str] = []

    async def work() -> None:
        await release.wait()
        finished.append("work")

    manager.on(POST, HookEntry(handler=lambda p, c: AsyncOutput(work=work())))
    await manager.emit(POST, POST_PAYLOAD)
    manager.remove_all()
    assert finished == []
    release.set()
    await asyncio.wait_for(manager.drain(), timeout=1)
    assert finished == ["work"]


# -- session id -------------------------------------------------------------------------


async def test_changed_session_id_reaches_later_emits() -> None:
    manager = HooksManager()
    seen: List[str] = []
    manager.on(POST, HookEntry(handler=lambda p, c: seen.append(c.session_id)))
    for session_id in ("session-1", "session-2"):
        manager.set_session_id(session_id)
        await manager.emit(POST, POST_PAYLOAD)
    assert seen == ["session-1", "session-2"]


async def test_session_id_in_the_payload_is_stripped_not_honored() -> None:
    manager = HooksManager()
    seen: List[Any] = []
    manager.on(POST, HookEntry(handler=lambda p, c: seen.append((c.session_id, p))))
    manager.set_session_id("manager-id")
    await manager.emit(POST, {**POST_PAYLOAD, "session_id": "smuggled-id"})
    assert seen == [("manager-id", POST_PAYLOAD)]

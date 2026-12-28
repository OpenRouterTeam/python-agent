"""Port of upstream `hooks-resolve.test.ts`."""

from __future__ import annotations

from typing import Any, List

from openrouter_agent import HookEntry, HooksManager
from openrouter_agent.hooks_resolve import resolve_hooks


def noop(payload: Any, ctx: Any) -> None:
    return None


def test_none_resolves_to_none() -> None:
    assert resolve_hooks(None) is None


def test_manager_is_passed_through() -> None:
    manager = HooksManager()
    assert resolve_hooks(manager) is manager


async def test_inline_config_becomes_a_manager_that_honors_the_matcher() -> None:
    calls: List[str] = []
    entry = HookEntry(handler=lambda p, c: calls.append(p["tool_name"]), matcher="Bash")
    manager = resolve_hooks({"PreToolUse": [entry]})
    assert isinstance(manager, HooksManager)
    assert manager.has_handlers("PreToolUse") is True
    for name in ("Bash", "Other"):
        await manager.emit("PreToolUse", {"tool_name": name, "tool_input": {}}, tool_name=name)
    assert calls == ["Bash"]


async def test_every_entry_of_a_hook_is_registered_in_order() -> None:
    ran: List[int] = []
    manager = resolve_hooks(
        {
            "SessionStart": [
                HookEntry(handler=lambda p, c: ran.append(1)),
                HookEntry(handler=lambda p, c: ran.append(2)),
            ]
        }
    )
    assert isinstance(manager, HooksManager)
    await manager.emit("SessionStart", {})
    assert ran == [1, 2]


def test_entries_for_several_hooks_are_registered() -> None:
    names = ("PreToolUse", "PostToolUse", "Stop")
    manager = resolve_hooks({name: [HookEntry(handler=noop)] for name in names})
    assert isinstance(manager, HooksManager)
    assert [manager.has_handlers(name) for name in (*names, "SessionEnd")] == [True, True, True, False]

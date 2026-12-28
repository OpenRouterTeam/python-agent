"""Port of upstream `hooks-resolve-adversarial.test.ts`.

The `__proto__` pollution case does not apply to Python dicts.
"""

from __future__ import annotations

from typing import Any

import pytest

from openrouter_agent import HookEntry, HooksManager
from openrouter_agent.hooks_resolve import resolve_hooks


def noop(payload: Any, ctx: Any) -> None:
    return None


@pytest.mark.parametrize("value", [None, False, 0, ""])
def test_falsy_non_config_resolves_to_none(value: Any) -> None:
    assert resolve_hooks(value) is None


@pytest.mark.parametrize("config", [{}, {"PreToolUse": [], "PostToolUse": []}])
def test_empty_config_resolves_to_a_manager_without_handlers(config: Any) -> None:
    manager = resolve_hooks(config)
    assert isinstance(manager, HooksManager)
    assert manager.has_handlers("PreToolUse") is False
    assert manager.has_handlers("PostToolUse") is False


@pytest.mark.parametrize("entries", ["not-an-array", None, 42])
def test_non_list_entries_are_skipped(entries: Any) -> None:
    manager = resolve_hooks({"PreToolUse": entries})
    assert isinstance(manager, HooksManager)
    assert manager.has_handlers("PreToolUse") is False


def test_populated_manager_is_the_same_instance() -> None:
    manager = HooksManager()
    manager.on("PreToolUse", HookEntry(handler=noop))
    assert resolve_hooks(manager) is manager
    assert manager.has_handlers("PreToolUse") is True


@pytest.mark.parametrize("name", ["constructor", "CustomHook"])
def test_unknown_hook_names_are_skipped_with_a_warning(name: str) -> None:
    with pytest.warns(UserWarning, match=f'unknown hook name "{name}"'):
        manager = resolve_hooks({name: [HookEntry(handler=noop)]})
    assert isinstance(manager, HooksManager)
    assert manager.has_handlers(name) is False

"""Port of upstream `hooks-void-schema.test.ts`.

Upstream detects `z.void()` through zod internals. The port marks a void result with
`result=None`, so those detection cases become: which built-in hooks are void, and
that a void hook's results are never validated.
"""

from __future__ import annotations

import warnings
from typing import Any

import pytest
from pydantic import BaseModel

from openrouter_agent import HookDefinition, HookEntry, HooksManager
from openrouter_agent.hooks_schemas import BUILT_IN_HOOKS


class AuditPayload(BaseModel):
    pass


class AuditResult(BaseModel):
    logged: bool


def test_exactly_the_observation_hooks_have_void_results() -> None:
    assert {name for name, definition in BUILT_IN_HOOKS.items() if definition.result is None} == {
        "PostToolUse",
        "PostToolUseFailure",
        "SessionStart",
        "SessionEnd",
        "PostModelCall",
    }


@pytest.mark.parametrize("value", [{"logged": True}, "text", 7, [1, 2]])
async def test_custom_void_hook_collects_any_value_without_warning(value: Any) -> None:
    manager = HooksManager({"Audit": HookDefinition(payload=AuditPayload, result=None)})
    manager.on("Audit", HookEntry(handler=lambda p, c: value))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = await manager.emit("Audit", {})
    assert result.results == [value]


async def test_custom_hook_with_a_result_schema_is_validated() -> None:
    manager = HooksManager({"Audit": HookDefinition(payload=AuditPayload, result=AuditResult)})
    manager.on("Audit", HookEntry(handler=lambda p, c: "text"))
    manager.on("Audit", HookEntry(handler=lambda p, c: {"logged": True}))
    with pytest.warns(UserWarning, match='Handler 0 for hook "Audit" returned an invalid result'):
        result = await manager.emit("Audit", {})
    assert result.results == [{"logged": True}]

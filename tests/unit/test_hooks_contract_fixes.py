"""Port of upstream `hooks-contract-fixes.test.ts`.

Upstream's "blocking hooks fail closed when the chain is aborted" cases live in
`test_hooks_abort_fail_closed.py`. The non-plain payload cases (Date, Map) do not
apply: Python payload schemas are Pydantic models, so payloads are always mappings.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel, ValidationError

from openrouter_agent import HookDefinition, HookEntry, HookName, HooksManager
from openrouter_agent.hooks_schemas import BUILT_IN_HOOK_NAMES, BUILT_IN_HOOKS, SessionEndPayload
from openrouter_agent.hooks_types import AsyncOutput, LifecycleHookContext

PRE = HookName.PreToolUse.value
POST = HookName.PostToolUse.value
DOOM = HookName.DoomLoopDetected.value
PRE_PAYLOAD: Dict[str, Any] = {"tool_name": "t", "tool_input": {"secret": "x"}}
POST_PAYLOAD: Dict[str, Any] = {"tool_name": "t", "tool_input": {}, "tool_output": None, "duration_ms": 1}
DOOM_PAYLOAD: Dict[str, Any] = {
    "detector": "tool-fingerprint",
    "action": "block",
    "streak": 3,
    "fingerprint": "abc",
    "tool_name": "t",
    "tool_input": {"q": 1},
    "message": "repeated",
}


class CustomPayload(BaseModel):
    n: int
    level: str = "info"


async def test_handlers_see_the_parsed_payload() -> None:
    manager = HooksManager({"Custom": HookDefinition(payload=CustomPayload, result=None)})
    seen: List[Any] = []
    manager.on("Custom", HookEntry(handler=lambda payload, ctx: seen.append(payload)))

    result = await manager.emit("Custom", {"n": "42", "extra": "stripped"})

    # Coerced, defaulted, and stripped of undeclared keys.
    assert seen == [{"n": 42, "level": "info"}]
    assert result.final_payload == {"n": 42, "level": "info"}


async def test_mutated_is_false_when_no_handler_pipes_a_mutation() -> None:
    manager = HooksManager()
    manager.on(PRE, HookEntry(handler=lambda payload, ctx: None))
    result = await manager.emit(PRE, PRE_PAYLOAD, tool_name="t")
    assert result.mutated is False
    assert result.final_payload == PRE_PAYLOAD


async def test_mutated_is_true_when_a_handler_returns_mutated_input() -> None:
    manager = HooksManager()
    manager.on(PRE, HookEntry(handler=lambda payload, ctx: {"mutated_input": {"injected": True}}))
    result = await manager.emit(PRE, PRE_PAYLOAD, tool_name="t")
    assert result.mutated is True
    assert result.final_payload["tool_input"] == {"injected": True}


async def test_mutation_from_a_blocking_handler_lands_before_the_short_circuit() -> None:
    manager = HooksManager()
    manager.on(PRE, HookEntry(handler=lambda payload, ctx: {"mutated_input": {"scrubbed": True}, "block": "policy"}))
    result = await manager.emit(PRE, PRE_PAYLOAD, tool_name="t")
    assert result.blocked is True
    assert result.mutated is True
    assert result.final_payload["tool_input"] == {"scrubbed": True}


def _detach(manager: HooksManager, work: Any, timeout_ms: float = 60_000) -> List[LifecycleHookContext]:
    contexts: List[LifecycleHookContext] = []

    def handler(_payload: Any, ctx: LifecycleHookContext) -> AsyncOutput:
        contexts.append(ctx)
        return AsyncOutput(work=work, async_timeout_ms=timeout_ms)

    manager.on(POST, HookEntry(handler=handler))
    return contexts


async def test_drain_ends_at_the_async_timeout_and_cancels_the_emit_signal() -> None:
    manager = HooksManager()
    contexts = _detach(manager, asyncio.Event().wait(), timeout_ms=1)
    await manager.emit(POST, POST_PAYLOAD, tool_name="t")
    assert contexts[0].cancel_event.is_set() is False

    with pytest.warns(UserWarning, match="exceeded its timeout"):
        await manager.drain()
    assert contexts[0].cancel_event.is_set() is True


async def test_abort_inflight_reaches_detached_work_that_outlives_the_emit() -> None:
    manager = HooksManager()
    release = asyncio.Event()
    contexts = _detach(manager, release.wait())
    await manager.emit(POST, POST_PAYLOAD, tool_name="t")
    assert contexts[0].cancel_event.is_set() is False

    manager.abort_inflight()
    assert contexts[0].cancel_event.is_set() is True
    release.set()
    await manager.drain()


async def test_cancel_event_is_released_once_detached_work_settles() -> None:
    manager = HooksManager()
    release = asyncio.Event()
    release.set()
    contexts = _detach(manager, release.wait())
    await manager.emit(POST, POST_PAYLOAD, tool_name="t")
    await manager.drain()

    manager.abort_inflight()
    assert contexts[0].cancel_event.is_set() is False


# -- DoomLoopDetected registration (upstream hooks-schemas.ts) ------------------------


async def test_doom_loop_detected_validates_and_collects_overrides_in_order() -> None:
    manager = HooksManager()
    seen: List[Any] = []

    def record(payload: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
        seen.append(payload)
        return {"override_action": "escalate"}

    manager.on(DOOM, HookEntry(handler=record, matcher="t"))
    manager.on(DOOM, HookEntry(handler=lambda payload, ctx: {"override_action": "stop"}))
    result = await manager.emit(DOOM, DOOM_PAYLOAD, tool_name="t")

    assert DOOM in BUILT_IN_HOOK_NAMES
    assert seen == [DOOM_PAYLOAD]
    assert result.results == [{"override_action": "escalate"}, {"override_action": "stop"}]
    # Observation and override only: no result field blocks or mutates.
    assert (result.blocked, result.mutated) == (False, False)


async def test_doom_loop_detected_skips_an_unknown_override() -> None:
    manager = HooksManager()
    manager.on(DOOM, HookEntry(handler=lambda payload, ctx: {"override_action": "explode"}))
    with pytest.warns(UserWarning, match="returned an invalid result"):
        result = await manager.emit(DOOM, DOOM_PAYLOAD)
    assert result.results == []


def test_doom_loop_payload_enums_and_optional_tool_fields() -> None:
    schema = BUILT_IN_HOOKS[DOOM].payload
    text = {key: value for key, value in DOOM_PAYLOAD.items() if key not in {"tool_name", "tool_input"}}
    for detector in ("tool-fingerprint", "server-tool-fingerprint", "text-repetition", "text-streak"):
        for action in ("observe", "steer", "escalate", "block", "stop"):
            schema.model_validate({**text, "detector": detector, "action": action})
    for bad in ({"detector": "other"}, {"action": "other"}):
        with pytest.raises(ValidationError):
            schema.model_validate({**text, **bad})


def test_session_end_accepts_the_doom_loop_reason() -> None:
    assert SessionEndPayload(reason="doom_loop").reason == "doom_loop"

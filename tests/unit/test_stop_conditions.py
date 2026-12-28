"""Port of upstream `stop-conditions.test.ts`."""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

import pytest

from openrouter_agent.stop_conditions import (
    finish_reason_is,
    has_tool_call,
    is_stop_condition_met,
    max_cost,
    max_tokens_used,
    step_count_is,
)
from openrouter_agent.tool_types import ParsedToolCall, StepResult


def _step(names: Sequence[str] = (), usage: Any = None, finish_reason: Optional[str] = None) -> StepResult:
    return StepResult(
        step_type="initial",
        text="",
        tool_calls=[ParsedToolCall(id=f"call_{name}", name=name, arguments={}) for name in names],
        tool_results=[],
        response={},
        usage=usage,
        finish_reason=finish_reason,
    )


@pytest.mark.parametrize(("limit", "steps", "expected"), [(2, 1, False), (2, 2, True), (1, 3, True), (0, 0, True)])
def test_step_count_is(limit: int, steps: int, expected: bool) -> None:
    assert step_count_is(limit)({"steps": [_step() for _ in range(steps)]}) is expected


@pytest.mark.parametrize(
    ("steps", "expected"),
    [([_step(["search", "browse"])], False), ([_step(["search"]), _step(["email"])], True), ([], False)],
)
def test_has_tool_call(steps: List[StepResult], expected: bool) -> None:
    assert has_tool_call("email")({"steps": steps}) is expected


@pytest.mark.parametrize("key", ["total_tokens", "totalTokens"])
def test_max_tokens_used_sums_total_tokens_across_steps(key: str) -> None:
    steps = [_step(usage={key: 400}), _step(usage={key: 700})]
    assert max_tokens_used(1000)({"steps": steps}) is True
    assert max_tokens_used(1101)({"steps": steps}) is False


def test_max_tokens_used_treats_missing_values_as_zero() -> None:
    assert max_tokens_used(1)({"steps": [_step(), _step(usage={})]}) is False
    assert max_tokens_used(0)({"steps": [_step(usage={})]}) is True


def test_max_cost_sums_cost_across_steps() -> None:
    steps = [_step(usage={"cost": 0.3}), _step(usage={"cost": 0.25})]
    assert max_cost(0.5)({"steps": steps}) is True
    assert max_cost(0.6)({"steps": steps}) is False


def test_max_cost_treats_missing_cost_as_zero() -> None:
    assert max_cost(0.01)({"steps": [_step(usage={})]}) is False


def test_finish_reason_is() -> None:
    assert finish_reason_is("length")({"steps": [_step(finish_reason="stop"), _step(finish_reason="length")]}) is True
    assert finish_reason_is("length")({"steps": [_step(finish_reason="stop"), _step()]}) is False


async def test_is_stop_condition_met_uses_or_logic() -> None:
    assert await is_stop_condition_met([], []) is False
    assert await is_stop_condition_met([step_count_is(5), has_tool_call("search")], [_step()]) is False
    assert await is_stop_condition_met([step_count_is(5), step_count_is(1)], [_step()]) is True


async def test_is_stop_condition_met_supports_async_conditions() -> None:
    async def condition(_options: Mapping[str, Any]) -> bool:
        return True

    assert await is_stop_condition_met([condition], []) is True


async def test_is_stop_condition_met_treats_none_as_not_stopping() -> None:
    assert await is_stop_condition_met([lambda _options: None], []) is False


async def test_is_stop_condition_met_propagates_failures_and_evaluates_every_condition() -> None:
    async def failing(_options: Mapping[str, Any]) -> bool:
        raise RuntimeError("condition exploded")

    with pytest.raises(RuntimeError, match="condition exploded"):
        await is_stop_condition_met([failing], [])
    # Upstream runs all conditions with Promise.all, so an earlier match does not hide a later failure.
    with pytest.raises(RuntimeError, match="condition exploded"):
        await is_stop_condition_met([step_count_is(0), failing], [])

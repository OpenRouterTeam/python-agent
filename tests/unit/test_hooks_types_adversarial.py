"""Port of upstream `hooks-types-adversarial.test.ts`.

Upstream recognizes `{ async: true, work?, asyncTimeout? }` by shape. The port uses a
class (`hooks_types.py`), so no dict is ever a fire-and-forget signal, whatever its keys.
The Proxy and null-prototype cases have no Python counterpart.
"""

from __future__ import annotations

from typing import Any

import pytest

from openrouter_agent.hooks_types import DEFAULT_ASYNC_TIMEOUT_MS, AsyncOutput, is_async_output


@pytest.mark.parametrize(
    "value",
    [
        {"async": "true"},
        {"async": 1},
        {"async": {}},
        {"async": []},
        {"async": True},
        {"async": True, "extra_field": "ignored"},
        {"async": True, "mutated_input": {"cwd": "/tmp"}},
        ["item"],
        None,
        42,
        "async",
        True,
        object(),
        AsyncOutput,
    ],
)
def test_other_values_are_not_async_output(value: Any) -> None:
    assert is_async_output(value) is False


def test_async_output_instances_are_recognized() -> None:
    assert is_async_output(AsyncOutput()) is True
    assert is_async_output(AsyncOutput(async_timeout_ms=5000)) is True
    assert AsyncOutput().async_timeout_ms == DEFAULT_ASYNC_TIMEOUT_MS == 30_000


def test_async_output_cannot_carry_a_result_field() -> None:
    # Upstream treats a foreign key as "this is a result"; here it cannot be built.
    fields: Any = {"mutated_input": {"cwd": "/tmp"}}
    with pytest.raises(TypeError, match="mutated_input"):
        AsyncOutput(**fields)

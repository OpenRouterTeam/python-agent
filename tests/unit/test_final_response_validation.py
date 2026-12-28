"""Diagnostics for an invalid final response (upstream issue #45).

Ports `packages/agent/tests/unit/final-response-validation.test.ts`. Like upstream, the
broken payload shapes drive the private validator: `call_model` cannot reach most of them.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from openrouter_agent import call_model
from openrouter_agent.model_result import ModelResult
from tests._fixtures import QueuedClient, function_call_item, make_response, message_item

validate = ModelResult._validate_final_response


def response(**overrides: Any) -> Any:
    return {**make_response("resp_1", []), **overrides}


def error_for(value: Any) -> str:
    with pytest.raises(ValueError) as caught:
        validate(value)
    return str(caught.value)


class TestEmptyOutput:
    async def test_the_whole_message_reaches_the_caller_on_one_line(self) -> None:
        # Pins upstream's five separate matchers (prefix, length and id, cause, escape
        # hatches, single line) at once. Option names are snake_case here.
        result = call_model(QueuedClient([make_response("resp_empty", [])]), {"model": "m", "input": "hello"})
        with pytest.raises(ValueError) as caught:
            await result.get_response()
        assert str(caught.value) == (
            "Invalid final response: empty or invalid output — output array is empty (length 0) for response "
            '"resp_empty". The model returned no output items. This can happen when the provider returns an empty '
            "final turn; see the strict_final_response/allow_final_response options"
        )

    def test_does_not_raise_when_explicitly_allowed(self) -> None:
        validate(response(), allow_empty_output=True)


class TestOutputIsNotAnArray:
    # The message names the Python type, where upstream names the `typeof`.
    @pytest.mark.parametrize(
        ("output", "type_name"), [("not an array", "str"), ({"type": "message"}, "dict"), (42, "int")]
    )
    def test_names_the_offending_type_and_does_not_claim_emptiness(self, output: Any, type_name: str) -> None:
        assert error_for(response(output=output)) == (
            "Invalid final response: empty or invalid output — "
            f'output is not an array (got {type_name}) for response "resp_1"'
        )

    def test_is_still_tolerated_when_empty_output_is_allowed(self) -> None:
        # Upstream pins this as pre-existing behavior: the tolerant path skips the check.
        validate(response(output="not an array"), allow_empty_output=True)


@pytest.mark.parametrize(
    ("value", "missing"),
    [
        pytest.param(response(id=None, output=[message_item("hi")]), "id", id="id"),
        pytest.param(response(output=None), "output", id="output"),
        pytest.param(response(id=None, output=None), "id, output", id="both"),
        pytest.param(None, "id, output", id="null-response"),
    ],
)
def test_names_the_missing_fields(value: Any, missing: str) -> None:
    assert re.fullmatch(f"Invalid final response: missing required fields: {missing}", error_for(value))


@pytest.mark.parametrize(
    "item",
    [
        # The shape issue #45 wrongly blamed.
        pytest.param(function_call_item("call_1", "do_thing"), id="tool-call-only"),
        pytest.param(message_item("hi"), id="message"),
    ],
)
def test_accepts_a_non_empty_output(item: Any) -> None:
    validate(response(output=[item]))

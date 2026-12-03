"""Port of upstream tests/unit/final-response-validation.test.ts (#45, #95).

The validator is a pure array-length check; these pin the diagnostics so the
message names the actual defect. Like upstream, the validator is driven
directly because the not-an-array / missing-field shapes are unreachable
through `call_model` -- no request is ever dispatched.
"""

from __future__ import annotations

import re
from typing import Any, Callable

import pytest

from openrouter_agent import ModelResult
from tests._fixtures import QueuedClient, function_call_item, make_response, message_item

Validator = Callable[..., None]


def _validator() -> Validator:
    result = ModelResult({"client": QueuedClient([]), "request": {"model": "test-model", "input": "hello"}})
    return result._validate_final_response


def _response(**overrides: Any) -> Any:
    response = make_response("resp_1", [])
    for key, value in overrides.items():
        if value is _MISSING:
            response.pop(key, None)
        else:
            response[key] = value
    return response


_MISSING = object()


class TestEmptyOutputArray:
    def test_reports_the_empty_array_its_length_and_the_response_id(self) -> None:
        with pytest.raises(ValueError, match=r'output array is empty \(length 0\) for response "resp_empty"'):
            _validator()(_response(id="resp_empty", output=[]))

    def test_points_at_the_strict_and_allow_final_response_options(self) -> None:
        with pytest.raises(ValueError, match=r"strict_final_response/allow_final_response"):
            _validator()(_response(output=[]))

    def test_explains_that_the_provider_returned_no_output_items(self) -> None:
        with pytest.raises(ValueError, match=r"The model returned no output items"):
            _validator()(_response(output=[]))

    def test_keeps_the_historical_message_prefix(self) -> None:
        with pytest.raises(ValueError, match=r"^Invalid final response: empty or invalid output"):
            _validator()(_response(output=[]))

    def test_stays_a_single_line(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            _validator()(_response(output=[]))
        message = str(excinfo.value)
        assert message != ""
        assert "\n" not in message

    def test_does_not_raise_when_empty_output_is_explicitly_allowed(self) -> None:
        _validator()(_response(output=[]), True)


class TestOutputPresentButNotAnArray:
    @pytest.mark.parametrize(
        ("output", "type_name"),
        [("not an array", "string"), ({"type": "message"}, "object"), (42, "number")],
    )
    def test_names_the_offending_runtime_type(self, output: Any, type_name: str) -> None:
        with pytest.raises(ValueError) as excinfo:
            _validator()(_response(output=output))
        message = str(excinfo.value)
        assert re.search(rf"output is not an array \(got {type_name}\)", message)
        # Does NOT claim the array is empty for a non-array output.
        assert "output array is empty" not in message

    def test_is_still_tolerated_under_allow_empty_output(self) -> None:
        # Pre-existing upstream behavior, pinned so a future logic fix is deliberate.
        _validator()(_response(output="not an array"), True)


class TestMissingRequiredFields:
    def test_names_id_when_only_the_id_is_missing(self) -> None:
        with pytest.raises(ValueError, match=r"missing required fields: id$"):
            _validator()(_response(id=_MISSING, output=[{"type": "message"}]))

    def test_names_output_when_only_output_is_missing(self) -> None:
        with pytest.raises(ValueError, match=r"missing required fields: output$"):
            _validator()(_response(output=_MISSING))

    def test_names_both_fields_when_both_are_missing(self) -> None:
        with pytest.raises(ValueError, match=r"missing required fields: id, output$"):
            _validator()(_response(id=_MISSING, output=_MISSING))

    def test_treats_a_none_response_as_missing_both_fields(self) -> None:
        with pytest.raises(ValueError, match=r"missing required fields: id, output$"):
            _validator()(None)

    def test_keeps_the_historical_message_prefix(self) -> None:
        with pytest.raises(ValueError, match=r"^Invalid final response: missing required fields"):
            _validator()(_response(output=_MISSING))


class TestValidOutputs:
    def test_accepts_a_tool_call_only_output(self) -> None:
        _validator()(_response(output=[function_call_item("call_1", "do_thing")]))

    def test_accepts_a_normal_message_output(self) -> None:
        _validator()(_response(output=[message_item("hi")]))

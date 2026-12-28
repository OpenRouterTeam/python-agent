"""Fresh user input is saved to state together with the response it produced.

Mirrors upstream `tests/unit/user-input-persistence.test.ts`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List

import pytest

from openrouter_agent import call_model, tool
from tests._fixtures import MemoryStateAccessor, QueuedClient, text_response, tool_call_response


def _user(content: str) -> Dict[str, Any]:
    return {"role": "user", "content": content}


def _call(client: QueuedClient, state: MemoryStateAccessor, input_value: Any, **extra: Any) -> Any:
    return call_model(client, {"model": "test-model", "input": input_value, "state": state, **extra})


def _messages(state: MemoryStateAccessor) -> List[Dict[str, Any]]:
    assert state.stored is not None
    assert isinstance(state.stored.messages, list)
    return state.stored.messages


def _user_contents(items: List[Dict[str, Any]]) -> List[Any]:
    return [item["content"] for item in items if item.get("role") == "user"]


@pytest.mark.parametrize("input_value", [[_user("Hello")], "Hello"], ids=["array", "string"])
async def test_persists_user_input_after_a_successful_call(input_value: Any) -> None:
    state = MemoryStateAccessor()

    await _call(QueuedClient([text_response("r1", "Hello back!")]), state, input_value).get_text()

    assert _user_contents(_messages(state)) == ["Hello"]


async def test_persists_user_input_alongside_tool_results() -> None:
    state = MemoryStateAccessor()
    echo = tool(name="echo", input_schema=dict, execute=lambda params, _ctx: {"echoed": params["message"]})
    client = QueuedClient(
        [
            tool_call_response("r1", "echo", call_id="call_1", arguments='{"message":"hi"}'),
            text_response("r2", "Done echoing."),
        ]
    )

    await _call(client, state, [_user("Echo hi")], tools=[echo]).get_text()

    kinds = [item.get("role") or item.get("type") for item in _messages(state)]
    assert kinds == ["user", "function_call", "function_call_output", "assistant"]


async def test_includes_and_accumulates_prior_user_input_across_calls() -> None:
    """Covers two upstream cases: the second request replays the first call's input, and
    state ends with the input of both calls."""
    state = MemoryStateAccessor()
    client = QueuedClient([text_response("r1", "First response"), text_response("r2", "Second response")])

    await _call(client, state, [_user("First message")]).get_text()
    assert _user_contents(_messages(state)) == ["First message"]

    await _call(client, state, [_user("Second message")]).get_text()

    assert _user_contents(client.requests[1]["input"]) == ["First message", "Second message"]
    assert _user_contents(_messages(state)) == ["First message", "Second message"]


async def _dropped_stream() -> AsyncIterator[Dict[str, Any]]:
    raise RuntimeError("stream dropped")
    yield {}


@pytest.mark.parametrize("failure", ["stream", "api"])
async def test_failed_request_persists_no_user_input_and_a_retry_does_not_duplicate_it(failure: str) -> None:
    state = MemoryStateAccessor()
    if failure == "stream":
        failed: Any = _dropped_stream()
        message = "stream dropped"
    else:
        message = "API failure"
        failed = SimpleNamespace(ok=False, error=RuntimeError(message))
    client = QueuedClient([failed, text_response("r1", "Hello back!")])

    with pytest.raises(RuntimeError, match=message):
        await _call(client, state, [_user("Hello")]).get_text()
    assert _messages(state) == []

    await _call(client, state, [_user("Hello")]).get_text()

    assert [item["role"] for item in _messages(state)] == ["user", "assistant"]
    assert _user_contents(_messages(state)) == ["Hello"]

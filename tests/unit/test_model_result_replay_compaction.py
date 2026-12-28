"""Port of upstream `model-result-replay-compaction.test.ts`."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List

import pytest

from openrouter_agent import HookEntry, HookName, HooksManager, call_model, tool
from tests._fixtures import QueuedClient, make_response, text_response, tool_call_response


async def _stream(kind: str, response: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    yield {"type": kind, "response": response, "sequenceNumber": 0}


def _completed(response: Dict[str, Any]) -> QueuedClient:
    return QueuedClient([_stream("response.completed", response)])


def _request(**options: Any) -> Dict[str, Any]:
    return {"model": "test-model", "input": "hello", **options}


async def test_keeps_the_default_full_replay_for_sequential_consumers() -> None:
    response = text_response("full", "hello")
    result = call_model(_completed(response), _request())

    # The stream carried no text delta, so there is nothing to stream.
    assert [delta async for delta in result.get_text_stream()] == []
    assert await result.get_response() == response


async def test_returns_the_terminal_response_after_active_replay_trims_history() -> None:
    response = text_response("active", "hello")
    hooks = HooksManager()
    post_model_calls: List[Any] = []
    hooks.on(HookName.PostModelCall.value, HookEntry(handler=lambda payload, ctx: post_model_calls.append(payload)))
    result = call_model(_completed(response), _request(stream_replay="active-consumers", hooks=hooks))

    events = [event async for event in result.get_full_responses_stream()]

    # Python also emits turn boundaries for runs without tools.
    assert [event["type"] for event in events] == ["turn.start", "response.completed", "turn.end"]
    assert await result.get_response() == response
    assert len(post_model_calls) == 1
    assert [event async for event in result.get_full_responses_stream()] == []


async def test_omits_stream_replay_from_every_request_body() -> None:
    follow_up = text_response("follow-up", "hello")
    client = QueuedClient([tool_call_response("tool", "echo"), follow_up])
    echo = tool(name="echo", input_schema=dict, execute=lambda params, ctx: "ok")
    result = call_model(client, _request(stream_replay="active-consumers", tools=[echo]))

    assert await result.get_response() == follow_up
    assert len(client.requests) == 2
    for request in client.requests:
        assert "stream_replay" not in request
        assert "streamReplay" not in request


async def test_reports_usage_after_active_replay_released_the_buffer() -> None:
    result = call_model(_completed(text_response("usage", "hello")), _request(stream_replay="active-consumers"))
    async for _event in result.get_full_responses_stream():
        pass
    assert (await result.get_usage())["model_calls"] == 1


async def test_raises_the_providers_failure() -> None:
    client = QueuedClient([_stream("response.failed", make_response("failed", [], status="failed"))])
    result = call_model(client, _request(stream_replay="active-consumers"))
    with pytest.raises(RuntimeError, match="Response failed"):
        await result.get_response()


async def test_a_failing_cleanup_does_not_replace_the_provider_result() -> None:
    """What upstream's case of this name describes, with a source that does fail to close."""

    class FailingClose:
        def __init__(self, event: Dict[str, Any]) -> None:
            self._events = iter([event])

        def __aiter__(self) -> "FailingClose":
            return self

        async def __anext__(self) -> Dict[str, Any]:
            for event in self._events:
                return event
            raise StopAsyncIteration

        async def aclose(self) -> None:
            raise RuntimeError("cleanup failed")

    response = text_response("ok", "hello")
    client = QueuedClient([FailingClose({"type": "response.completed", "response": response})])
    with pytest.warns(UserWarning, match="cleanup failed"):
        assert await call_model(client, _request()).get_response() == response

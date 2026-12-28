"""Port of upstream `model-result-stream-detection.test.ts`."""

from __future__ import annotations

from typing import Any, AsyncIterator, Dict

import pytest

from openrouter_agent import call_model
from tests._fixtures import QueuedClient, text_response


async def _completed(response: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    yield {"type": "response.completed", "response": response, "sequenceNumber": 0}


async def test_accepts_any_async_iterable_as_a_stream() -> None:
    """Detection is structural: the SDK's `EventStreamAsync` class is not required."""
    response = text_response("r1", "ok")
    result = call_model(QueuedClient([_completed(response)]), {"model": "test-model", "input": "hello"})
    assert await result.get_response() == response


async def test_rejects_an_adapter_that_is_neither_a_stream_nor_a_response() -> None:
    class Adapter:
        def to_readable_stream(self) -> AsyncIterator[Dict[str, Any]]:
            return _completed(text_response("r1", "ok"))

    result = call_model(QueuedClient([Adapter()]), {"model": "test-model", "input": "hello"})
    with pytest.raises(Exception, match="Unexpected response type from API"):
        await result.get_response()

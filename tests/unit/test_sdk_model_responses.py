"""The loop driven through the real generated SDK over a mock HTTP transport.

`QueuedClient` returns plain dicts, which cannot show what the SDK's own models do: typed
events, snake_case fields, `UNSET` for omitted ones, and request validation.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import httpx
import pytest
from pydantic import BaseModel

from openrouter_agent import (
    HookEntry,
    HooksManager,
    OpenRouter,
    call_model,
    deserialize_conversation_state,
    serialize_conversation_state,
    server_tool,
    tool,
)
from tests._fixtures import (
    MemoryStateAccessor,
    _to_snake_deep,
    function_call_item,
    make_response,
    message_item,
)

TOKENS = {
    "input_tokens": 10,
    "output_tokens": 5,
    "total_tokens": 15,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 0},
}


class Doubled(BaseModel):
    value: int


double = tool(
    name="double", input_schema=Doubled, output_schema=Doubled, execute=lambda p, ctx: Doubled(value=p.value * 2)
)


class Wire:
    """An `OpenRouter` client whose HTTP responses are queued Responses payloads."""

    def __init__(self, responses: List[Dict[str, Any]], *, stream: bool) -> None:
        self.bodies: List[Dict[str, Any]] = []
        self._responses = [_to_snake_deep(response) for response in responses]
        self._stream = stream
        http = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))
        self.client = OpenRouter(api_key="test", async_client=http)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        response = self._responses.pop(0)
        if not self._stream:
            return httpx.Response(200, json=response)
        events: List[Dict[str, Any]] = []
        for index, item in enumerate(response["output"]):
            place = {"output_index": index, "item_id": item["id"]}
            events.append({"type": "response.output_item.added", "output_index": index, "item": item})
            if item["type"] == "message":
                text = item["content"][0]["text"]
                delta = {"type": "response.output_text.delta", "content_index": 0, "delta": text, "logprobs": []}
                events.append({**delta, **place})
            else:
                done = {"arguments": item["arguments"], "name": item["name"]}
                events.append({"type": "response.function_call_arguments.done", **done, **place})
            events.append({"type": "response.output_item.done", "output_index": index, "item": item})
        events.append({"type": "response.completed", "response": response})
        lines = [f"data: {json.dumps({**event, 'sequence_number': n})}\n\n" for n, event in enumerate(events)]
        body = "".join([*lines, "data: [DONE]\n\n"])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)


def _turns(usage: Any) -> List[Dict[str, Any]]:
    extra = {} if usage is None else {"usage": usage}
    message = message_item("It is 4")
    message["content"][0].update(annotations=[], logprobs=[])
    return [
        make_response("r1", [function_call_item("c1", "double", '{"value":2}')], **extra),
        make_response("r2", [message], **extra),
    ]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("with_hooks", [True, False])
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (TOKENS, {"total_tokens": 30}),
        ({**TOKENS, "cost": None}, {"total_tokens": 30}),
        ({**TOKENS, "cost": 0.5}, {"total_tokens": 30, "cost": 1.0}),
        (None, {"total_tokens": 0}),
    ],
)
async def test_tool_loop_and_usage(stream: bool, with_hooks: bool, usage: Any, expected: Dict[str, Any]) -> None:
    wire = Wire(_turns(usage), stream=stream)
    calls: List[Dict[str, Any]] = []
    hooks = HooksManager()
    hooks.on("PostModelCall", HookEntry(handler=lambda payload, ctx: calls.append(payload)))
    request: Dict[str, Any] = {"model": "m", "input": "2*2?", "tools": [double, server_tool({"type": "web_search"})]}
    result = call_model(wire.client, {**request, "hooks": hooks} if with_hooks else request)

    assert "".join([delta async for delta in result.get_text_stream()]) == "It is 4"
    assert await result.get_text() == "It is 4"
    totals = await result.get_usage()
    assert {key: totals[key] for key in ("total_tokens", "cost") if key in totals} == expected
    if with_hooks:
        assert [call["usage"] is None for call in calls] == [usage is None] * 2

    sent = wire.bodies[1]["input"]
    assert [item.get("type") for item in sent] == [None, "function_call", "function_call_output"]
    assert (sent[1]["call_id"], sent[2]["call_id"], sent[2]["output"]) == ("c1", "c1", '{"value":4}')


@pytest.mark.parametrize("stream", [True, False])
async def test_approval_survives_serialization_between_processes(stream: bool) -> None:
    executed: List[int] = []

    def execute(params: Doubled, ctx: Any) -> Doubled:
        executed.append(params.value)
        return Doubled(value=params.value * 2)

    gated = tool(name="double", input_schema=Doubled, output_schema=Doubled, require_approval=True, execute=execute)
    wire = Wire(_turns(TOKENS), stream=stream)
    state = MemoryStateAccessor()
    request: Dict[str, Any] = {"model": "m", "tools": [gated], "doom_loop": True}
    assert await call_model(wire.client, {**request, "input": "go", "state": state}).requires_approval() is True

    assert state.stored is not None
    restored = MemoryStateAccessor()
    restored.stored = deserialize_conversation_state(serialize_conversation_state(state.stored))
    resumed = call_model(wire.client, {**request, "input": [], "state": restored, "approve_tool_calls": ["c1"]})
    assert await resumed.get_text() == "It is 4"
    assert executed == [2]
    assert [item.get("type") for item in wire.bodies[1]["input"]] == [None, "function_call", "function_call_output"]


async def test_item_and_call_streams_read_typed_events() -> None:
    wire = Wire(_turns(TOKENS), stream=True)
    result = call_model(wire.client, {"model": "m", "input": "go", "tools": [double]})
    assert [(c.id, c.arguments) async for c in result.get_tool_calls_stream()] == [("c1", {"value": 2})]
    kinds = [item["type"] if isinstance(item, dict) else item.type async for item in result.get_items_stream()]
    assert kinds == [*["function_call"] * 2, "function_call_output", *["message"] * 3]

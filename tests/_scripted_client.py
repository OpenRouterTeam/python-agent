"""`QueuedClient` whose queued entries may also be functions of the request.

Async-tool tests need a model that reacts: it reads the task id off a placeholder
it was just sent, or releases a tool body while a request is in flight. A queued
callable receives the request and returns (or resolves to) a response.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Dict, List, Mapping

from openrouter_agent._utils import maybe_await
from tests._fixtures import QueuedClient, QueuedResponses, function_call_item, make_response


class ScriptedResponses(QueuedResponses):
    async def send_async(self, **kwargs: Any) -> Any:
        step = await super().send_async(**kwargs)
        return await maybe_await(step(kwargs)) if callable(step) else step


class ScriptedClient(QueuedClient):
    def __init__(self, steps: List[Any]) -> None:
        super().__init__([])
        self.responses = ScriptedResponses(steps)
        self.beta = type("Beta", (), {"responses": self.responses})()


def output_of(request: Mapping[str, Any], call_id: str) -> str:
    """The one `function_call_output` a request carries for a call.

    Requests spell the key `call_id`, not upstream's `callId`: `ModelResult._send`
    normalizes input items at the transport boundary.
    """
    outputs = [
        item["output"]
        for item in request["input"]
        if item.get("type") == "function_call_output" and item.get("call_id") == call_id
    ]
    assert len(outputs) == 1, f"expected exactly one output for {call_id}, got {outputs}"
    return outputs[0]


def json_output_of(request: Mapping[str, Any], call_id: str) -> Dict[str, Any]:
    return json.loads(output_of(request, call_id))


def task_id_of(request: Mapping[str, Any], call_id: str) -> str:
    """The task id advertised by a call's pending placeholder."""
    return json_output_of(request, call_id)["taskId"]


def task_call(start_call_id: str, call_id: str = "call_task", **arguments: Any) -> Callable[[Mapping[str, Any]], Any]:
    """A step in which the model calls the `task` tool about the task `start_call_id` started."""

    def step(request: Mapping[str, Any]) -> Dict[str, Any]:
        payload = json.dumps({"taskId": task_id_of(request, start_call_id), **arguments})
        return make_response(f"resp_{call_id}", [function_call_item(call_id, "task", payload)])

    return step


def envelopes_in(request: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every `tool_task_result` envelope delivered in a request's user messages."""
    return [
        json.loads(line)
        for item in request["input"]
        if item.get("role") == "user" and isinstance(item.get("content"), str)
        for line in item["content"].splitlines()
        if line.startswith("{") and '"tool_task_result"' in line
    ]


async def until(condition: Callable[[], bool]) -> None:
    """Yield to the event loop until `condition` holds. Bounded, so a bug fails instead of hanging."""

    async def poll() -> None:
        while not condition():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), 2)
